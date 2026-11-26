# -*- coding: utf-8 -*-
"""parquet 结构编解码层。

目标：把磁盘格式从 JSON/CSV 换成 parquet，但**读回的 Python 结构与原来完全一致**
（dict / list / DataFrame），这样下游按 `rec["dates"]`、`mv[code]["total_mv"]` 访问的
数百处读取点无需改业务逻辑。

做法：parquet 里存规范化表，结构类型记录在 schema metadata 的 `codec_kind` 字段里，
读取时按 kind 还原成原结构（文件自包含，不引入侧车 .json）。

支持的 kind：
  none            顶层 None
  scalar          顶层标量（int/float/str/bool）
  list            [标量, ...]
  records_list    [{...}, ...]                     长表 __idx__ + 字段列
  cols            {列: [值, ...]}                  宽表（kline 等）
  dict_scalar     {key: 标量}                      两列 key/value
  dict_record     {key: {字段: 值}}                key + 字段列（缺字段用 null，原字段序记在 __fields__）
  dict_list       {key: [标量, ...]}               长表 key/value
  dict_records    {key: [[值, ...], ...]}          长表 key/__idx__ + f0..fn
  nested_records  {key: [{...}, ...]}              长表 key/__idx__ + 字段列
  frame           pandas DataFrame                 直接存（保留 index）
"""
import json
import os
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

KIND_KEY = b"codec_kind"
META_KEY = b"meta_json"   # 溯源元数据（ts_code / source / fetched_at / adjust），不占数据列
_FIELDS = "__fields__"
_IDX = "__idx__"
_KEY = "__key__"
_STMT = "__stmt__"
_N = "__n__"
_VALUE = "__value__"

KINDS = ("none", "scalar", "list", "records_list", "cols", "dict_scalar",
         "dict_record", "dict_list", "dict_records", "nested_records", "frame",
         "json")


def _flat_dict(input_dict: Mapping[str, Any]) -> bool:
    """dict 的值是否全为标量（可作为表的一行）。"""
    return all(not isinstance(item, (list, dict)) for item in input_dict.values())


# --------------------------------------------------------------------------- #
# 基础：值列 <-> pyarrow array
# --------------------------------------------------------------------------- #
def _is_num(item: Any) -> bool:
    return isinstance(item, (int, float)) and not isinstance(item, bool)


def _array(values: Sequence[Any]) -> pa.Array:
    """python list -> pa.Array，按值类型选择 int64 / float64 / bool / string。"""
    nn = [item for item in values if item is not None]
    if not nn:
        return pa.array([None] * len(values), type=pa.null())
    if all(isinstance(item, bool) for item in nn):
        return pa.array(values, type=pa.bool_())
    if all(_is_num(item) for item in nn):
        if all(isinstance(item, int) for item in nn):
            return pa.array(values, type=pa.int64())
        return pa.array([None if item is None else float(item) for item in values], type=pa.float64())
    if all(isinstance(item, str) for item in nn):
        return pa.array(values, type=pa.string())
    # 混合类型兜底：字符串化（此类结构罕见，仅保证不丢数据）
    return pa.array([None if item is None else str(item) for item in values], type=pa.string())


def _col(table: pa.Table, name: str) -> list[Any] | None:
    if name not in table.column_names:
        return None
    return table.column(name).to_pylist()


def _table(cols: Mapping[str, Sequence[Any]], kind: str,
           nrows: int | None = None) -> pa.Table:
    arrays = {k: _array(values) for k, values in cols.items()}
    if nrows is None:
        nrows = 0 if not arrays else len(next(iter(arrays.values())))
    schema = pa.schema([(k, a.type) for k, a in arrays.items()])
    table = pa.table(arrays, schema=schema) if arrays else pa.table({}, schema=pa.schema([]))
    return _with_kind(table, kind)


def _with_kind(table: pa.Table, kind: str) -> pa.Table:
    md = dict(table.schema.metadata or {})
    md[KIND_KEY] = kind.encode()
    return table.replace_schema_metadata(md)


def _with_meta(table: pa.Table, meta: Mapping[str, Any] | None) -> pa.Table:
    """把溯源元数据写进 schema metadata。

    为什么不作为数据列：列式 kind 要求所有列等长（`pa.table({k: list(v)})`），
    标量 `ts_code` 与 dict 型元数据塞进去会破坏等长约束而报错。
    """
    if not meta:
        return table
    md = dict(table.schema.metadata or {})
    md[META_KEY] = json.dumps(meta, ensure_ascii=False).encode()
    return table.replace_schema_metadata(md)


def _kind_of(table: pa.Table) -> str | None:
    md = table.schema.metadata or {}
    raw = md.get(KIND_KEY)
    return raw.decode() if raw else None


# --------------------------------------------------------------------------- #
# 各 kind 编解码
# --------------------------------------------------------------------------- #
def _enc_none(value: Any) -> pa.Table:
    return _table({}, "none")


def _dec_none(table: pa.Table) -> Any:
    return None


def _enc_scalar(value: Any) -> pa.Table:
    return _table({_VALUE: [value]}, "scalar")


def _dec_scalar(table: pa.Table) -> Any:
    vals = _col(table, _VALUE)
    return vals[0] if vals else None


def _enc_list(value: Any) -> pa.Table:
    return _table({_VALUE: list(value)}, "list")


def _dec_list(table: pa.Table) -> Any:
    return _col(table, _VALUE) or []


def _enc_records_list(value: Any) -> pa.Table:
    cols = {_IDX: list(range(len(value)))}
    fields = []
    rows = []
    for i, rec in enumerate(value):
        rows.append(rec)
        for field_name in rec.keys():
            if field_name not in fields:
                fields.append(field_name)
    for field_name in fields:
        cols[field_name] = [record.get(field_name) for record in rows]
    cols[_FIELDS] = [json.dumps(list(record.keys()), ensure_ascii=False) for record in rows]
    return _table(cols, "records_list")


def _dec_records_list(table: pa.Table) -> Any:
    fields_json = _col(table, _FIELDS) or []
    cols = {column: table.column(column).to_pylist() for column in table.column_names
            if column not in (_IDX, _FIELDS)}
    out = []
    for i, fj in enumerate(fields_json):
        names = json.loads(fj) if fj else []
        out.append({n: cols[n][i] for n in names if n in cols})
    return out


def _enc_cols(value: Any) -> pa.Table:
    return _table({k: list(values) for k, values in value.items()}, "cols")


def _dec_cols(table: pa.Table) -> Any:
    return {column: table.column(column).to_pylist() for column in table.column_names}


def _enc_dict_scalar(value: Any) -> pa.Table:
    keys = list(value.keys())
    return _table({_KEY: keys, _VALUE: [value[k] for k in keys]}, "dict_scalar")


def _dec_dict_scalar(table: pa.Table) -> Any:
    keys = _col(table, _KEY) or []
    vals = _col(table, _VALUE) or []
    return {key: item for key, item in zip(keys, vals)}


def _enc_dict_record(value: Any) -> pa.Table:
    keys = list(value.keys())
    fields = []
    rows = []
    for k in keys:
        rec = value[k]
        rows.append(rec)
        for field_name in rec.keys():
            if field_name not in fields:
                fields.append(field_name)
    cols = {_KEY: keys, _FIELDS: [json.dumps(list(record.keys()), ensure_ascii=False) for record in rows]}
    for field_name in fields:
        cols[field_name] = [record.get(field_name) for record in rows]
    return _table(cols, "dict_record")


def _dec_dict_record(table: pa.Table) -> Any:
    keys = _col(table, _KEY) or []
    fields_json = _col(table, _FIELDS) or []
    cols = {column: table.column(column).to_pylist() for column in table.column_names
            if column not in (_KEY, _FIELDS)}
    out = {}
    for i, k in enumerate(keys):
        names = json.loads(fields_json[i]) if fields_json[i] else []
        out[k] = {n: cols[n][i] for n in names if n in cols}
    return out


def _enc_dict_list(value: Any) -> pa.Table:
    keys, vals, ns = [], [], []
    for k, sequence in value.items():
        if not sequence:  # 空列表要占一行，否则 key 会丢失
            keys.append(k)
            vals.append(None)
            ns.append(0)
            continue
        for item in sequence:
            keys.append(k)
            vals.append(item)
            ns.append(len(sequence))
    return _table({_KEY: keys, _VALUE: vals, _N: ns}, "dict_list")


def _dec_dict_list(table: pa.Table) -> Any:
    keys = _col(table, _KEY) or []
    vals = _col(table, _VALUE) or []
    ns = _col(table, _N) or [1] * len(keys)
    out = {}
    for i, k in enumerate(keys):
        if k not in out:
            out[k] = []
        if ns[i] == 0:  # 该行仅用于保留空列表 key
            continue
        out[k].append(vals[i])
    return out


def _enc_dict_records(value: Any) -> pa.Table:
    keys, idxs, ns, rows = [], [], [], []
    max_n = 0
    for k, sequence in value.items():
        if not sequence:  # 空列表要占一行，否则 key 会丢失
            keys.append(k)
            idxs.append(-1)
            ns.append(0)
            rows.append([])
            continue
        for i, item in enumerate(sequence):
            keys.append(k)
            idxs.append(i)
            ns.append(len(item))
            rows.append(item)
            max_n = max(max_n, len(item))
    cols = {_KEY: keys, _IDX: idxs, _N: ns}
    for j in range(max_n):
        cols[f"f{j}"] = [record[j] if j < len(record) else None for record in rows]
    return _table(cols, "dict_records")


def _dec_dict_records(table: pa.Table) -> Any:
    keys = _col(table, _KEY) or []
    ns = _col(table, _N) or []
    fcount = len([column for column in table.column_names if column.startswith("f") and column[1:].isdigit()])
    fcols = {}
    for j in range(fcount):
        fcols[j] = _col(table, f"f{j}") or []
    out = {}
    for i, k in enumerate(keys):
        out.setdefault(k, [])
        if ns[i] == 0:  # 空列表占位行
            continue
        out[k].append([fcols[j][i] for j in range(ns[i])])
    return out


def _enc_nested_records(value: Any) -> pa.Table:
    keys, idxs, rows = [], [], []
    fields = []
    for k, sequence in value.items():
        if not sequence:  # 空列表要占一行，否则 key 会丢失
            keys.append(k)
            idxs.append(-1)
            rows.append({})
            continue
        for i, rec in enumerate(sequence):
            keys.append(k)
            idxs.append(i)
            rows.append(rec)
            for field_name in rec.keys():
                if field_name not in fields:
                    fields.append(field_name)
    cols = {
        _STMT: keys,
        _IDX: idxs,
        _FIELDS: [json.dumps(list(record.keys()), ensure_ascii=False) for record in rows],
    }
    for field_name in fields:
        cols[field_name] = [record.get(field_name) for record in rows]
    return _table(cols, "nested_records")


def _dec_nested_records(table: pa.Table) -> Any:
    keys = _col(table, _STMT) or []
    idxs = _col(table, _IDX) or []
    fields_json = _col(table, _FIELDS) or []
    cols = {column: table.column(column).to_pylist() for column in table.column_names
            if column not in (_STMT, _IDX, _FIELDS)}
    out = {}
    for i, k in enumerate(keys):
        out.setdefault(k, [])
        if idxs[i] == -1:  # 空列表占位行
            continue
        names = json.loads(fields_json[i]) if fields_json[i] else []
        out[k].append({n: cols[n][i] for n in names if n in cols})
    return out


def _enc_frame(value: Any) -> pa.Table:
    table = pa.Table.from_pandas(value, preserve_index=True)
    return _with_kind(table, "frame")


def _dec_frame(table: pa.Table) -> Any:
    return table.to_pandas()


def _enc_json(value: Any) -> pa.Table:
    """兜底：任意结构整体 JSON 序列化后存单列（无损，牺牲列式压缩）。"""
    return _table({_VALUE: [json.dumps(value, ensure_ascii=False)]}, "json")


def _dec_json(table: pa.Table) -> Any:
    vals = _col(table, _VALUE)
    return json.loads(vals[0]) if vals and vals[0] is not None else None


_ENC = {
    "none": _enc_none, "scalar": _enc_scalar, "list": _enc_list,
    "records_list": _enc_records_list, "cols": _enc_cols,
    "dict_scalar": _enc_dict_scalar, "dict_record": _enc_dict_record,
    "dict_list": _enc_dict_list, "dict_records": _enc_dict_records,
    "nested_records": _enc_nested_records, "frame": _enc_frame,
    "json": _enc_json,
}
_DEC = {
    "none": _dec_none, "scalar": _dec_scalar, "list": _dec_list,
    "records_list": _dec_records_list, "cols": _dec_cols,
    "dict_scalar": _dec_dict_scalar, "dict_record": _dec_dict_record,
    "dict_list": _dec_dict_list, "dict_records": _dec_dict_records,
    "nested_records": _dec_nested_records, "frame": _dec_frame,
    "json": _dec_json,
}


# --------------------------------------------------------------------------- #
# 对外：结构识别 / 编码 / 解码 / 落盘 / 读取
# --------------------------------------------------------------------------- #
def infer_kind(value: Any) -> str:
    """根据 Python 对象结构自动判断 kind（供迁移脚本识别旧 JSON）。"""
    if value is None:
        return "none"
    if _is_dataframe(value):
        return "frame"
    if isinstance(value, dict):
        if not value:
            return "dict_scalar"
        vals = list(value.values())
        if all(isinstance(item, dict) for item in vals):
            # 只有扁平记录才能列式存储，嵌套结构走 json 兜底
            return "dict_record" if all(_flat_dict(item) for item in vals) else "json"
        if all(isinstance(item, list) for item in vals):
            # 列式 dict（kline / 分钟线）：key 少、各列等长、元素均为标量
            if (len(value) <= 64
                    and len({len(item) for item in vals}) == 1
                    and all(not isinstance(item, (list, dict)) for sequence in vals for item in sequence)):
                return "cols"
            if all((not sequence) or isinstance(sequence[0], dict) for sequence in vals):
                ok = all(_flat_dict(record) for sequence in vals for record in sequence)
                return "nested_records" if ok else "json"
            if all((not sequence) or isinstance(sequence[0], list) for sequence in vals):
                ok = all(not isinstance(item, (list, dict)) for sequence in vals for record in sequence for item in record)
                return "dict_records" if ok else "json"
            if all((not sequence) or not isinstance(sequence[0], (list, dict)) for sequence in vals):
                return "dict_list"
            return "json"
        if all(not isinstance(item, (list, dict)) for item in vals):
            return "dict_scalar"
        return "json"
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, dict) for item in value):
            return "records_list" if all(_flat_dict(item) for item in value) else "json"
        if all(not isinstance(item, (list, dict)) for item in value):
            return "list"
        return "json"
    return "scalar"


def _is_dataframe(value: Any) -> bool:
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        return False
    return isinstance(value, pd.DataFrame)


def encode(value: Any, kind: str | None = None) -> tuple[pa.Table, str]:
    """Python 对象 -> (pa.Table, kind)。"""
    kind = kind or infer_kind(value)
    if kind not in _ENC:
        raise ValueError(f"未知 kind: {kind}")
    return _ENC[kind](value), kind


def decode(table: pa.Table, kind: str | None = None,
           as_frame: bool = False) -> Any:
    """pa.Table -> Python 对象（as_frame=True 时直接返回 DataFrame）。"""
    kind = kind or _kind_of(table)
    if kind is None:
        raise ValueError("parquet 缺少 codec_kind 元数据，无法还原结构")
    if as_frame:
        return table.to_pandas()
    if kind not in _DEC:
        raise ValueError(f"未知 kind: {kind}")
    return _DEC[kind](table)


def write(value: Any, path: str, kind: str | None = None,
          compression: str = "snappy",
          meta: Mapping[str, Any] | None = None) -> None:
    """编码并原子写 parquet。meta 为溯源元数据，写进 schema metadata。"""
    table, kind = encode(value, kind)
    table = _with_meta(table, meta)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp_path = path + ".tmp"
    pq.write_table(table, temp_path, compression=compression)
    os.replace(temp_path, path)


def read_meta(path: str) -> dict[str, Any]:
    """读 parquet schema metadata 里的溯源信息；无则返回 {}。"""
    if not os.path.exists(path):
        return {}
    try:
        md = pq.read_schema(path).metadata or {}
    except Exception:  # noqa: BLE001  非 parquet 文件
        return {}
    raw = md.get(META_KEY)
    if not raw:
        return {}
    try:
        return json.loads(raw.decode())
    except Exception:  # noqa: BLE001
        return {}


def _frame_columns(path: str, columns: Sequence[Any]) -> list[str] | None:
    """列裁剪的下推列名（含 index 列）；不适用时返回 None（调用方回退整表读）。

    只在 `kind == "frame"` 时生效：其它结构（scalar / list / dict_* / nested_records）
    的解码依赖完整列集，裁剪会破坏 `decode`。

    返回清单 = index 列 ∪ (请求列 ∩ 表列)。请求了表中不存在的列时**不报错**，
    交给上层 `reindex` 补 NaN —— 与不裁剪时的行为逐值一致。

    index 列必须并入：面板由 `_enc_frame`（`pa.Table.from_pandas(preserve_index=True)`）
    落盘，index 是无名 arrow 字段（`__index_level_0__`）；漏掉它会丢索引。
    """
    try:
        schema = pq.read_schema(path)
    except Exception:  # noqa: BLE001 —— 读不到 schema 就当不支持裁剪（回退整表读）
        return None
    raw = (schema.metadata or {}).get(KIND_KEY)
    if (raw.decode() if raw else None) != "frame":
        return None
    try:
        pd_md = schema.pandas_metadata or {}
    except Exception:  # noqa: BLE001 —— 元数据异常同样回退整表读
        pd_md = {}
    names = set(schema.names)
    idx_cols = [str(column) for column in (pd_md.get("index_columns") or []) if isinstance(column, str)]
    idx_set = set(idx_cols)
    keep = [column for column in dict.fromkeys(str(column) for column in columns)
            if column in names and column not in idx_set]
    cols = list(dict.fromkeys(idx_cols + keep))
    return cols or None


def read(path: str, default: Any = None, as_frame: bool = False,
         columns: Sequence[Any] | None = None) -> Any:
    """读 parquet 并还原原结构；文件不存在返回 default。

    `columns`：可选**列裁剪**（只对 DataFrame 型面板生效，其余结构忽略）。
    命中列才真读，缺失列由上层 `reindex` 补 NaN；index 列自动并入。
    `columns=None` 时行为与引入该参数前完全一致（整表读）。
    """
    if not os.path.exists(path):
        return default
    cols = _frame_columns(path, columns) if columns is not None else None
    table = pq.read_table(path, columns=cols) if cols else pq.read_table(path)
    if as_frame or cols:
        return table.to_pandas()
    if table.num_rows == 0 and table.num_columns == 0:
        kind = _kind_of(table)
        if kind == "none":
            return None
        if kind == "cols":
            return {}
        if kind in ("list", "dict_list"):
            return {}
        if kind == "scalar":
            return None
    return decode(table, as_frame=as_frame)
