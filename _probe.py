import importlib, pathlib
root = pathlib.Path('src')
mods=[]
for p in sorted(root.rglob('*.py')):
    parts=list(p.relative_to(root).with_suffix('').parts)
    if parts[-1]=='__init__': parts=parts[:-1]
    if parts: mods.append('.'.join(parts))
fails=[]
for m in mods:
    try: importlib.import_module(m)
    except Exception as e: fails.append((m, type(e).__name__, str(e).splitlines()[0][:120]))
print(f'total={len(mods)} ok={len(mods)-len(fails)} fail={len(fails)}')
for m,t,msg in fails: print(f'FAIL {m} :: {t}: {msg}')
