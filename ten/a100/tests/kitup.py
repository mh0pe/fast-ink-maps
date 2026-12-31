"""on the machine: python kitup.py FROM TO: lays the readers out as pack80.sh does (libraries under the names ten.py looks for), beside the other programs of the kit"""
import ast, zlib, shutil, os, sys
A, T = sys.argv[1:3]; os.chdir(A); src = open('ten.py').read(); tree = ast.parse(src); K = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'KITS'); u = next(n.value for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, 'attr', '') == 'update' and getattr(n.value.func.value, 'id', '') == 'KITS'); K.update({k.arg: ast.literal_eval(k.value) for k in u.keywords})
os.makedirs(T, exist_ok=True); [os.remove(f'{T}/{f}') for f in os.listdir(T) if '_80_' in f and f.endswith('.so')]
for n in ['ten'] + [k.arg for k in u.keywords]:
    c = f"{zlib.crc32(''.join(open(f).read() for f in K[n]).encode()):08x}"; so = f'{n}_80.so'; assert os.path.getmtime(so) >= max(os.path.getmtime(f) for f in K[n]) - 1, 'old library ' + n; shutil.copy(so, f'{T}/{n}_80_{c}.so'); [shutil.copy(f, T) for f in K[n]]
[shutil.copy(f, T) for f in os.listdir('.') if (f.endswith('.py') and not f.startswith('edit')) or f == 'prx80.so']; print(len(os.listdir(T)), 'files in', T)
