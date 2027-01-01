"""makes ten.py take on a B200 the very same way through the steps as on a B300: the same parts, the same libraries, only compiled for the B200. python3 edit100.py ten.py new_ten.py; stops if a place isn't found.
ten.py itself stays as it is: the B300's approved pack is made of it. Of all its lines three depend on the kind of card, all in lib(); everything else follows from which libraries are there."""
import os, sys
c = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global c; assert c.count(a) == n, f'{sys.argv[1]}: {c.count(a)} places instead of {n}: {a[:160]}'; c = c.replace(a, b)
assert c.count('103') == 1 and c.count('get_device') == 1, 'ten.py asks for the kind of card in a place that this script doesn\'t know'
# Preserve the original B300 reader byte for byte. sheet10.state() includes
# ten.py, so even a comment would change the key for the approved maps.
target = os.environ.get('INK_SM', '100')
if target == '103':
    from shutil import copyfile
    copyfile(sys.argv[1], sys.argv[2])
    sys.exit(0)
if target != '100':
    sys.exit('Expected INK_SM=100 or 103')
# ---- B200 packs include both sm_100 and sm_103 binaries and run on either card
sub("    if c == (10, 3):\n", """    assert c in ((10, 0), (10, 3)), f'this pack is for a B200 or B300 (kind 10.0 or 10.3); this card is a {torch.cuda.get_device_name()} (kind {c[0]}.{c[1]})'
    if c in ((10, 0), (10, 3)):
""")
sub("(ready(n, '103a') for n in", "(ready(n, f'{c[0]}{c[1]}a') for n in")
# ---- a run never compiles: a library that isn't there means that a source was changed after the pack was built. Who wants to compile on the card's machine says so with NVCC
sub("    if so is None:\n", "    if so is None:\n        assert os.path.basename(os.environ.get('NVCC', '')) == 'nvcc', f'{name} is not in this pack: a source was changed after it was built (build100.sh makes it; or set NVCC to an nvcc)'\n")
open(sys.argv[2], 'w').write(c); print('ok', len(c))
