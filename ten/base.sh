#!/bin/bash
# base.sh TARGET [FOLDER ...]: makes the folder that both readers need beside a pack (BASE of maps80.py and maps100.py), from public downloads and this repository's own files. Nothing else is asked for: python 3.9 or newer, no package, no key.
#   TARGET/reader-v5.pt             Reader V5's weights, CC BY-NC 4.0: they go only to the machine that runs them, never into the repository or a pack
#   TARGET/opt/v5/reader_v5/        its code (MIT): infer.py, network.py; __init__.py is empty here
#   TARGET/v3kit/reader-v3.pth      Reader V3's weights (MIT)
#   TARGET/v3kit/src/vesuvius/      the 36 files of the prize team's code that Reader V3 imports
#   TARGET/speed2/, TARGET/free/    today's program and its first rewriting: fast_kit/ and rewrite/ of this repository, looked for in FOLDER ..., beside this script and in the folders above it
# Every file must have its SHA-256; one that doesn't match is thrown away and named, and the script ends with 1. What is already right stays, so a second call only checks (a second).
# The python that runs the readers needs torch, numpy, opencv-python-headless, numcodecs; Reader V3 of today's program also einops, timm (with torchvision), huggingface_hub; nvcc for three small steps of today's program.
set -e; [ -n "$1" ] || { sed -n '2,10p' "$0"; exit 2; }
exec python3 - "$(cd "$(dirname "$0")" && pwd)" "$@" <<'EOF'
import concurrent.futures, hashlib, http.client, os, sys, time, urllib.error, urllib.request
HERE, T, *GIVEN = sys.argv[1:]; T = os.path.abspath(T); t0 = time.time()
HF, GH = 'https://huggingface.co/domenicor046/', 'https://raw.githubusercontent.com/'
V5, VILLA = GH + 'DomRusso2/reader-v5/6b9b3d21120c688786dc6e27746963b84d508aae/src/', GH + 'ScrollPrize/villa/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/'
WEB = {'reader-v5.pt': (HF + 'reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt', 'f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826'),
       'v3kit/reader-v3.pth': (HF + 'reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth', 'ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a'),
       'opt/v5/reader_v5/infer.py': (V5 + 'reader_v5/infer.py', '72258a3815413a64ed65c8b4338a7c269e59a0bcb187971f8eced5b5282ef788'),
       'opt/v5/reader_v5/network.py': (V5 + 'reader_v5/network.py', '39b367656b8b8e4777d8e0c30c6ffa13bb7e383379aba7e6808de920a2c05a42')}
for line in """
30a5ee6f9937f218215f29e57d1bc71b1650dd12280e386fef3276a49f24adfc ink_detection/__init__.py
4ccbf4dd0e16d1134b447c603689892ebc526c083fe299cb51ddeae8b24b8981 ink_detection/config.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 ink_detection/models/__init__.py
799363ce85438e1305ed6505927f9ba61875fc4bd12433b2c5a2b9767d9ee232 ink_detection/models/hybrid_3d2d.py
d58c9f24723ce4633d67b96c3283d54bd2715679f07622ef957a33c2f06faf73 ink_detection/models/model.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models/build/__init__.py
f5e376d29074d8ca1a28e49205d5081a40f66dc4add4178028f9b6fa602bd680 models/build/activations.py
e15d0877f729cd0939c5f710da9ed6e44f92fb14d294bf2896c586a5c06dec06 models/build/build_network_from_config.py
71a7c0d6d8574222887ff9f82bb10d52d3044ec79f7a523a462159f48a3f8339 models/build/decoder.py
72add206739e3843e81f89448a32850b4be2e524dff763663d4076056d2276c6 models/build/encoder.py
20dfd2752c09e2380d3c18129dc65455b34bf68bae6e9a351d9364a159c47e60 models/build/guidance.py
3d3e6b549f16b8d46a82e694141215508491bbb86e23be74cc1df9c1eaeaa1e7 models/build/mednext/__init__.py
9976dc370677361628f58be2e4d6190ef9dd62bc41bc3ded6e502ab890bbfc8c models/build/mednext/blocks.py
0877929e76103ffd7adb4db92fc1abfc8ff90999f342a5479d36daed361ba1e0 models/build/mednext/factory.py
9dcdf492a4279bd9e5e453ab0c89bacd50c5456b4496dab03a78fcb6affa8284 models/build/mednext/v1.py
8a8923181d47822a974f09fcc7e3e0e4cf2ad932f495ae21679d0711c5ef52ee models/build/mednext_wrapper.py
0e2a3808a93387b5fa12ace471f5d48deba172c5ad1509b93638d0bf9e1fc32c models/build/pretrained_backbones/__init__.py
7cfa792ce6db60023afaf5dfba29283cccb8ef56f15f8c320952a3022ff8d5b8 models/build/pretrained_backbones/dinov2.py
e6f220e475226f4b42411b15fe4d13a75b19ef9e2ca98693c26bd66fb029660d models/build/pretrained_backbones/dinovol_2_builder.py
c9b5ed9786ab99a9f89d128ad34aae05eb3acf9676abe7832c6049dade4aacf6 models/build/pretrained_backbones/dinovol_2_eva.py
aaa3838c6b9968fddd75e86581f2c787c846d0f257c493e73dc6038384b1406e models/build/pretrained_backbones/patch_encode_decode.py
9b459e43dafed301c98e3f8a0904c0bcef808077dbf71a145bc7e9ea18647fdf models/build/pretrained_backbones/rope.py
b4e4fa1a372861b80f67221ab434b9e3284b5b61357479dcbe29a16da7efbb99 models/build/primus_wrapper.py
32b1b014e824b96109788a5209e70a6be1bbb062ac9efbc67dda0cf086e7065a models/build/resblocks.py
44db0cd8811613a1b6d2788a279d07b381b90604a8c8966e0b481424b890ea51 models/build/simple_conv_blocks.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models/build/transformers/__init__.py
5b2bb0d781217c9d11b71e69df3bcc3cfb0da8b27ae9582623dd8734477844c6 models/build/transformers/abstract_arch.py
87c3a62f1d670236efea1c570e0bcfdb0894eaf4c8ecc690562f5b8d5a6a8b60 models/build/transformers/eva.py
dcc4e76dbe7d9b91125a231be1686a1754bab1cdfdfd6f93aab89c8177ca4f05 models/build/transformers/flash_rope.py
dd8f4a6e2afa64dcafe6da2dab1e40a1f2832ad97439f0bb334b47768f884805 models/build/transformers/patch_encode_decode.py
461b92dc8fdab1581c5b94605387ba06a10ab53e23c35d9a404f899adf6aa5d0 models/build/transformers/pope.py
432c9140e16e87a5e7e13f730ab938477ecead83bd2c83d44d9d0182101e826f models/build/transformers/primus.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 models/utilities/__init__.py
63ba098067e263618b01f21d790f7817a8b7e23863d9ca463cd5a69070838571 models/utilities/utils.py
ff99435182051c91f72a590984c35bc85f5f0b89413f7e5579707bfb55a6599d models/utils.py
""".split('\n'):
    if line: sha, f = line.split(); WEB['v3kit/src/vesuvius/' + f] = (VILLA + f, sha)
OURS = {'speed2/both5.py': '180eaf9522ab7dc8d506f361a7133eab2275162f6b71532648250c15623387eb', 'speed2/v5_last.py': '3a2dff633d687921237b0e65c2e4eb1500fec67aa62ad7d8268fac5e176eae5e',
        'speed2/v5_graphs2_t.py': 'a51e015ee4a45dea9ddd5b3e99bebf84d00a42f04ef2e0b448c0245651e3dbab', 'speed2/card_unpack.py': 'ecac2fa0cff5ff37546dbdd32cd9219f992c1dc06f0a31d5f961c5fb5cf4661f',
        'free/free5.py': 'cf63f1becd01f0eb968f0df91a6d84047f73dfbb3a9243b3072c176bde943d71', 'free/both6.py': '9efd36872c974e5761b1469841dffde1cec1a5eb7d1fbc5a04f8fa2015b7e9cd', 'free/free.cu': 'bf7778c3381eadf4a00fc6d85bf035ee9dec3cef9b0bd8502806f75741daab8c'}
MADE = {'opt/v5/reader_v5/__init__.py': b'', 'speed2/v5_ways.json': b'{"NVIDIA B300 SXM6 AC": {"order": 0, "spread": 16}}'}      # v5_ways.json: which of today's ways was quickest on a B300; other cards try them all, with the same bytes
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()
def right(p, s): return os.path.isfile(p) and sha(p) == s
def put(f, data):
    p = f'{T}/{f}'; os.makedirs(os.path.dirname(p), exist_ok=True); q = f'{p}.part{os.getpid()}'; open(q, 'wb').write(data); os.replace(q, p)
def web(f):
    u, s = WEB[f]; p = f'{T}/{f}'
    if right(p, s): return 'there'
    os.makedirs(os.path.dirname(p), exist_ok=True); q = f'{p}.part{os.getpid()}'
    try:
        for k in range(4):
            if k: time.sleep(2 ** k)
            try:
                h = hashlib.sha256(); n = 0
                with urllib.request.urlopen(u, timeout=60) as r, open(q, 'wb') as o:
                    while b := r.read(1 << 20): h.update(b); o.write(b); n += len(b)
                if h.hexdigest() == s: os.replace(q, p); return n
                why = f'{n} bytes with SHA-256 {h.hexdigest()[:16]}, wanted {s[:16]}'
            except (OSError, http.client.HTTPException) as e:
                why = repr(e)[:200]
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410): break
        raise ValueError(f'{f}: {why}, from {u}')
    finally: os.path.exists(q) and os.remove(q)
def ours(f):
    s = OURS[f]; p = f'{T}/{f}'
    if right(p, s): return 'there'
    a, n = f.split('/'); old = {'speed2': 'fast_kit', 'free': 'rewrite'}[a]; up = [HERE, *(os.path.normpath(HERE + '/' + '../' * k) for k in (1, 2, 3))]; seen = []
    for d in [x for g in GIVEN + up for x in (f'{g}/{old}', f'{g}/{a}', g)]:
        if os.path.isfile(f'{d}/{n}'):
            if right(f'{d}/{n}', s): put(f, open(f'{d}/{n}', 'rb').read()); return 'ours'
            seen.append(f'{d}/{n}')
    raise ValueError(f'{f}: {n} of {old}/ with SHA-256 {s[:16]} not found' + (f'; another version lies in {", ".join(seen)}' if seen else '') + '; name its folder: base.sh TARGET FOLDER')
bad, said = [], {}
def one(x):
    f, g = x
    try: said[f] = g(f)
    except (ValueError, OSError) as e:
        bad.append(str(e)); p = f'{T}/{f}'
        if os.path.exists(p): os.replace(p, p + '.wrong')          # a file that isn't what it should be must not be found under its name
def make(f): p = f'{T}/{f}'; return 'there' if os.path.isfile(p) and open(p, 'rb').read() == MADE[f] else put(f, MADE[f]) or 'made'
with concurrent.futures.ThreadPoolExecutor(8) as pool: list(pool.map(one, [(f, web) for f in WEB] + [(f, ours) for f in OURS] + [(f, make) for f in MADE]))
if bad: sys.exit('\n'.join(['base.sh: not complete:', *bad]))
n = [v for v in said.values() if isinstance(v, int)]; print(f'base.sh: {len(said)} files right in {T}: {len(n)} fetched ({sum(n) / 1e6:.0f} MB), {sum(v == "ours" for v in said.values())} from the repository, {sum(v == "made" for v in said.values())} written, {sum(v == "there" for v in said.values())} already there; {time.time() - t0:.1f} s')
EOF
