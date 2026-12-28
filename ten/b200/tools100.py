"""python3 tools100.py DEST [nvcc] [vcd]: what the build needs and a bare machine doesn't have, from the public package store, every file with its checksum. Needs python 3.8 and nothing else; what is there already stays.
nvcc: NVIDIA's compiler, CUDA 13.2.86 (115 MB, five packages: nvidia-cuda-nvcc, its three companions, and nvidia-cuda-cccl 13.3.5.0.6, which nvcc doesn't ask for but cuda_fp16.h needs). DEST/nvidia/cu13 is build100.sh's N.   vcd: the source of vc-delta3d 0.3.2 (MIT, 0.2 MB), DEST/vc_delta3d-0.3.2, for the cutter's feed.so."""
import hashlib, io, os, shutil, sys, tarfile, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
U = 'https://files.pythonhosted.org/packages/'
F = {'nvcc': [('38/7b/ad9b5f84e8820af24afa8db66b5b2785b9bdc3b8724dffcd5e6ef2d40e53/nvidia_cuda_nvcc-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl', '7d3f56c8d705bad35bbba69eb0470d90856fd5d4dc48c6a6173aaf1e9f887cf5'),
              ('c7/1d/b50325516e259d4de9fca78b069840d39b6a172c5ba012b88d9985e01fa3/nvidia_nvvm-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl', 'a9244f3209922d655612c11ebb4117ea1f80983cb2b215c9cccded127282cebc'),
              ('65/9f/404307a23ffd26ef2e3661bf79ffed0e3ea245a42cb6b74c5e4d1bb93ab2/nvidia_cuda_crt-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl', 'e3ab08801bf9b1e6dc979275d25e816bb5000521b648e19c324d5eef0c79f1da'),
              ('70/c6/8f8c5e893d183082ea78f973aebc7ebc845ee219d68bddac73b0f62490fe/nvidia_cuda_runtime-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl', '3498247680dfddce31bad102af7e3e26fc795342a3cac64722bb0fa95e7f60f0'),
              ('a7/7e/4aa67cca14e0558b5a151a692f5ffe609930cdfc20d16c7a584de68424d4/nvidia_cuda_cccl-13.3.5.0.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl', 'd5230098fa2df5021e1a00c0c4eee41797671a91119d31e892463e5ccf3ee326')],
     'vcd': [('a7/71/dc6f8fd1063f40e2b856857b49d84c6d53f94ba8ef8732764af2e7a7e2f5/vc_delta3d-0.3.2.tar.gz', '172ddcb4b34d0b917f2d9bf892b67275de921deafeeaafe8217c9f39b31f9834')]}
def get(x):
    for k in range(5):
        try:
            with urllib.request.urlopen(U + x[0], timeout=60) as r: b = r.read()
            assert hashlib.sha256(b).hexdigest() == x[1], f'{x[0].split("/")[-1]}: {len(b)} bytes, not the file with the checksum {x[1][:16]}'; return b
        except (OSError, AssertionError) as e:
            if k == 4: raise
            print(repr(e)[:200] + ', once more', flush=True); time.sleep(2 ** k)
def unpack(name, b, D):
    if name.endswith('.whl'):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for i in z.infolist():
                if i.filename.startswith('nvidia/') and not i.is_dir(): p = z.extract(i, D); os.chmod(p, (i.external_attr >> 16) & 0o777 or 0o644)
    else:
        with tarfile.open(fileobj=io.BytesIO(b)) as t: assert all(m.isdir() or m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/') for m in t.getmembers()), name; t.extractall(D)
def main(D, *W):
    os.makedirs(D, exist_ok=True)
    for w in W or F:
        mark = f'{D}/{w}.there'; want = '\n'.join(s for _, s in F[w]); t = time.time()
        if os.path.exists(mark) and open(mark).read() == want: continue
        with ThreadPoolExecutor(4) as T: B = list(T.map(get, F[w]))
        [unpack(x[0], b, D) for x, b in zip(F[w], B)]; open(mark, 'w').write(want); print(f'{w}: {sum(map(len, B)) / 1e6:.1f} MB fetched, checked and unpacked in {time.time() - t:.1f} s', flush=True)
if __name__ == '__main__': main(*sys.argv[1:])
