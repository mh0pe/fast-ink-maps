"""the library's own convolutions of the same layers: ms, joules"""
import torch, sys, os, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joule80 as Q
for n, x, w, k in (('256x2 as 2D', (16, 512, 48, 48), (512, 512, 3, 3), dict(padding=1)), ('96x4 3D', (16, 96, 4, 96, 96), (96, 96, 3, 3, 3), dict(padding=1)), ('48 four side by side', (64, 192, 192, 192), (96, 192, 3, 3), dict(padding=1))):
    for dt in (torch.float16, torch.bfloat16):
        f = torch.channels_last if len(x) == 4 else torch.channels_last_3d; X = torch.nn.functional.silu(torch.randn(x, device='cuda')).to(dt).to(memory_format=f); W = (torch.randn(w, device='cuda') / (w[1] * 9) ** .5).to(dt).to(memory_format=f); c = F.conv2d if len(x) == 4 else F.conv3d
        with torch.inference_mode(): m, j, k_ = Q.long(lambda: c(X, W, **k), .8); print(f'{n} {str(dt)[6:]}: {m:.3f} ms {j:.3f} J {j / m * 1000:.0f} W {k_} MHz', flush=True)
