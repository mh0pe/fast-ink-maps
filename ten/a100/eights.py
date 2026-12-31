"""torch.nn.functional for ten.py on the A100, with one difference: NVIDIA's own convolution always gets the pictures of eight squares.
It chooses its way of adding by the number of pictures, so a map's last digits depended on how many squares are drawn at a time (measured 25 December, 01:26 UTC: up to 4 of 65,535 in V5's maps between 4, 8 and 16 squares, up to 9 in V3's between 8, 16 and 32). In eights a square gives the same bytes at 8, 16, 24, 32 squares at a time: those of 8, with which the approved comparison was drawn. The steps of our own don't depend on the number."""
import torch, torch.nn.functional as F0
parts = 1
def eight(squares):
    """at the start of a pass: how many squares it has"""
    global parts; assert squares % 8 == 0 or squares < 8, f'{squares} squares at a time: only multiples of eight give the same bytes'; parts = max(1, squares // 8)
def several(f, x, a, k): return f(x, *a, **k) if parts == 1 else torch.cat([f(y, *a, **k) for y in x.chunk(parts)])
def conv2d(x, *a, **k): return several(F0.conv2d, x, a, k)
def conv3d(x, *a, **k): return several(F0.conv3d, x, a, k)
def __getattr__(n): return getattr(F0, n)
