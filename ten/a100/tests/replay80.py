"""How long the readers alone need for real squares: replays the passes that a drawing run has recorded, with the squares of its last batch. Run in the unpacked pack: python replay80.py BASE NB5 NB3 FOLDER [names]   (FOLDER/in/.../*.vol: layers cut beforehand)"""
import sys, os, glob, json, time; import maps80; maps80.setup(os.path.abspath(sys.argv[1])); import quick10; quick10.start(os.environ['NVCACHE']); import torch, both10 as B, pick80 as P
a, b, D = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; F = sorted(f[len(D):] for f in glob.glob(D + '/in/*/*.vol') if any(k in f for k in (sys.argv[5:] or [''])))
r = B.run(F, D, '/tmp/rp/v5', '/tmp/rp/v3', nb5=a, nb3=b, ns=1, ahead=1); o = {}
for name, l, n in zip(('V5', 'V3'), B.run.last[2:], (a, b)):
    q, x, g, y, _ = l.L[0]
    with torch.cuda.stream(q): m, j, c = P.long(g.replay, 3.)
    o[f'{name}, {n} squares'] = f'{m * 2 / n:.2f} ms a pair (fastest quarter {P.long.quarter * 2 / n:.2f}), {j * 2 / n:.2f} J, {c} MHz'
print(json.dumps(dict(o, card=torch.cuda.get_device_name(), run_s=r['drawing'], squares=r['squares'], gb=r['gb'], reserved=round(torch.cuda.memory_reserved() / 1e9, 1))))
