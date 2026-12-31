"""The comparison on 841 and 814 (compare10.py) for the readers on an A100: maps drawn there, scored against today's maps from an earlier run on a B300 (today's program draws the same bytes every time)"""
import sys; sys.dont_write_bytecode = True
import json, shutil, time, compare10 as C
def draw(name, today='compare2', sent=None, check=True, **cfg):
    if check: import pick80; C.log['readers'] = pick80.main(sizes=(16,), which=('own',), trace=False)
    import torch; torch.cuda.empty_cache(); log = C.draw(name=name, today=False, sent=None, **cfg); d = C.ROOT + name + '/'
    if not log.get('error'):
        for k in ('t5', 't3'): shutil.copytree(f'{C.ROOT}{today}/maps/{k}', f'{d}maps/{k}')
        log["today's maps from"] = today; old = json.load(open(f'{C.ROOT}{today}/draw.json')); log['today'] = old.get('today'); log['today was timed in'] = old.get('versions', {}).get('when')
    log['sent'] = sent; log['all s'] = round(time.time() - C.T0, 1); C.save(d); return log
def brief(l): n = l.get('new', {}); return json.dumps(dict(readers=l.get('readers'), error=l.get('error'), new={k: v for k, v in n.items() if not isinstance(v, (list, dict)) or len(str(v)) < 400}, again=l.get('drawn again among other squares: same bytes'), all_s=l.get('all s')), default=str)[:6000]
