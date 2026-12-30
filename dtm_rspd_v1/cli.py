"""Train from groups or decode an existing model. All text is UTF-8."""
from pathlib import Path
import argparse,json
from model import Model,grouped_fit

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--model',default='fitted.json')
    a.add_argument('--train',help='JSONL, each line an array of repeated observations')
    a.add_argument('--k',type=int,default=3)
    a.add_argument('--seed',type=int,default=91)
    a.add_argument('--observe',nargs='+')
    a.add_argument('--allow',help='JSON file with complete permitted outputs')
    a.add_argument('--pairs',type=int,default=2)
    o=a.parse_args()
    if o.train:
        gs=[json.loads(line) for line in Path(o.train).read_text(encoding='utf8').splitlines() if line.strip()]
        m,ll,it=grouped_fit(gs,o.k,seed=o.seed)
        Path(o.model).write_text(json.dumps(dict(texts=m.texts,p=m.p.tolist(),prior=m.prior.tolist()),ensure_ascii=False,indent=2),encoding='utf8')
        print('Train log likelihood',ll,'steps',it)
    else:
        m=Model(**json.loads(Path(o.model).read_text(encoding='utf8')))
    xs=o.observe or [m.texts[0]]
    post=m.posterior(xs)
    print('Observations',xs)
    print('Posterior',post)
    print('Posterior predictive',dict(zip(m.texts,m.predictive(xs).tolist())))
    allowed=json.loads(Path(o.allow).read_text(encoding='utf8')) if o.allow else None
    if allowed is not None:
        print('Independent samples conditional on whitelist acceptance')
        for i in range(2*o.pairs): print(m.rewrite(xs,o.seed+i,allowed))
    else:
        import numpy as np
        k=int(np.random.default_rng(o.seed).choice(len(post),p=post))
        print('One fixed posterior draw for all paired outputs',k)
        for i in range(o.pairs):
            print([s for s,_ in m.pair(k,o.seed+1+i)])
if __name__=='__main__':main()
