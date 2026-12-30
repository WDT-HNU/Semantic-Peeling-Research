import json,itertools,csv
from pathlib import Path
import numpy as np
from model import Model,grouped_fit
def write(name,x):
    Path(name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda y:y.tolist()),encoding='utf8')
def checks():
    m=Model(['好。','行。'],[[.9,.1],[.1,.9]],[.5,.5])
    post=m.posterior(['好。'])
    assert np.allclose(post,[.9,.1])
    assert np.allclose(m.predictive(['好。']),[.82,.18])
    assert np.allclose(m.posterior(['好。']*2),[81/82,1/82])
    kernel=np.stack([m.predictive([t]) for t in m.texts])
    assert np.allclose((kernel@kernel)[0],[.7048,.2952])
    # One sentence or two independent perspectives can fail to identify a mixture.
    A=Model(m.texts,[[.2,.8],[.8,.2]],[.5,.5])
    B=Model(m.texts,[[.05,.95],[.7,.3]],[4/13,9/13])
    def moments(m):return [float(m.prior@(m.p[:,0]**i)) for i in (1,2,3)]
    assert np.allclose(moments(A)[:2],moments(B)[:2]) and not np.isclose(moments(A)[2],moments(B)[2])
    # A terminating sequence may be the prefix of another, with zeros in P.
    c=Model(['来','来了','没来'],[[.6,.4,0],[0,.3,.7]],[.3,.7])
    for k in [0,1]:
        assert np.allclose(c.leaf_prob(c.plan(k)),c.p[k])
        assert np.allclose(c.b[c.paths[1][-1]],c.posterior(['来了']))
    assert c.rewrite(['来了'],allowed=['来'])=='来'
    try:c.posterior(['来','没来'])
    except ValueError:pass
    else:raise AssertionError
    # Edge-case guard: zero probability on lexicographically last branch must not divide by zero.
    z_m=Model(['ab','ac'],[[.5,.5],[.5,.5]],[.5,.5])
    z_t=z_m.plan(0,np.array([1.,-1.]),sign=1,strength=.9999999999999999)
    z_t[('a',)]['c']=0.0; z_t[('a',)]['b']=1.0
    assert z_m.realize(z_t,0.999999999999)[0]=='ab'
    return dict(posterior=post,posterior_twice=m.posterior(['好。']*2),K=kernel,K2=kernel@kernel,moments_A=moments(A),moments_B=moments(B))
def main():
    results=checks()
    # Artificial expression laws. Event facts deliberately identical.
    texts=['明天我去上海。','我明天去上海。','我要在明天去上海。','明天去上海的是我。','是我明天去上海。','去上海的时间是明天，去的人是我。','我明天去的地方是上海。','明天我要去上海。','上海是我明天要去的地方。']
    p=np.full((3,9),.02)
    for k in range(3):p[k,3*k:3*k+3]=[.40,.28,.20]
    ref=Model(texts,p,[.35,.4,.25])
    def generate(seed,n,length):
        rng=np.random.default_rng(seed)
        z=rng.choice(3,size=n,p=ref.prior)
        return [[texts[i] for i in rng.choice(9,size=length,p=p[k])] for k in z],z
    train,_=generate(713,3000,8)
    Path('groups.jsonl').write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in train),encoding='utf8')
    m,ll,it=grouped_fit(train,3)
    write('fitted.json',dict(texts=m.texts,p=m.p,prior=m.prior))
    # Label matching for scoring only.
    true=p[:,[texts.index(t) for t in m.texts]]
    perm=min(itertools.permutations(range(3)),key=lambda q:np.abs(m.p[list(q)]-true).sum())
    tv=.5*np.abs(m.p[list(perm)]-true).sum(1)
    test,z=generate(714,3000,8)
    acc={}
    for t in [1,2,4,8]:
        inferred=np.array([m.posterior(g[:t])[list(perm)].argmax() for g in test])
        acc[t]=float((inferred==z).mean())
    results.update(tv_per_law=tv,mean_tv=float(tv.mean()),accuracy=acc,iterations=it,train_loglik=ll,perm=perm)
    err=0;cov_err=0;delta_err=0;drift=0;rows=[]
    for k in range(3):
        for seed in range(64):
            g=m.gate(k,seed)
            q1=m.plan(k,g,1);q2=m.plan(k,g,-1)
            a,b=m.leaf_prob(q1),m.leaf_prob(q2)
            err=max(err,np.max(abs((a+b)/2-m.p[k])),np.max(abs(a-m.p[k]*(1+.95*g))))
            base=m.p[k]@m.p[k];paired=a@b
            assert paired<=base+1e-12
            assert np.isclose(base-paired,((.95*g*m.p[k])**2).sum())
            rows.append([k,seed,base,paired])
        for h,children in m.edges.items():
            q=np.array([m.mass[l][k]/m.mass[h][k] for l in children.values()])
            r=np.array([m.prior@m.mass[l]/(m.prior@m.mass[h]) for l in children.values()])
            d=np.stack([m.b[l]-m.b[h] for l in children.values()])
            cov=(d.T*r)@d
            cov_err=max(cov_err,np.max(abs(q@d-cov[:,k]/m.b[h][k])))
        for path in m.paths:
            bb=np.stack([m.b[h] for h in path])
            delta_err=max(delta_err,np.max(abs(np.diff(bb,axis=0).sum(0)+m.prior-bb[-1])))
            drift=max(drift,np.max(abs(bb[-1]-np.eye(3)[k])))
    with open('gate_check.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['component','seed','duplicate_baseline','duplicate_paired']);w.writerows(rows)
    assert max(cov_err,delta_err,err)<1e-10
    results.update(max_gate_error=err,max_covariance_error=cov_err,max_balance_error=delta_err,
        collision_independent=float(np.mean(np.array(rows)[:,2])),collision_paired=float(np.mean(np.array(rows)[:,3])))
    write('results.json',results)
    write('traces.json',m.pair(0))
    print(Path('results.json').read_text())
if __name__=='__main__':main()
