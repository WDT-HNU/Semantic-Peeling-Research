"""Finite, exact prefix model. A row of P is a complete expression law.
Only NumPy is needed. Each observed string is one utterance ending in EOS.
No predefined semantic roles or word-alignment labels."""
from dataclasses import dataclass
import math
from collections import defaultdict
import numpy as np

def soft(logits):
    m=logits.max(axis=-1,keepdims=True)
    if not np.isfinite(m).all():raise ValueError('No supported joint explanation')
    a=np.exp(logits-m)
    return a/a.sum(axis=-1,keepdims=True)

def normalize(a):
    a=np.asarray(a,float)
    if not np.isfinite(a).all() or (a<0).any() or np.any(a.sum(-1)<=0):
        raise ValueError('Invalid nonnegative weights')
    return a/a.sum(-1,keepdims=True)

def loglik(counts,p,prior):
    with np.errstate(divide='ignore'):
        v=counts@np.log(p).T+np.log(prior)
    mx=v.max(axis=1)
    return (mx+np.log(np.exp(v-mx[:,None]).sum(axis=1))).sum()

def grouped_fit(groups,k,seed=381,restarts=6,maxiter=250,alpha=1e-5):
    """Grouped multinomial mixture. Group rows are independent rewrites of
    the same latent expression law. k supplied, no latent labels needed."""
    if not groups or any(not g for g in groups):raise ValueError('Empty groups')
    words=sorted(set(x for g in groups for x in g)); index={s:i for i,s in enumerate(words)}
    C=np.zeros((len(groups),len(words)))
    for i,g in enumerate(groups):
        for x in g:C[i,index[x]]+=1
    best=None
    rng=np.random.default_rng(seed)
    for _ in range(restarts):
        p=normalize(rng.exponential(size=(k,len(words)))+.1)
        prior=np.full(k,1/k)
        old=-np.inf
        for it in range(maxiter):
            r=soft(C@np.log(p).T+np.log(prior))
            prior=normalize(r.sum(0)+alpha)
            p=normalize(r.T@C+alpha)
            score=loglik(C,p,prior)
            if abs(score-old)<1e-8:break
            old=score
        if best is None or score>best[0]:best=(score,p,prior,it+1)
    return Model(words,best[1],best[2]),float(best[0]),int(best[3])

EOS='<EOS>'
@dataclass
class Model:
    texts:list
    p:np.ndarray
    prior:np.ndarray
    def __post_init__(self):
        if len(set(self.texts))!=len(self.texts) or any(not isinstance(x,str) for x in self.texts):raise ValueError('Expected unique strings')
        self.p=normalize(self.p);self.prior=normalize(self.prior)
        if self.p.shape!=(len(self.prior),len(self.texts)) or (self.prior<=0).any() or (self.p.sum(0)==0).any():raise ValueError('Check support')
        self.index={x:i for i,x in enumerate(self.texts)}
        self.edges=defaultdict(dict)
        self.paths=[]
        # Terminal states are distinct from nonterminal prefixes even for
        # sentences that are themselves prefixes of longer sentences.
        self.mass={():np.zeros(len(self.prior))}
        for i,x in enumerate(self.texts):
            h=(); self.mass[h]+=self.p[:,i];trace=[h]
            for w in (*x,EOS):
                child=h+(w,)
                self.edges[h][w]=child
                self.mass.setdefault(child,np.zeros(len(self.prior)))
                self.mass[child]+=self.p[:,i]
                trace.append(child);h=child
            self.paths.append(trace)
        self.b={h:normalize(self.prior*mass) for h,mass in self.mass.items()}
        self.area=np.array([self.path_area(t) for t in self.paths])
    def posterior(self,strings):
        a=np.log(self.prior)
        for x in strings:
            if x not in self.index:raise ValueError('Utterance outside finite inventory')
            with np.errstate(divide='ignore'):a=a+np.log(self.p[:,self.index[x]])
        return soft(a)
    def predictive(self,strings):
        return self.posterior(strings)@self.p
    def path_area(self,path):
        # Normalized time is an extra coordinate so 2-class belief paths
        # can still differ by when evidence arrives. No clock loss is used.
        v=np.column_stack([np.array([self.b[h] for h in path]),np.linspace(0.,1.,len(path))])
        v=v-v[0]; d=np.diff(v,axis=0)
        a=v[:-1].T@d
        return .5*(a-a.T)
    def gate(self,k,seed=31,tau=.08):
        if tau<=0:raise ValueError('tau must be positive')
        d=len(self.prior)+1
        u,v=np.linalg.qr(np.random.default_rng(seed).normal(size=(d,2)))[0].T
        score=np.einsum('i,nij,j->n',u,self.area,v)
        lo,hi=float(score.min()),float(score.max())
        for _ in range(80):
            c=(lo+hi)/2
            if self.p[k]@np.tanh((score-c)/tau)>0:lo=c
            else:hi=c
        return np.tanh((score-(lo+hi)/2)/tau)
    def plan(self,k,g=None,sign=1,strength=.95):
        """Compile exact causal tree for a chosen thought and a view.
        All transition computations marginalize over unobserved continuations."""
        if sign not in (-1,1) or not 0<=strength<1:raise ValueError('Bad sign/strength')
        if g is None:g=np.zeros(len(self.texts))
        g=np.asarray(g)
        if g.shape!=(len(self.texts),) or not np.isfinite(g).all() or abs(self.p[k]@g)>1e-10 or max(abs(g))>1+1e-12:raise ValueError('Gate must be bounded and centered')
        numer=defaultdict(float)
        for i,path in enumerate(self.paths):
            for h in path:numer[h]+=self.p[k,i]*g[i]
        H={h:numer[h]/s[k] for h,s in self.mass.items() if s[k]>0}
        tree={}
        for h,children in self.edges.items():
            if h not in H:continue
            base={w:self.mass[l][k]/self.mass[h][k] for w,l in children.items() if l in H}
            q={w:b*(1+sign*strength*H[children[w]])/(1+sign*strength*H[h]) for w,b in base.items()}
            assert abs(sum(q.values())-1)<1e-10
            tree[h]=q
        return tree
    def leaf_prob(self,tree):
        return np.array([math.prod(tree.get(h,{}).get(l[-1],0) for h,l in zip(path,path[1:])) for path in self.paths])
    def realize(self,tree,r):
        """One uniform coordinate, successive interval subdivision."""
        if not 0<=r<1:raise ValueError('Use r in [0,1)')
        h=(); sequence=[]
        while h in tree:
            q=tree[h]; cut=0.
            nz=[w for w in sorted(q) if q[w]>0]
            if not nz:raise ValueError('No positive-probability continuation at prefix')
            for w in nz:
                if r<cut+q[w] or w==nz[-1]:
                    r=max(0.,min(np.nextafter(1.,0.),(r-cut)/q[w]))
                    break
                cut+=q[w]
            target=h+(w,)
            expected=sum(prob*(self.b[h+(sym,)]-self.b[h]) for sym,prob in q.items())
            sequence.append(dict(token=w,expected=expected.tolist(),actual=(self.b[target]-self.b[h]).tolist(),belief=self.b[target].tolist()))
            h=target
        return ''.join(h[:-1]),sequence
    def pair(self,k,seed=91,tau=.08):
        rng=np.random.default_rng(seed)
        g=self.gate(k,int(rng.integers(2**31)),tau)
        return [self.realize(self.plan(k,g,s),rng.random()) for s in (1,-1)]
    def rewrite(self,strings,seed=91,allowed=None):
        """Independent new view; with a whitelist, condition the valid candidates
        and the posterior on acceptance. No inferred original perspective."""
        rng=np.random.default_rng(seed);post=self.posterior(strings)
        obj=self
        if allowed is not None:
            keep=np.array([x in set(allowed) for x in self.texts])
            if not keep.any():raise ValueError('No valid candidate')
            accept=self.p[:,keep].sum(1)
            post=normalize(post*accept)
            active=(accept>0)
            # Rebuild the belief reference consistently under the restriction.
            obj=Model([x for x,b in zip(self.texts,keep) if b],self.p[active][:,keep],(self.prior*accept)[active])
            post=post[active]
        k=rng.choice(len(post),p=post)
        g=obj.gate(k,int(rng.integers(2**31)))
        return obj.realize(obj.plan(k,g,rng.choice([-1,1])),rng.random())[0]
