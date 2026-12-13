"""Deterministic greedy whole-covariance column restoration."""
import numpy as np

def choose(error,x,count=64,directions=None):
    e=np.asarray(error,dtype=float)
    x=np.asarray(x,dtype=float)
    if not 0<=count<=e.shape[1] or x.shape[1]!=e.shape[1]:
        raise ValueError('dimensions or count')
    c=x.T@x/len(x)
    g=e.T@e
    if directions is not None:
        u=np.asarray(directions,dtype=float)
        norm=np.linalg.norm(u,axis=1)
        u=u[norm>0]/norm[norm>0,None]
        if len(u):
            v=u@e
            g+=10*(v.T@v)/len(u)
    h=g*c
    gains=2*h.sum(1)-np.diag(h)
    chosen=[]
    for _ in range(count):
        idx=int(np.argmax(gains))
        chosen.append(idx)
        gains-=2*h[:,idx]
        gains[chosen]=-np.inf
    return np.array(chosen)
