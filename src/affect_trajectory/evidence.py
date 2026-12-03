"""SSE coordinates from REAL four-view model probabilities, not feature logits."""
import numpy as np

def entropy(p):return -(p*np.log(np.clip(p,1e-12,1))).sum(-1)
def js(p,q):return entropy((p+q)/2)-.5*(entropy(p)+entropy(q))
def sse28(p):
    p=np.asarray(p,dtype=np.float64)
    if p.shape[-2:]!=(4,5) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(-1),1,atol=1e-5):raise ValueError('Require normalized real T/A/V/J five-class distributions')
    t,a,v,j=np.moveaxis(p,-2,0);d=np.stack([js(t,a),js(t,v),js(a,v),js(j,(t+a+v)/3)],axis=-1)
    return np.concatenate([p.reshape(*p.shape[:-2],20),entropy(p),d],axis=-1).astype(np.float32)
