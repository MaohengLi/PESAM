import torch
from torch import nn
class TrajectoryRegressor(nn.Module):
    """Feature baseline: current evidence + causal historical residual; no fake speaker IDs."""
    def __init__(self,dims,hidden=64):
        super().__init__();self.dims=dims
        self.enc=nn.ModuleList([nn.Sequential(nn.Linear(d,hidden),nn.LayerNorm(hidden),nn.GELU()) for d in dims])
        self.fuse=nn.Linear(hidden*len(dims)+len(dims),hidden);self.current=nn.Linear(hidden,1);self.gru=nn.GRU(hidden,hidden,batch_first=True);self.delta=nn.Linear(hidden*2,1)
    def forward(self,x,masks,lengths):
        parts=torch.split(x,self.dims,-1);h=torch.cat([e(p)*masks[...,i,None] for i,(e,p) in enumerate(zip(self.enc,parts))]+[masks],dim=-1);h=torch.tanh(self.fuse(h))
        index=lengths-1;cur=h[torch.arange(len(h),device=h.device),index];base=self.current(cur).squeeze(-1)
        # Current observation is excluded from historical state. Padding is never consumed.
        state=torch.zeros_like(cur)
        for i,n in enumerate(lengths.tolist()):
            if n>1:_,q=self.gru(h[i:i+1,:n-1]);state[i]=q[-1,0]
        residual=self.delta(torch.cat([cur,state],-1)).squeeze(-1)*(lengths>1)
        return base+residual
