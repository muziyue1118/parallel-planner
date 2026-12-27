"""Measure host work of a tiny eager decoder on one CPU thread. No GPU waits.
The shape deliberately makes matrix arithmetic negligible. This remains a
sensitivity experiment, not an estimate of any specific remote host runtime.
"""
import json, platform, statistics, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.manual_seed(42)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv,self.o=nn.Linear(8,24,bias=False),nn.Linear(8,8,bias=False)
        self.up,self.down=nn.Linear(8,32,bias=False),nn.Linear(16,8,bias=False)
        self.norm1,self.norm2=nn.RMSNorm(8),nn.RMSNorm(8)

    def forward(self,x,mask):
        q,k,v=self.qkv(self.norm1(x)).chunk(3,dim=-1)
        kv=torch.stack([k,v],dim=0).permute(1,2,0,3).contiguous()
        k,v=kv.unbind(2)
        for _ in range(2):
            offsets=torch.zeros(x.shape[0]+1,dtype=torch.int32)
            torch.cumsum(mask.sum(-1,dtype=torch.int32),0,out=offsets[1:])
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        y=x+self.o(z)
        gate,up=self.up(self.norm2(y)).chunk(2,dim=-1)
        return y+self.down(F.silu(gate)*up)


if __name__=="__main__":
    model=Block()
    x=torch.ones(1,4,8,requires_grad=True)
    mask=torch.ones(1,4,dtype=torch.bool)
    grad=torch.ones_like(x)
    samples=[]
    for i in range(300):
        model.zero_grad(set_to_none=True)
        x.grad=None
        start=time.perf_counter_ns()
        y=model(x,mask)
        mid=time.perf_counter_ns()
        y.backward(grad)
        end=time.perf_counter_ns()
        if i>=60:
            samples.append([(mid-start)/1000,(end-mid)/1000])
    print(json.dumps(dict(units="microseconds",torch=torch.__version__,platform=platform.platform(),
        median_us=[statistics.median(v) for v in zip(*samples)],samples=samples)))
