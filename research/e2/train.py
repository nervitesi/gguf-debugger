"""Train only two rank-2 F32 factors through the actual frozen V134 GGUF weights."""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from gguf_debugger.reader import GGUF
from .design import HERE, SEED, insist, sha
from .factors import tensor, write_candidate
from .features import DST, data
from .lab import BASE, LAB, N, W, preflight, save


class Qwen:
    """Qwen2 in the pinned GGUF uses NeoX RoPE and F16 K/V cache entries."""
    def __init__(self, device, steps):
        self.device = device
        self.t = steps
        with GGUF(BASE) as f:
            self.params = {it['name']: torch.from_numpy(np.array(tensor(f,it['name']),dtype=np.float32))
                           .to(device) for it in f.tensors(limit=1000)['items']}
        theta = 1000000.**(-torch.arange(0,64,2,dtype=torch.float32)/64)
        angle = (torch.arange(steps,dtype=torch.float32)[:,None]*theta).to(device)
        self.sin,self.cos = angle.sin()[None,:,None,:],angle.cos()[None,:,None,:]
        self.mask = torch.full((steps,steps),-math.inf).triu(diagonal=1).to(device)
        self.layers = [{k.split('.',2)[2]:v for k,v in self.params.items() if k.startswith(f'blk.{i}.')}
                       for i in range(N)]
        insist(len(self.params)==291 and all(not x.requires_grad for x in self.params.values()), 'frozen GGUF')

    @staticmethod
    def norm(x, weight):
        return x * torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+1e-6) * weight

    def rope(self, x):
        a,b = x.reshape(x.shape[0],self.t,-1,64).chunk(2,dim=-1)
        return torch.cat((a*self.cos-b*self.sin, a*self.sin+b*self.cos),dim=-1)

    def attention(self, x, p):
        h = self.norm(x,p['attn_norm.weight'])
        def proj(k):
            return F.linear(h,p['attn_'+k+'.weight'],p['attn_'+k+'.bias'])
        q = self.rope(proj('q')).transpose(1,2)
        k = self.rope(proj('k')).half().float().repeat_interleave(7,dim=2).transpose(1,2)
        v = proj('v').half().float().reshape(x.shape[0],self.t,2,64).repeat_interleave(7,dim=2).transpose(1,2)
        weights = torch.softmax(q @ k.transpose(-2,-1) * .125 + self.mask, dim=-1)
        u = (weights @ v).transpose(1,2).reshape(x.shape[0],self.t,W)
        return u, x + F.linear(u,p['attn_output.weight'])

    def ffn(self,x,p):
        t = self.norm(x,p['ffn_norm.weight'])
        mix = F.silu(F.linear(t,p['ffn_gate.weight'])) * F.linear(t,p['ffn_up.weight'])
        return x + F.linear(mix,p['ffn_down.weight'])

    @torch.no_grad()
    def before(self, ids, layer):
        x = F.embedding(ids,self.params['token_embd.weight'])
        for p in self.layers[:layer]:
            _,y = self.attention(x,p)
            x = self.ffn(y,p)
        return self.attention(x,self.layers[layer])

    def after(self,y,layer,positions):
        x = self.ffn(y,self.layers[layer])
        for p in self.layers[layer+1:]:
            _,y = self.attention(x,p)
            x = self.ffn(y,p)
        h = x.reshape(-1,W).index_select(0,positions)
        h = self.norm(h,self.params['output_norm.weight'])
        return F.linear(h,self.params['output.weight'])


def prepare(rows, layer, device):
    sequences = [r['tokens']+r['ref'][:-1] for r in rows]
    length = max(map(len,sequences))
    tokens = torch.tensor([s+[0]*(length-len(s)) for s in sequences],device=device)
    model = Qwen(device,length)
    cached, expected, actual, oracle, inputs = [], [], [], [], []
    for i in range(0,len(rows),8):
        batch = rows[i:i+8]
        with torch.no_grad():
            x,y = model.before(tokens[i:i+8],layer)
            cached.append((x,y))
            pos,_,_ = targets(batch,length,device)
            h = model.after(y,layer,pos)
            inputs.append(x.reshape(-1,W).index_select(0,pos).cpu().numpy())
            actual.extend(h.argmax(dim=-1).cpu().tolist())
            oracle.append((h[:,2651]-h[:,366]).cpu().numpy())
            expected.extend(f['top'] for r in batch for f in r['frames'])
    truth = np.concatenate([r['x'] for r in rows])
    err = np.concatenate(inputs)-truth
    native = np.array([f['le']-f['lt'] for r in rows for f in r['frames']])
    mask = np.concatenate([np.arange(len(r['ref']))==r['pos'] for r in rows])
    diffs = np.concatenate(oracle)-native
    stats = dict(max_input_error=float(np.max(np.abs(err))),
                 relative_input_error=float(np.linalg.norm(err)/np.linalg.norm(truth)),
                 fork_max_abs_error=float(abs(diffs[mask]).max()), states=len(actual),
                 top1_matches=int(np.sum(np.array(actual)==expected)),
                 fork_sign_matches=int(np.sum((np.concatenate(oracle)[mask]*native[mask])>0)))
    print('validation',stats,flush=True)
    insist(stats['relative_input_error']<.02 and stats['top1_matches']>.98*len(actual)
           and stats['fork_max_abs_error']<.1,'differentiable model mismatch')
    return model, tuple(torch.cat(t) for t in zip(*cached)),stats


def targets(rows,length,device):
    positions, target, weights = [],[],[]
    for i,r in enumerate(rows):
        start = i*length + len(r['tokens'])-1
        positions.extend(range(start,start+len(r['ref'])))
        target.extend(r['ref'])
        weights.extend(4. if j==r['pos'] else 1. for j in range(len(r['ref'])))
    return tuple(torch.tensor(x,device=device) for x in (positions,target,weights))


def train(device, validate_only=False):
    receipt = preflight()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    layer,rows = data()
    model,(inputs,frozen),check = prepare(rows,layer,device)
    if validate_only:
        return
    a = torch.nn.Parameter((torch.randn(2,W)/math.sqrt(W)).to(device))
    b = torch.nn.Parameter(torch.zeros(W,2,device=device))
    optimizer = torch.optim.AdamW([a,b], lr=.001, weight_decay=.01, foreach=False)
    logs,results = [],{}
    start = time.monotonic()
    for step in range(1,97):
        if (step-1)%14 == 0:
            order = rng.permutation(len(rows)).reshape(14,8)
        ids = order[(step-1)%14]
        idx = torch.tensor(ids,device=device)
        pos,target,weight = targets([rows[j] for j in ids],model.t,device)
        optimizer.zero_grad(set_to_none=True)
        x,y = inputs.index_select(0,idx),frozen.index_select(0,idx)
        logits = model.after(y + F.linear(F.linear(x,a),b),layer,pos)
        loss = (F.cross_entropy(logits,target,reduction='none')*weight).sum()/weight.sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([a,b],1.,error_if_nonfinite=True)
        optimizer.step()
        logs.append([float(loss.detach().item()),float(norm.item())])
        if step==1 or step%8==0:
            print('step',step,'nll',logs[-1][0],'elapsed',round(time.monotonic()-start,1),flush=True)
        if step%32==0:
            name = 'trained-'+str(step//32-1)
            metrics = dict(step=step)
            results[name] = dict(metrics,sha256=write_candidate(name,layer,a.detach().cpu().numpy(),
                                                               b.detach().cpu().numpy(),metrics))
    save(HERE/'trained-fit.json',dict(receipt,train_sha256=sha(DST/'receipt.json'),layer=layer,
         engine=str(torch.__version__),device=device,seed=SEED,validation=check,loss_grad=logs,
         candidates=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','mps'],default='mps')
    p.add_argument('--validate-only',action='store_true')
    args = p.parse_args()
    train(args.device,args.validate_only)
