"""Cache the frozen ViT CLS output h on the training partition only.

No action or previous control parameters enter the cache. End-to-end inference always
re-encodes raw images with the saved frozen encoder and the original FP32 evaluator.
"""
import sys
import argparse
import os
import time
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import h5py
import hdf5plugin  # noqa: F401
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'a8'))
from design import read,write,digest
from locations import PROTOCOL

P1=ROOT/'results/p1'
CACHE=ROOT/'.cache/p1/cls'
TRAIN=ROOT/'grouped/train.h5'
NFRAMES=2097164

def orig(seed,group):
    assert group in ('B','D')
    return (ROOT/'results/a8' if seed==3072 else P1/str(seed))/group/'model'

def subhash(state,keys):
    s=hashlib.sha256()
    names=sorted(k for k in state if k.startswith(tuple(n+'.' for n in keys)))
    assert names
    for k in names:
        t=state[k].detach().cpu().contiguous()
        s.update(str((k,str(t.dtype),tuple(t.shape))).encode())
        s.update(t.numpy().tobytes())
    return s.hexdigest()

def fname(seed,group):
    return CACHE/f"{seed}{group}.npy"

def check_partition(f):
    expected=read(PROTOCOL/'episodes.json')
    assert expected==read(ROOT/'grouped/episodes.json')
    lengths=np.load(PROTOCOL/'episode_lengths.npy')
    tr=expected["splits"]["train"]
    assert len(tr)==16867 and len(set(tr))==len(tr)
    assert set(tr).isdisjoint(expected["splits"]["test"])
    assert np.array_equal(f["ep_len"][:],lengths[tr])
    assert f["pixels"].is_virtual and f["pixels"].shape==(NFRAMES,224,224,3)
    assert (ROOT/"hf/datasets/pusht_expert_train.h5").resolve()==Path(f['pixels'].virtual_sources()[0].file_name)

def source(seed,group,device):
    from policy import Policy
    m=orig(seed,group)
    policy=Policy(m,device=device)
    if seed==3072:
        assert policy.sha=={'B':'0e808c9df02987b1a16155e39a46ce6af6195660aa1e701d38119e06a1aa94db',
                            'D':'92f945f65e65b1534a25f8fa853a6164cd71cac7a82bf19ca1bbc944a3257bc9'}[group]
    else:
        assert policy.sha==read(m.parent/'train/training.json')['model_sha256']
    return policy

def cache_path(seed,group):
    f=fname(seed,group)
    record=f.with_suffix('.json')
    if record.exists():
        m=read(record)
        assert m['frames']==NFRAMES
        assert m['sha256']==digest(f)
        assert m['model_sha256']==digest(orig(seed,group)/'weights_epoch_1.pt')
        return f,m
    return f,None

@torch.inference_mode()
def extract(seed,group,bs,device,low,step_size,limit):
    path,done=cache_path(seed,group)
    if done:
        print("CLS already verified",path,flush=True);return
    if limit:
        path=path.with_name('dry-'+path.name)
    policy=source(seed,group,device)
    assert policy.model.frame_readout=='cls'
    metadata=dict(seed=seed,group=group,extractor=digest(Path(__file__)),frames=limit or NFRAMES,
                  model_sha256=policy.sha,encoder_sha256=subhash(policy.model.state_dict(),['encoder']),
                  projector_sha256=subhash(policy.model.state_dict(),['projector']),batch=bs,
                  episodes_sha256=digest(PROTOCOL/'episodes.json'),autocast='bf16' if low else 'float32',
                  device=device,threads=torch.get_num_threads(),dtype="float32",shape=[limit or NFRAMES,192],
                  part=step_size)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.mem')
    progress=path.with_suffix('.progress.json')
    start=0
    checks=[]
    prior=0.
    if temp.exists() and progress.exists():
        state=read(progress)
        assert state["settings"]==metadata
        start=state["offset"]
        prior=state["seconds"]
        checks=state['checks']
        m=np.lib.format.open_memmap(temp,mode='r+')
        assert np.isfinite(m[:start]).all() and m.shape==(metadata['frames'],192)
    else:
        m=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(metadata['frames'],192))
    print("CLS",metadata,start,flush=True)
    t=time.perf_counter()
    with h5py.File(TRAIN,'r',swmr=True) as f, ThreadPoolExecutor(max_workers=1) as pool:
        check_partition(f)
        pixels=f['pixels']
        n=metadata['frames']
        def gather(first):
            return pixels[first:min(n,first+step_size)]
        future=pool.submit(gather,start)
        for j in range(start,n,step_size):
            img=future.result()
            end=j+len(img)
            if end<n:
                future=pool.submit(gather,end)
            for off in range(0,len(img),bs):
                a=policy.images(img[off:off+bs])[:,0]
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=low):
                    h=policy.model.encoder(a,interpolate_pos_encoding=True).last_hidden_state[:,0].float()
                assert h.shape==(len(a),192)
                m[j+off:j+off+len(h)]=h.cpu().numpy()
                if off==0 and (j%(20*step_size)==0 or end==n):
                    ref=policy.model.encode({"pixels":a[:,None]})
                    z=policy.model.projector(h)
                    def dist(actual,expected):
                        return float((actual-expected).norm()/expected.norm().clamp_min(1e-8))
                    item=dict(index=j,n=len(h),h_error=dist(h,ref["h_repr"][:,0]),z_error=dist(z,ref["emb"][:,0]))
                    assert item['h_error']<.20 and item['z_error']<.25,item
                    checks.append(item)
            assert np.isfinite(m[j:end]).all()
            m.flush()
            elapsed=prior+time.perf_counter()-t
            state=dict(offset=end,seconds=elapsed,checks=checks,settings=metadata)
            write(progress,state)
            if j%(5*step_size)==0 or end==n:
                print("extract",seed,group,end,'/',n,round(end/elapsed,1),'fps',round((n-end)*elapsed/end/60,1),'min remaining',
                    "fp32 z relative",round(checks[-1]['z_error'],5),flush=True)
    assert not any(policy.counts.values())
    assert np.isfinite(m).all()
    del m
    temp.replace(path)
    write(path.with_suffix('.json'),dict(**metadata,sha256=digest(path),seconds=elapsed,checks=checks,control_calls=policy.counts))
    print('Cached',seed,group,path,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("group",choices=["B","D"])
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--step",type=int,default=2400)
    p.add_argument("--fp32",action='store_true')
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    assert args.limit==0 or 0<args.limit<NFRAMES
    extract(args.seed,args.group,args.batch,args.device,not args.fp32,args.step,args.limit)
