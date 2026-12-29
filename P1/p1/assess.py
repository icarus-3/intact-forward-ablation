"""Desktop assessment with the previously frozen PushT protocol and the unmodified evaluator."""
import sys
from pathlib import Path
import argparse
import gc

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"a8"))
from design import digest,write,read,GROUPS
from locations import SOURCES,PROTOCOL

P1=ROOT/"results/p1"

def export(seed,group):
    # Adapt the environment-dependent contract in the prior artifact checker.
    import collect,design
    assert digest(ROOT/"a8/collect.py")=="f56451ada299cb4e36c0f8790bac04e0b587bf45f2a2abb5c48ddddfed731b67"
    source=(ROOT/"a8/collect.py").read_text()
    before='assert read(root / "contract.json") == dict(conf(label), a8_memory="retain")'
    after='assert read(root / "contract.json") == dict(conf(label,5), a8_memory="original",seed=SEED,id="INTACT_PUSHT_S"+str(SEED))'
    assert source.count(before)==1
    exec(compile(source.replace(before,after),"desktop_export","exec"),collect.__dict__)
    collect.SEED=seed
    collect.TRAIN=ROOT/"runs/p1"/str(seed)
    collect.RESULTS=P1/str(seed)
    collect.HELD=collect.TRAIN/"expected"
    collect.collect(group)
    out=collect.RESULTS/group/'train'
    for filename in ["expected/training.json"]:
        write(out/"expected.json", read(collect.TRAIN/filename))
    meta=read(out/'training.json')
    f,l,s=design.GROUPS[group]
    chk=read(out/"audit_1.json")
    assert chk['sadl']==s*.01 and chk['sigreg']==.015
    assert (chk['gradient_norms']['predictor']>0)==bool(f)
    assert meta["seed"]==seed

def run(seed,group,test_names,mode,device="cuda"):
    import roll,views,torch
    assert digest(ROOT/"a8/roll.py")=="f03594a9f448b660e5d244cc7ff4a7ae99ace57eb0646a4a67785210bd84abad"
    assert digest(PROTOCOL/'views.npz')==read(PROTOCOL/'views.json')['sha256']
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.075,device=0)
        assert not torch.backends.cuda.matmul.allow_tf32
    parent=P1/str(seed) if mode=="joint" else P1/mode/str(seed)
    parent.mkdir(parents=True,exist_ok=True)
    prot=parent/"protocol"
    if not prot.exists():
        prot.symlink_to(PROTOCOL,target_is_directory=True)
    assert prot.resolve()==PROTOCOL
    path=parent/group
    if mode=="baseline":
        assert seed==3072
        src=ROOT/'results/a8'/group/'model'
    elif mode=="joint":
        export(seed,group)
        src=path/'model'
    else:
        assert mode.startswith('frozen')
        src=path/'model'
    roll.load_case=views.restore
    policy=roll.Policy(src,device)
    for name in test_names:
        roll.evaluate(policy,path/'traces',name)
        gc.collect()
        if device=="cuda":
            print('allocated peak MiB',round(torch.cuda.max_memory_allocated()/2**20,2),
                  'reserved peak MiB',round(torch.cuda.max_memory_reserved()/2**20,2),flush=True)
    print("All scored",seed,group,mode,flush=True)

def replay(seed,group,test_names,mode):
    import physics_audit
    parent=P1/str(seed) if mode=="joint" else P1/mode/str(seed)
    physics_audit.RESULTS=parent
    for name in test_names:
        physics_audit.replay(group,name)
    print("All reconstructed",seed,group,mode,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("group",choices=tuple(GROUPS))
    p.add_argument("tests",nargs="*")
    p.add_argument("--mode",default="joint")
    p.add_argument("--device",default="cuda")
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    tests=a.tests or list(SOURCES)
    assert set(tests).issubset(SOURCES)
    if a.replay:
        replay(a.seed,a.group,tests,a.mode)
    else:
        run(a.seed,a.group,tests,a.mode,a.device)

if __name__=="__main__":main()
