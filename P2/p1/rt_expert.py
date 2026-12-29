"""Re-render reference joint commands using the exact evaluator's physics and renderer."""
import argparse
import gc
import time
import hashlib
import json
import numpy as np
import resource
from rt_adapter import demo, demo_info, obj, pose, rgb, qpos, make, HERE

def measure(env):
    actor = obj(env)
    grip = len(env.get_gripper_actor_contact_position(actor.get_name()))
    xyz = actor.get_functional_point(0)[:3] if env.task_name=="adjust_bottle" else pose(env)[:3]
    return np.r_[pose(env),xyz,grip,float(env.check_success())]

def arm_state(env):
    return np.asarray(env.robot.get_left_arm_real_jointState()+env.robot.get_right_arm_real_jointState(),np.float32)

def write_npz(file, **x):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.part')
    with tmp.open("wb") as f:
        np.savez_compressed(f,**x)
    tmp.replace(file)

def process(task,index,physical=True,draw=1):
    import cv2
    cv2.setNumThreads(1)
    seed,a,s,img=demo(task,index)
    src=demo_info(task)[1][index]
    t=time.time()
    env=make(task,seed,not physical)
    start=time.time()
    states=[measure(env)]
    commands=[qpos(env)]
    actual=[arm_state(env)]
    np.testing.assert_allclose(commands[0],s[0],atol=0.0002)
    frames=[rgb(env)]
    snaps=[0]
    assert not env.check_success()
    for j,x in enumerate(a,1):
        env.take_action(x)
        assert j==env.take_action_cnt
        states.append(measure(env))
        commands.append(qpos(env))
        actual.append(arm_state(env))
        if j%draw==0 or env.eval_success or j==len(a):
            frames.append(rgb(env))
            snaps.append(j)
        if env.eval_success:break
    assert bool(env.eval_success)==bool(env.check_success())
    delta=np.abs(np.asarray(commands[1:-1])-a[:j-1])
    result=dict(task=task,index=index,seed=seed,original=hashlib.sha256(src.read_bytes()).hexdigest(),
                steps=j,available=len(a),model=int(getattr(env,'model_id',-1)),side=int(getattr(env,'qpose_tag',-1)),success=bool(env.eval_success),
                points=int(np.max(np.asarray(states)[:,10])),lift=round(float(np.max(np.asarray(states)[:,2])-states[0][2]),6),
                setup=round(start-t,3),sim=round(time.time()-start,3),action_mae=float(delta.mean()),
                rgb_mae=float(np.abs(img.astype(float)-frames[0]).mean()),rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    suffix='' if draw==1 and physical else '_check'
    dest=HERE/'expert'/ (task+suffix)/f'{index:03d}.npz'
    write_npz(dest,meta=json.dumps(result),commands=commands,actual=actual,states=states,
              actions=a[:j],rgb=frames,ticks=snaps)
    print(json.dumps(result),flush=True)
    env.close_env(clear_cache=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument('ids',nargs="*",type=int)
    p.add_argument('--full-render',action='store_true')
    p.add_argument('--draw',type=int,default=1)
    args=p.parse_args()
    for i in args.ids or range(50):
        if (HERE/'expert'/args.task/f'{i:03d}.npz').exists() and not args.full_render and args.draw==1:
            print("exists",args.task,i);continue
        process(args.task,i,not args.full_render,args.draw)
        gc.collect()

if __name__=="__main__":main()
