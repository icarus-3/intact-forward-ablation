"""RoboTwin 11702113, head RGB and joint control. No motion planning, point clouds or RT shaders.
Source is adapted in memory so the pinned repository remains pristine.
"""
import sys
import os
import importlib
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
import yaml
import numpy as np

HERE=Path(__file__).resolve().parents[1]/"robot"
RT=HERE/"RoboTwin"

def replace_block(src, start, stop, part):
    a=src.index(start)
    b=src.index(stop,a+len(start))
    return src[:a]+part+src[b:]

class Headless(SourceFileLoader):
    def get_code(self, fullname):
        src=Path(self.path).read_text()
        if fullname=='envs.robot.planner':
            # The self-contained, original 200-step gripper initialization only.
            import textwrap
            grip=src[src.index('        def plan_grippers('):src.index('        def _trans_from_world_to_base')]
            src=replace_block(src,'try:\n','class MplibPlanner:',"class CuroboPlanner:\n    def __init__(self,*a,**kw): pass\n"+textwrap.indent(textwrap.dedent(grip),"    ")+"\n")
        elif fullname=='envs.utils.rand_create_cluttered_actor':
            src=src.replace('same_obj = get_all_cluttered_objects()', 'same_obj = {}, [], {}')
        elif fullname=='envs._base_task':
            src=replace_block(src,'        sapien.render.set_camera_shader_dir','        # declare sapien scene',f'        sapien.render.set_camera_shader_dir("{os.environ.get("RT_SHADER","default")}")\n')
            src=src.replace('shadow = kwargs.get("shadow", True)','shadow = False')
            src=src.replace('set_global_config(max_num_materials=50000, max_num_textures=50000)','set_global_config(max_num_materials=4096, max_num_textures=4096)')
            src=src.replace('        print(f"step: ','        # print(f"step: ')
        else:
            assert "import open3d as o3d" in src
            src=src.replace("import open3d as o3d", "# RGB only")
        return compile(src,self.path,'exec')

class Finder:
    def find_spec(self, fullname, path, target=None):
        if fullname in {'envs.robot.planner','envs._base_task','envs.utils.save_file','envs.camera.camera','envs.utils.rand_create_cluttered_actor'}:
            f=str(RT/(fullname.replace('.','/')+'.py'))
            return spec_from_file_location(fullname,f,loader=Headless(fullname,f))

assert Path.cwd()==RT
sys.meta_path.insert(0,Finder())

def demo_info(task):
    b=HERE/f'demonstrations/{task}/{task}/aloha_agilex'
    files=sorted(b.glob('data/*.hdf5'))
    seeds=[int(x) for x in (b/'seed.txt').read_text().split()]
    assert len(seeds)==len(files)==50
    return seeds,files

def demo(task,index):
    import h5py,cv2
    seeds,files=demo_info(task)
    with h5py.File(files[index]) as f:
        def read(x):
            return np.concatenate([f[x][hand+'_'+mode+'_joint_states'][:] for hand in ['left','right'] for mode in ['arm','ee']],-1)
        s,a=read('state'),read('action')
        assert np.allclose(s[1:],a[:-1])
        img=cv2.imdecode(np.frombuffer(f['vision/cam_head/colors'][0],np.uint8),cv2.IMREAD_COLOR)
    return seeds[index],a,s,img[:,:,::-1]

def make(task,seed,updates=True):
    cls=getattr(importlib.import_module('envs.'+task),task)
    args=yaml.safe_load((RT/'env_cfg/task_config/demo_clean.yml').read_text())
    assert not args['domain_randomization']['cluttered_table']
    args['camera']['collect_wrist_camera']=False
    args.update(task_name=task,seed=int(seed),now_ep_num=0,eval_mode=True,render_freq=0,collect_data=False,save_freq=None,save_data=False,eval_video_log=False,need_plan=False,dual_arm_embodied=True)
    for hand in ['left','right']:
        args[hand+'_robot_file']='./assets/embodiments/aloha-agilex'
        args[hand+'_embodiment_config']=yaml.safe_load((RT/'assets/embodiments/aloha-agilex/config.yml').read_text())
    env=cls()
    env.setup_demo(**args)
    assert env.eval_mode and env.step_lim>0 and not env.eval_success
    if not updates:
        # Raster only on observation; no rendering during physics integration.
        env._update_render=lambda:None
    return env

def rgb(env):
    env.scene.update_render()
    cam=env.cameras.static_camera_list[env.cameras.head_camera_id]
    cam.take_picture()
    return np.clip(cam.get_picture("Color")[:,:,:3]*255,0,255).astype('uint8')

def qpos(env):
    return np.asarray(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState(),np.float32)

def obj(env):
    return getattr(env,{'adjust_bottle':'bottle','grab_roller':'roller','stack_blocks_two':'block1'}[env.task_name])

def pose(env):
    p=obj(env).get_pose()
    return np.r_[p.p,p.q]

if __name__=="__main__":
    import argparse,cv2,time
    p=argparse.ArgumentParser()
    p.add_argument('--task',default='adjust_bottle')
    p.add_argument('--idx',type=int,default=0)
    p.add_argument('--length',type=int,default=800)
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    t=time.time()
    seed,a,s,img=demo(args.task,args.idx)
    print("recording",seed,len(a),img.shape,a[0],flush=True)
    env=make(args.task,seed,not args.fast)
    print("setup",time.time()-t,env.step_lim,pose(env),getattr(env,'model_id',None),qpos(env),flush=True)
    t=time.time()
    start=rgb(env)
    print("first frame",time.time()-t,start.shape,start.mean(),flush=True)
    t=time.time()
    frames=[start]
    for i,act in enumerate(a[:args.length]):
        env.take_action(act)
        if (i+1)%5==0:frames.append(rgb(env))
        if (i+1)%25==0:
            print("step",i+1,round(time.time()-t,2),pose(env)[:3],qpos(env)[[6,13]],flush=True)
        if env.eval_success:break
    frames.append(rgb(env))
    print('result',env.eval_success,env.take_action_cnt,pose(env),time.time()-t,flush=True)
    preview=np.hstack([cv2.resize(img,(start.shape[1],start.shape[0])),start,frames[len(frames)*2//3],frames[-1]])
    cv2.imwrite(str(HERE/f'{args.task}_{args.idx}.jpg'),preview[:,:,::-1])
    env.close_env()
