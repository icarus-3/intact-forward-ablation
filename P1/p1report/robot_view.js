(()=>{
const data=db.rtMedia;
const picker=byId("robot-pick"), r=byId("arm-range"),button=byId("arm-play"),keys=["arm-l","arm-r"];
const labels={B:"B 直接",D:"D 直接",P:"平均轨迹",Br:"B 修正",Dr:"D 修正"};
const tasks={adjust_bottle:"调瓶",grab_roller:"抓滚筒"};
const choice={dev:"开发样例",start:"首个场景",direct_gain:"D 达标，B 失败",direct_loss:"B 达标，D 失败",guide_gain:"D 修正达标，B 修正失败",guide_loss:"B 修正达标，D 修正失败",guide_any:"辅助对照中有成功"};
let timer=null,item=null;
const current=k=>item.models[byId(k).value];
function stop(){
 if(timer!==null)clearInterval(timer);timer=null;
 button.textContent=+r.value===+r.max?"重播":"播放";
}
function frame(){
 for(const k of keys){
  const m=current(k);
  const index=Math.min(+r.value,m.frames.length-1);
  const image=byId(k+"-frame");
  image.src=m.frames[index];
  const done=index===m.frames.length-1;
  image.style.objectFit=done?"contain":"cover";
  let state=byId(k+"-label");
  state.className=done?(m.success?"ok":"no"):"";
  state.textContent=done?m.commands+" 步"+(m.success?"达标":"未达标"):"第 "+(index*5)+" 步";
 }
 const final=Math.max(...keys.map(q=>current(q).commands));
 byId("arm-time").textContent=Math.min(5*Number(r.value),final)+" / "+final;
 if(+r.value>=+r.max)stop();
}
function init(){
 r.max=String(Math.max(...keys.map(k=>current(k).frames.length-1)));r.value=r.max;stop();frame();
}
function change(){
 item=data[+picker.value];
 const options=Object.keys(item.models);
 for(const k of keys){choose(byId(k),options,x=>labels[x]);}
 byId("arm-l").value=item.left;byId("arm-r").value=item.right;
 byId("arm-goal").src=item.goal;
 byId("arm-goal-name").textContent="训练示范 "+item.models.B.goal_id;
 const why=item.tag==="start"?"这是该任务第一个通过环境初始化的场景，按预定顺序选取。":"按训练种子、场景编号排序，取尚未展示且符合标注成败条件的第一对。";
 byId("arm-case").textContent="场景 "+item.scene+"，训练种子 "+item.training_seed+"。"+why+" 每 5 条关节指令记录一张模型实际看到的画面，最后一帧显示终止时的完整相机画面。横轴按指令条数对齐，执行时长可能不同。";
 init();
}
choose(picker,data.map((_,i)=>i),i=>tasks[data[i].task]+" · "+choice[data[i].tag]);
for(const k of keys)byId(k).addEventListener("change",init);
picker.addEventListener("change",change);
r.addEventListener("input",()=>{stop();frame()});
button.addEventListener("click",()=>{
 if(timer!==null){stop();return;}
 if(+r.value===+r.max)r.value=0;
 frame();button.textContent="暂停";timer=setInterval(()=>{r.stepUp();frame()},155);
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
change();
})();
