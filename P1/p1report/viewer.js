(()=>{
const all=JSON.parse(byId("rollouts").textContent);
const seeds=byId("view-seed"),sel=byId("view-case"),play=byId("play"),range=byId("player");
const labels={typical:"中位位移",BD_gain:"B/D 对齐后达标",DB_gain:"D/B 对齐后达标",f_gain:"只在冻结 D 达标",f_loss:"只在冻结 B 达标"};
const sides=["left","right"];
let timer=null, current,items;
function stop(){
 if(timer!==null) {clearInterval(timer);timer=null;}
 play.textContent=+range.value===+range.max?"重播":"播放";
}
function draw(){
 const t=+range.value;
 for(const key of sides){
  const movie=current.models[byId(key).value],hit=movie.hit;
  byId(key+"-view").src=movie.rgb[Math.min(t,movie.rgb.length-1)];
  const out=byId(key+"-out"),win=hit&&hit<=t;
  out.className=win?"ok":t===50?"no":"";
  out.textContent=win?"第 "+hit+" 步达标":t===50?"未达标":"第 "+t+" 步";
 }
 byId("step").textContent=t+" / "+range.max;
 if(t>=+range.max)stop();
}
function reset(){
 range.max=String(Math.max(...sides.map(k=>current.models[byId(k).value].rgb.length-1)));
 range.value=range.max; stop(); draw();
}
function change(){
 current=items[+sel.value];
 for(const key of sides){
  choose(byId(key),Object.keys(current.models),k=>groupNames[k]);
  byId(key).value=current[key];
 }
 byId("goal-view").src=current.goal;
 byId("goal-out").textContent="示范 +"+current.horizon+" 步";
 const where=current.episode>=0?"轨迹 "+current.episode+" 的第 "+current.offset+" 步":"配对场景 "+(current.index+1);
 const why=current.tag!=="typical"?"这是定向选择的例子。在需要推动或旋转、且指定两组一胜一负的回合中取物块位移最接近中位数的一条。":"此例的选取与成败无关。"+(current.episode<0?"按三个形状各自的位移中位数，选联合距离最近的同一起点。":"在需要推动或旋转的回合中，取位移最接近中位数的一条。清空历史和远目标共用该起点。");
 byId("sample").textContent=where+"。"+why+" 单例仅供观察，整体判断请参考成功率。";
 reset();
}
function seed(){
 items=all[seeds.value];
 choose(sel,items.map((x,i)=>i),j=>cases[items[j].test]+" · "+labels[items[j].tag]);
 const j=items.findIndex(r=>r.tag==="BD_gain");
 if(j>=0)sel.value=String(j);change();
}
choose(seeds,Object.keys(all),k=>k);
byId("view-seed-wrap").hidden=Object.keys(all).length<2;
for(const k of sides)byId(k).addEventListener("change",reset);
seeds.addEventListener("change",seed);sel.addEventListener("change",change);
range.addEventListener("input",()=>{stop();draw()});
play.addEventListener("click",()=>{
 if(timer!==null){stop();return;}
 if(+range.value>=+range.max)range.value="0";
 draw();play.textContent="暂停";timer=setInterval(()=>{range.stepUp();draw()},120);
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
seed();
})();
