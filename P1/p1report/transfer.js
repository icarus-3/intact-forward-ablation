(()=>{
const chooser=byId("transfer-seed");
const sc=db.conditions;
const seeds=db.seeds;
const all=seeds.length>1?["all",...seeds]:seeds;
choose(chooser,all,k=>k==="all"?"三种子均值":String(k));
let test="novel";
const ix=()=>seeds.indexOf(+chooser.value);
const filt=s=>ix()<0||s===+chooser.value;
const val=row=>ix()<0?row.mean:row.by_seed[ix()];
const group=(t,g)=>val(sc[t].rates[g]);
const shown=(t,g)=>{const r=sc[t].rates[g]; const count=ix()<0?r.hits.reduce((a,b)=>a+b,0):r.hits[ix()]; return count.toLocaleString("en-US")+" / "+(sc[t].n*(ix()<0?seeds.length:1)).toLocaleString("en-US");};
const buttons=[];
for(const [key,label] of Object.entries(cases)){
 const b=document.createElement("button");
 b.type="button";b.textContent=label;b.dataset.key=key;
 b.addEventListener("click",()=>{test=key;draw()});
 byId("condition").append(b);buttons.push(b);
}
function row(t,g,label,cls){
 const v=group(t,g);
 return '<div class="ratebar"><div><b>'+label+'</b><small>'+shown(t,g)+'</small></div><div class="rail"><div class="'+cls+'" style="width:'+Math.max(0,v)+'%"></div></div><strong>'+pct(v,2)+'</strong></div>';
}
function panel(pair){
 const native=pair[1],ref=group(test,native),sw=group(test,pair),fix=group(test,pair+"_lin");
 const gap=ref-sw, recovery=gap>1e-5?pct(100*(fix-sw)/gap,0):"—";
 const pack=['<div class="side"><div class="spread"><h4>固定 '+native+' 的 Actor</h4><span>恢复 '+recovery+'</span></div>',
    row(test,native,groupNames[native]+" 原配","bar-native"),row(test,pair,groupNames[pair]+" 直换","bar-raw"),row(test,pair+"_lin",groupNames[pair]+" 对齐","bar-fit"),
    '<div class="smallstat">对齐比直换 <b>'+sign(fix-sw,2)+'</b> 个百分点，较原配 <b>'+sign(fix-ref,2)+'</b> 个百分点</div></div>'];
 return pack.join("");
}
function mainTable(){
 const t=byId("transfer-table"),g=["B","D","BD","DB","BD_lin","DB_lin"];
 if(sc.novel.rates.frozen_B)g.push("frozen_B","frozen_D");
 t.tHead.innerHTML='<tr><th>条件</th>'+g.map(k=>'<th>'+groupNames[k]+'</th>').join("")+'</tr>';
 t.tBodies[0].innerHTML=Object.keys(cases).map(k=>{
 const td=g.map(key=>'<td title="'+shown(k,key)+'" class="'+(key.endsWith("_lin")?"a":key.startsWith("frozen")?"b":"")+'">'+pct(group(k,key),2)+'</td>').join("");
 return '<tr class="'+(test===k?"active":"")+'"><th scope="row">'+cases[k]+'</th>'+td+'</tr>';
 }).join("");
 byId("transfer-caption").textContent=ix()<0?"三种子等权平均":"种子 "+chooser.value;
}
function compare(){
 const chosen=seeds.filter(filt);
 const rows=Object.keys(db.alignment).filter(s=>filt(+s)).map(s=>db.alignment[s]);
 const score=(p,k)=>num(avg(rows.map(x=>x[p][k])),3);
 byId("r2-map").tBodies[0].innerHTML=["BD","DB"].map(k=>'<tr><th scope="row">'+k.split("").join("→")+'</th>'+["cosine_raw","cosine_mapped","r2","displacement_skill"].map(field=>'<td>'+score(k,field)+'</td>').join("")+'</tr>').join("");
 const rows2=db.response.filter(r=>filt(r.seed)&&r.intervention==="far");
 const cue=(pair,a)=>{const vals=rows2.filter(r=>r.pair===pair&&r.aligned===a).map(x=>x.cosine);if(vals.length!==chosen.length)throw Error("Missing responses");return avg(vals)};
 byId("cue").tBodies[0].innerHTML=["BD","DB"].map(pair=>{
 let x=cue(pair,false),y=cue(pair,true);
 return '<tr><th scope="row">'+groupNames[pair]+'</th><td>'+num(x,3)+'</td><td>'+num(y,3)+'</td><td>'+sign(y-x,3)+'</td></tr>';
 }).join("");
}
function draw(){
 for(const b of buttons)b.setAttribute("aria-pressed",String(b.dataset.key===test));
 byId("transfer-grid").innerHTML=["BD","DB"].map(panel).join("");
 byId("denom").textContent=sc[test].n.toLocaleString("en-US");
 const source=db.perSeed||{};
 const e=ix()<0?sc[test].effects:source[chooser.value][test].effects;
 byId("restored").innerHTML=["BD","DB"].map(k=>{
 const d=e[k+"_lin-raw"];
 return '<span>'+groupNames[k]+' 的对齐增益区间为 '+sign(d.lo,1)+' 至 '+sign(d.hi,1)+' 个百分点</span>';
 }).join("")+'<small>95% 配对场景区间，固定所选训练种子</small>';
 mainTable(); compare();
}
chooser.addEventListener("change",draw);
draw();
})();
