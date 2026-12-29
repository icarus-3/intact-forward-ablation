const { chromium } = require('playwright');
const {pathToFileURL} = require('node:url');
const path=require('node:path');
const fs=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
 const [,,file,folder]=process.argv;
 const url=pathToFileURL(path.resolve(file)).href;
 const browser=await chromium.launch({headless:true});
 fs.mkdirSync(folder,{recursive:true});
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1440,height:1000},reducedMotion:"reduce"});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if (!/^(file|data):/.test(r.url()))errors.push(r.url().slice(0,90))});
  await page.goto(url);
  await page.evaluate(()=>document.fonts.ready);
  assert.deepEqual(errors,[]);
  const result=await page.evaluate(async()=>{
    const ok=(x,msg)=>{if(!x)throw Error(msg)};
    const playcases=JSON.parse(byId('rollouts').textContent);
    let checked=0,shots=0;
    ok(!document.body.innerText.match(/undefined|NaN|%%/),'unsubstituted data');
    const ids=Array.from(document.querySelectorAll('[id]'),q=>q.id);
    ok(new Set(ids).size===ids.length,'duplicate id');
    for(const a of document.querySelectorAll('a[href^="#"]'))ok(document.querySelector(a.getAttribute("href")),'nav');
    for(const seed of byId('transfer-seed').options){
      byId("transfer-seed").value=seed.value;
      byId("transfer-seed").dispatchEvent(new Event('change'));
      for(const b of byId("condition").children){
        b.click();
        const t=db.conditions[b.dataset.key];
        const order=['D','BD','BD_lin','B','DB','DB_lin'];
        const values=Array.from(document.querySelectorAll('#transfer-grid .ratebar strong'),q=>q.textContent);
        ok(order.every((k,i)=>{const r=t.rates[k];const a=seed.value==="all"?r.mean:r.by_seed[db.seeds.indexOf(+seed.value)];
          return values[i]===a.toFixed(2)+"%";}),'pair values');
        const count=document.querySelectorAll('#transfer-table tbody tr').length;
        ok(count===6 && document.querySelectorAll('#transfer-table tbody tr.active').length===1,'table dimension');
        checked++;
      }
    }
    for(const seed of byId('view-seed').options){
      const list=playcases[seed.value];
      byId("view-seed").value=seed.value;
      byId("view-seed").dispatchEvent(new Event('change'));
      ok(list.length===byId('view-case').options.length,'case count');
      for(let j=0;j<list.length;j++){
        byId('view-case').value=String(j);
        byId('view-case').dispatchEvent(new Event("change"));
        const c=list[j], el=byId("left");
        ok(byId("goal-view").src===c.goal,'goal');
        ok(el.value===c.left && byId("right").value===c.right,'default sides');
        for(const k of el.options){
          el.value=k.value;el.dispatchEvent(new Event("change"));
          const m=c.models[k.value];
          ok(byId("left-view").src===m.rgb.at(-1),'last frame');
          byId('player').value='0';byId('player').dispatchEvent(new Event("input"));
          ok(byId("left-view").src===m.rgb[0],'first frame');
          shots++;
        }
      }
    }
    let robot=0;
    if(byId('robot-pick')){
      for(const item of byId('robot-pick').options){
        byId('robot-pick').value=item.value;
        byId('robot-pick').dispatchEvent(new Event('change'));
        const story=db.rtMedia[Number(item.value)];
        for(const k of byId('arm-r').options){
          const target=story.models[k.value];
          byId('arm-r').value=k.value;byId('arm-r').dispatchEvent(new Event('change'));
          ok(byId('arm-r-frame').src===target.frames.at(-1),'robot final');
          byId('arm-range').value=0;byId('arm-range').dispatchEvent(new Event('input'));
          ok(byId('arm-r-frame').src===target.frames[0],'robot initial');
          robot++;
        }
      }
    }
    return {checked,shots,robot,n:db.seeds.length};
  });
  console.log('checked',result);
  await page.reload();
  await page.locator('#play').click();
  await page.waitForTimeout(405);
  await page.locator('#play').click();
  assert(Number(await page.inputValue('#player'))>=1);
  await page.reload();
  const widths=[1440,880,390,320];
  for(const w of widths){
   await page.setViewportSize({width:w,height:w>=800?980:844});
   const test=await page.evaluate(async()=>{
    await document.fonts.ready;
    await Promise.all(Array.from(document.images).map(im=>im.decode()));
    const bad=Array.from(document.querySelectorAll('main,section,.frame,.side,.panel,.cards article,.wrap,.pickers,.spread,.heading,details[open]'))
      .filter(e=>e.scrollWidth>e.clientWidth+2&&e.clientWidth>0).map(e=>[e.id||e.className,e.clientWidth,e.scrollWidth]);
    return {width:document.documentElement.scrollWidth,bad,height:document.documentElement.scrollHeight};
   });
   console.log(w,test);
   if(w===1440||w===390) {
     await page.evaluate(()=>window.scrollTo(0,0));
     await page.screenshot({path:path.join(folder,"top"+w+".png")});
     await page.locator('#exchange').screenshot({path:path.join(folder,"exchange"+w+".png")});
     await page.locator('#viewer').screenshot({path:path.join(folder,"viewer"+w+".png")});
     for(const name of ['robot-view','readouts','freeze','robust','factors','robot']){
       const handle=page.locator('#'+name);
       if(await handle.count())await handle.screenshot({path:path.join(folder,name+w+'.png')});
     }
   }
   assert.equal(w,test.width);assert.deepEqual(test.bad,[]);
   const expanded=await page.evaluate(async()=>{
     const details=[...document.querySelectorAll("details:not([open])")];
     details.forEach(d=>d.open=true);
     await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
     const result={width:document.documentElement.scrollWidth,unreachable:[]};
     for(const grid of document.querySelectorAll(".scroll table")){
       const box=grid.closest(".scroll");
       if(box.scrollWidth<=box.clientWidth+2)continue;
       box.scrollLeft=box.scrollWidth;
       if(box.tabIndex!==0||box.scrollLeft<1||box.scrollWidth-box.clientWidth-box.scrollLeft>2)
         result.unreachable.push(grid.id||grid.innerText.slice(0,35));
       box.scrollLeft=0;
     }
     details.forEach(d=>d.open=false);
     return result;
   });
   assert.equal(expanded.width,w);assert.deepEqual(expanded.unreachable,[]);
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
