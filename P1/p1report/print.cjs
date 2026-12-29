// Offline print and mechanical overflow checks, in addition to visual PDF inspection.
const {chromium}=require('playwright');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
(async()=>{
 const [,,source,target]=process.argv;
 const browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({offline:true,viewport:{width:794,height:1123}});
  await page.emulateMedia({media:'print',colorScheme:'light'});
  await page.goto(pathToFileURL(path.resolve(source)).href);
  const layout=await page.evaluate(async()=>{
    await document.fonts.ready;
    await Promise.all(Array.from(document.images,q=>q.decode()));
    return Array.from(document.querySelectorAll('.page'),(p)=>{
      const b=p.getBoundingClientRect(),m=p.querySelector('main').getBoundingClientRect(),f=p.querySelector('footer').getBoundingClientRect();
      const bad=Array.from(p.querySelectorAll('td,th,h1,h2,h3,div,article,table,p,footer,main,span,label'))
        .filter(e=>e.clientWidth>0&&(e.scrollWidth-e.clientWidth>1.5||e.getBoundingClientRect().right>b.right-20))
        .map(e=>e.tagName+' '+e.innerText.slice(0,14));
      return {height:b.height,space:f.top-m.bottom,rows:p.querySelectorAll("tbody tr").length,images:p.querySelectorAll('img').length,bad,
       placeholder: /undefined|NaN|%%|\bNone\b/.test(p.innerText)};
    });
  });
  console.log(layout);
  assert.equal(layout.length,2);
  assert.deepEqual(layout.map(v=>v.rows),[10,4]);
  assert.deepEqual(layout.map(v=>v.images),[0,8]);
  for(const p of layout){
    assert.deepEqual(p.bad,[]);
    assert.equal(p.placeholder,false);
    assert(p.space>=6);
  }
  await page.pdf({path:target,preferCSSPageSize:true,format:"A4",printBackground:true,displayHeaderFooter:false});
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
