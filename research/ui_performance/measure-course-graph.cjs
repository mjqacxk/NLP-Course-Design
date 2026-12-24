const fs=require('node:fs')
const {chromium}=require(process.env.COURSE_PLAYWRIGHT||'playwright')
const percentile=(v,p)=>[...v].sort((a,b)=>a-b)[Math.ceil(v.length*p)-1]
;(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true})
 try {
  const page=await browser.newPage({viewport:{width:1366,height:900}})
  await page.addInitScript(()=>{
   window.paints=[]
   const clear=CanvasRenderingContext2D.prototype.clearRect
   CanvasRenderingContext2D.prototype.clearRect=function(...args){
    if(this.canvas.matches('.graph-canvas canvas'))window.paints.push(performance.now())
    return clear.apply(this,args)
   }
  })
  await page.goto('http://127.0.0.1:8768/#graph')
  await page.getByRole('button',{name:'全部概念',exact:true}).click()
  await page.waitForFunction(()=>document.querySelector('.graph-canvas canvas')?.width>1)
  const canvas=page.locator('.graph-canvas canvas')
  await canvas.scrollIntoViewIfNeeded()
  const rect=await canvas.boundingBox()
  const graph=await (await page.request.get('http://127.0.0.1:8768/api/course-graph?view=concepts&limit=300')).json()
  const switches=[]
  for(let i=0;i<6;i++){
   for(const [href,selector] of [['chat','.chat-page'],['graph','.graph-canvas canvas']]){
    switches.push(await page.evaluate(async({href,selector})=>{
     const start=performance.now()
     document.querySelector('a[href="#'+href+'"]').click()
     while(!document.querySelector(selector)?.getClientRects().length)await new Promise(requestAnimationFrame)
     await new Promise(requestAnimationFrame);await new Promise(requestAnimationFrame)
     return performance.now()-start
    },{href,selector}))
   }
  }
  await canvas.scrollIntoViewIfNeeded()
  const box=await canvas.boundingBox()
  const drags=[]
  for(let i=0;i<4;i++){
   await page.mouse.move(box.x+30,box.y+65)
   await page.mouse.down()
   await page.evaluate(()=>window.paints=[])
   await page.mouse.move(box.x+box.width*.75,box.y+90,{steps:45})
   await page.mouse.up()
   const times=await page.evaluate(()=>window.paints)
   drags.push(times.slice(1).map((t,j)=>t-times[j]))
  }
  const intervals=drags.flat()
  if(intervals.length<40)throw Error('insufficient canvas paints')
  const result={browser:browser.version(),viewport:[1366,900],nodes:graph.nodes.length,edges:graph.edges.length,switches,dragIntervals:drags,paintSamples:intervals.length,medianSwitchMs:percentile(switches,.5),p95SwitchMs:percentile(switches,.95),medianPaintIntervalMs:percentile(intervals,.5),p95PaintIntervalMs:percentile(intervals,.95)}
  fs.writeFileSync(process.argv[2],JSON.stringify(result,null,2))
  console.log(result.nodes,result.edges,result.medianSwitchMs,result.p95SwitchMs,result.medianPaintIntervalMs,result.p95PaintIntervalMs)
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
