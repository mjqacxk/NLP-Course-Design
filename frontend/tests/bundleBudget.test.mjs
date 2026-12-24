import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,statSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

test('the initial page stays below 400 KB and leaves graph/math engines lazy',()=>{
  const root=fileURLToPath(new URL('../dist/',import.meta.url))
  const manifest=JSON.parse(readFileSync(root+'.vite/manifest.json','utf8'))
  const seen=new Set()
  function visit(key){
    if(seen.has(key))return
    seen.add(key)
    for(const dependency of manifest[key].imports||[])visit(dependency)
  }
  visit('index.html')
  const files=[...seen].map(key=>manifest[key].file)
  assert.ok(files.every(file=>!file.includes('/graph-')&&!file.includes('/markdown-')))
  const bytes=files.reduce((total,file)=>total+statSync(root+file).size,0)
  assert.ok(bytes<400000,`Initial JavaScript is ${bytes} bytes; lazy view dependencies may have become eager`)
})
