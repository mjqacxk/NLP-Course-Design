import fs from 'node:fs'
import {practiceIndex} from '../frontend/src/practiceMatch.ts'
const cases=JSON.parse(fs.readFileSync(new URL('./practice_paraphrases.json',import.meta.url),'utf8').replace(/^\uFEFF/,''))
const response=await fetch('http://127.0.0.1:8768/api/course-rounds/dataset/latest')
if(!response.ok)throw Error('course bank unavailable')
const {questions}=await response.json()
const match=practiceIndex(questions)
function previous(query,pages){
 const terms=query.toLowerCase().match(/[a-z][a-z0-9-]+|[\u3400-\u9fff]{2,}/g)||[]
 return questions.filter(q=>q.answer&&q.question!==query).map(q=>{
 const refs=Object.values(q.sources)
 const same=refs.some(r=>pages.some(p=>p.document_id===r.document_id))
 const hit=refs.some(r=>pages.some(p=>p.document_id===r.document_id&&p.page_start===r.page_start))
 const words=terms.filter(t=>q.question.toLowerCase().includes(t)).length
 return {q,score:8*hit+Number(same)+2*words,allowed:hit||same&&words>0}
 }).filter(r=>r.allowed).sort((a,b)=>b.score-a.score)[0]?.q
}
const rows=cases.flatMap(([id,query])=>{
 const target=questions.find(q=>q.id===id)
 return [0,1].map(offset=>{
 const pages=Object.values(target.sources).map(r=>({...r,page_start:r.page_start+offset}))
 return {id,query,offset,old:previous(query,pages)?.id??null,current:match(query,pages)?.id??null}
 })
})
const result={bankSize:questions.length,rows}
fs.writeFileSync(new URL('./practice_paraphrase_scores.json',import.meta.url),JSON.stringify(result,null,2))
for(const offset of [0,1])console.log(offset,...['old','current'].map(k=>rows.filter(r=>r.offset===offset&&r[k]===r.id).length))
