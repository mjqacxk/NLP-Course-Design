import {useEffect,useState} from 'react'
import {practiceIndex} from './practiceMatch'
import type {CourseSource} from './SourceViewer'

type Exercise={id:string;question:string;answer:string;sources:Record<string,CourseSource>}
type Attempt={exercise:Exercise;draft:string;status:'待复习'|'已掌握'}
const storageKey='nlp-course-practice-v1'
function attempts():Record<string,Attempt>{
  try{return JSON.parse(localStorage.getItem(storageKey)||'{}')||{}}catch{return {}}
}
let bank:Promise<ReturnType<typeof practiceIndex<Exercise>>>|undefined
async function related(question:string,sources:CourseSource[]){
  bank??=fetch('/api/course-rounds/dataset/latest').then(async r=>{
    if(!r.ok)throw Error('课程题库读取失败')
    return practiceIndex((await r.json()).questions as Exercise[])
  }).catch(e=>{bank=undefined;throw e})
  return (await bank)(question,sources)
}
function ExerciseCard({exercise,initial}:{exercise:Exercise;initial?:Attempt}){
  const [draft,setDraft]=useState(initial?.draft||''),[revealed,setRevealed]=useState(false)
  const [status,setStatus]=useState<string>(initial?.status||'')
  function mark(value:Attempt['status']){
    try{localStorage.setItem(storageKey,JSON.stringify({...attempts(),[exercise.id]:{exercise,draft,status:value}}));setStatus(value);window.dispatchEvent(new Event(storageKey))}
    catch{setStatus('浏览器未能保存记录')}
  }
  return <section className="practice-card"><strong>{exercise.question}</strong><textarea aria-label="我的练习答案" placeholder="先写下你的理解…" value={draft} onChange={e=>{setDraft(e.target.value);setRevealed(false);setStatus('')}}/>
    {!revealed?<button disabled={!draft.trim()} onClick={()=>setRevealed(true)}>核对参考答案</button>:<><p>{exercise.answer}</p><button onClick={()=>mark('待复习')}>加入复习</button> <button onClick={()=>mark('已掌握')}>标为已掌握</button></>}
    <small role="status">{status}</small></section>
}
export function PracticeAction({question,sources}:{question:string;sources:CourseSource[]}){
  const [exercise,setExercise]=useState<Exercise>(),[note,setNote]=useState('')
  return <><button className="copy-button" onClick={async()=>{if(exercise){setExercise(undefined);return}setNote('正在匹配…');try{const x=await related(question,sources);setExercise(x);setNote(x?'':'当前依据没有匹配的练习。')}catch{setNote('题库读取失败，可重试。')}}}>{exercise?'收起练习':'练一道相关题'}</button><small role="status">{note}</small>{exercise&&<ExerciseCard key={exercise.id} exercise={exercise} initial={attempts()[exercise.id]}/>}</>
}
export function PracticeHistory(){
  const [saved,setSaved]=useState(attempts)
  useEffect(()=>{const refresh=()=>setSaved(attempts());window.addEventListener(storageKey,refresh);window.addEventListener('storage',refresh);return()=>{window.removeEventListener(storageKey,refresh);window.removeEventListener('storage',refresh)}},[])
  const rows=Object.values(saved).sort((a,b)=>Number(b.status==='待复习')-Number(a.status==='待复习'))
  return <section><h2>随堂练习 · {rows.length}</h2>{rows.length?rows.map(r=><details key={r.exercise.id}><summary>{r.status} · {r.exercise.question}</summary><ExerciseCard exercise={r.exercise} initial={r}/></details>):<p>完成回答下方的相关练习后，可在这里重做。</p>}</section>
}
