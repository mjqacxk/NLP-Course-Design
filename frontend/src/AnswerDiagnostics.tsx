import {useEffect, useState} from 'react'
import {LoaderCircle} from 'lucide-react'

export type AnswerMetadata = {
  answer_cache_hit?:boolean,
  citation_validation?:string,
  verification?:{retained_claims:number;removed_claims:number;automatic:boolean},
  timings?:Record<string,number>
}

const labels:Record<string,string> = {queue_s:'等待服务', reader_queue_s:'等待阅读器',
  retrieval_s:'检索课件（含检索服务等待）', generation_s:'组织回答', verification_s:'逐条核对', citation_repair_s:'核对课件摘录', total_s:'总耗时'}

export function AnswerDiagnostics({metadata}:{metadata?:AnswerMetadata}) {
  if(!metadata?.timings)return null
  const verification=metadata.verification
  const citationLabel=metadata.citation_validation==='explanation_source_bound'?'课件辅助讲解 · 引用可查看':metadata.citation_validation==='literal_excerpt_checked'?'课件原文摘录':'回答耗时'
  return <details className="answer-diagnostics"><summary>
    {verification?`模型复核 · 保留 ${verification.retained_claims} 条陈述`:citationLabel}
    {metadata.timings.total_s!=null&&<span>{metadata.timings.total_s.toFixed(1)} 秒{metadata.answer_cache_hit?' · 已复用本地回答':''}</span>}
  </summary><div>
    {verification&&<p>模型逐条复核后移除 {verification.removed_claims} 条。可点击课件引用核对。</p>}
    <dl>{Object.entries(metadata.timings).filter(([key])=>labels[key]).map(([key,value])=>
      <div key={key}><dt>{labels[key]}</dt><dd>{value.toFixed(2)} 秒</dd></div>)}</dl>
  </div></details>
}

export function AnswerProgress({message}:{message:string}) {
  const [elapsed,setElapsed]=useState(0)
  useEffect(()=>{const began=Date.now();const timer=setInterval(()=>setElapsed(Math.floor((Date.now()-began)/1000)),1000);return()=>clearInterval(timer)},[])
  return <div className="answer-progress" role="status" aria-live="polite"><LoaderCircle className="spin" size={17}/>
    <span>{message||'正在连接问答服务'}</span><small aria-hidden="true">{elapsed} 秒</small></div>
}
