import {useEffect, useState} from 'react'

type Source = {document_id:string; page_start:number; page_end:number; name:string; title:string; text:string; url:string}
type Result = {question_id:string; method:string; answer:{answer:string;citations:Source[]};
  source_audit:{valid_source_identity:boolean;cited_sources:Source[]};
  citation_audit:{format_and_identity_valid:boolean};metrics:{draft_page_hit:number;draft_page_coverage:number}}
type Pilot = {id?:string;state:string;completed_answers:number;planned_answers:number;human_gold?:boolean;
  questions:{id:string;question:string;category:string}[];results:Result[];
  llm_usage?:{requests:number;input_tokens_charged_to_cap:number;output_tokens_charged_to_cap:number;cost_charged_to_cap:number;unknown_usage_requests:number};
  embedding_usage?:{requests:number};caps?:{usd:number};
  summary?:{methods?:Record<string,{completed:number;draft_page_hit_rate:number|null;draft_page_mean_coverage:number|null}>}}
const methodNames:Record<string,string> = {bm25:'BM25',bge:'BGE 纯文本',hyde:'HyDE',hyde_anchor:'查询锚定 HyDE',hyde_hypothesis_only:'纯假设消融',lightrag:'LightRAG hybrid'}
const states:Record<string,string> = {not_prepared:'尚未准备',awaiting_budget:'待预算批准',ready:'已批准，待执行',running:'真实运行中',complete:'已完成',needs_reconciliation:'需核对中断结果'}

export function LivePilot({onSource}:{onSource:(source:Source)=>void}) {
  const [pilot,setPilot]=useState<Pilot>()
  const [question,setQuestion]=useState('')
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  async function load(id='') {
    setBusy(true); setError('')
    try {
      const response=await fetch('/api/research/live-pilot'+(id?'?question_id='+encodeURIComponent(id):''),{cache:'no-store'})
      if(!response.ok)throw new Error('真实试点记录读取失败（HTTP '+response.status+'）')
      setPilot(await response.json())
    } catch(cause){setError((cause as Error).message)} finally{setBusy(false)}
  }
  useEffect(()=>{void load()},[])
  if(!pilot&&!error)return <article className="panel"><p role="status">正在读取真实模型试点…</p></article>
  return <article className="panel research-diagnostics">
    <h2>真实模型开发试点</h2>
    {error&&<p className="quality-error" role="alert">{error}</p>}
    {pilot&&<>
      <p>{states[pilot.state]||pilot.state} · 已保存 {pilot.completed_answers} / {pilot.planned_answers} 份答案</p>
      <p>封存的 40 页 · 开发题诊断。人工 Gold、正式答案准确率和独立验证结果另行记录。</p>
      {pilot.llm_usage&&<p>DeepSeek {pilot.llm_usage.requests} 次尝试 · 预算占用 US${pilot.llm_usage.cost_charged_to_cap.toFixed(6)} / {pilot.caps?.usd.toFixed(2)}
        {' · '}BGE {pilot.embedding_usage?.requests??0} 次
        {pilot.llm_usage.unknown_usage_requests>0&&` · ${pilot.llm_usage.unknown_usage_requests} 次用量待核对，按预留占预算`}</p>}
      <button className="text-button" disabled={busy} onClick={()=>void load(question)}>刷新试点进度</button>
      {pilot.state!=='running'&&pilot.summary?.methods&&<div className="table-scroll"><table><thead><tr><th>方法</th><th>已完成</th><th>草稿来源页命中</th><th>来源页覆盖</th></tr></thead>
        <tbody>{Object.entries(pilot.summary.methods).map(([method,row])=><tr key={method}><td>{methodNames[method]||method}</td><td>{row.completed}</td>
          <td>{row.draft_page_hit_rate==null?'待完成':(100*row.draft_page_hit_rate).toFixed(1)+'%'}</td>
          <td>{row.draft_page_mean_coverage==null?'待完成':(100*row.draft_page_mean_coverage).toFixed(1)+'%'}</td></tr>)}</tbody></table></div>}
      <label>逐题比较已保存答案 <select value={question} disabled={busy} onChange={event=>{setQuestion(event.target.value);void load(event.target.value)}}>
        <option value="">选择题目</option>{pilot.questions.map(q=><option key={q.id} value={q.id}>{q.id} · {q.question}</option>)}</select></label>
      {pilot.results.map(row=><details key={row.method}><summary>{methodNames[row.method]||row.method} · 来源标识{row.source_audit.valid_source_identity?'有效':'待检查'}</summary>
        <p style={{whiteSpace:'pre-wrap'}}>{row.answer.answer}</p>
        <p>引用标识检查只确认来源身份，答案是否受到原文支持仍需审核。</p>
        <ul>{row.source_audit.cited_sources.map((source,index)=><li key={source.document_id+'-'+source.page_start+'-'+index}>
          <button className="text-button" onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}{source.page_end!==source.page_start?'–'+source.page_end:''}</button>
        </li>)}</ul>
      </details>)}
    </>}
  </article>
}
