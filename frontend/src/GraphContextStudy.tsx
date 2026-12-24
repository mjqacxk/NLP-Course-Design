import {useEffect, useState} from 'react'

type Score={completed:number;planned:number;answer_em:number|null;answer_f1:number|null;execution_failures:number;parse_errors:number}
type Source={id:string;title:string;text:string}
type GraphRow={kind:string;name:string|null;from:string|null;to:string|null;description:string;sources:string[]}
type Result={question_id:string;method:string;parsed:{answer:string;citations:string[]}|null;execution_error?:string;parse_error?:string}
type Study={state:string;completed_tasks:number;planned_tasks:number;caps:{usd:number};
  llm_usage:{requests:number;cost_charged_to_cap:number;unknown_usage_requests:number};
  summary?:{complete:boolean;methods?:Record<string,Score>;primary?:{complete_pairs:number;planned_pairs:number;mean_difference:number|null;cluster_ci95:number[]|null}};
  packing?:{original_graphs_with_no_relations:number;original_records:unknown[]};
  questions:{id:string;question:string;type:string}[];selected:{question:string;documents:Source[];reference:{answer:string;gold_documents:string[]}}|null;
  results:Result[];contexts:{method:string;evidence:{entities:number;relationships:number;graph_tokens:number;selected_paragraphs:string[]};graph:GraphRow[]}[]}
const names:Record<string,string>={relation_first:'关系优先',balanced:'关系与实体配额',query_relations:'按问题排序关系',lightrag_full:'原图谱与原文',bge:'BGE',hyde:'HyDE'}
const states:Record<string,string>={not_prepared:'尚未准备',awaiting_budget:'待预算批准',running:'真实模型执行中',complete:'全部开发任务已记录',stopped_or_pending:'已停止或等待恢复'}
const percent=(value:number|null)=>value==null?'待完成':(value*100).toFixed(2)+'%'

export function GraphContextStudy(){
  const [data,setData]=useState<Study>()
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/graph-context'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('图谱上下文实验读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics">
    <h2>图谱上下文：关系描述消融</h2>
    <p>开发诊断 · 复用上一轮问题和封存图谱。固定原文、Prompt 和 Token 上限，检验关系描述的顺序与配额。</p>
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取图谱上下文实验…</p>}
    {data&&<>
      <p role="status">{states[data.state]||data.state} · 已记录 {data.completed_tasks}/{data.planned_tasks} 项</p>
      {data.packing?.original_records&&<p>原上下文 {data.packing.original_graphs_with_no_relations}/{data.packing.original_records.length} 题没有装入关系描述。三种消融均保留原来的原文片段；原建图失败仍计入结果。</p>}
      {data.llm_usage&&<p>本轮 DeepSeek {data.llm_usage.requests} 次尝试 · 峰价预算占用 US${data.llm_usage.cost_charged_to_cap.toFixed(5)} / {data.caps.usd.toFixed(2)} · 新增 Embedding 0 次
        {data.llm_usage.unknown_usage_requests>0&&` · ${data.llm_usage.unknown_usage_requests} 次未知响应保留预算`}</p>}
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新上下文实验</button>
      {data.summary?.methods&&<div className="table-scroll"><table><thead><tr><th>方法</th><th>已记录</th><th>EM</th><th>F1</th><th>执行／格式失败</th></tr></thead>
        <tbody>{Object.entries(data.summary.methods).map(([method,row])=><tr key={method}><td>{names[method]||method}</td><td>{row.completed}/{row.planned}</td>
          <td>{percent(row.answer_em)}</td><td>{percent(row.answer_f1)}</td><td>{row.execution_failures} / {row.parse_errors}</td></tr>)}</tbody></table></div>}
      {data.summary?.primary&&<p>预设主比较：按问题排序关系相对原图谱与原文，F1 差值 {data.summary.primary.mean_difference==null?'待完成':(100*data.summary.primary.mean_difference).toFixed(2)+' 个百分点'}
        {data.summary.primary.cluster_ci95&&`；95% 区间 [${data.summary.primary.cluster_ci95.map(value=>(value*100).toFixed(2)).join(', ')}]`}
        {'；'}完成 {data.summary.primary.complete_pairs}/{data.summary.primary.planned_pairs} 对。{data.summary.complete?'这是已暴露题集上的开发结果，后续独立测试决定是否成立。':'当前为部分结果。'}</p>}
      <label>核对关系与答案 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择消融问题</option>
        {data.questions.map(question=><option key={question.id} value={question.id}>{question.type} · {question.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary>
        <p>发布方参考答案：{data.selected.reference.answer}；支持段落：{data.selected.reference.gold_documents.join('；')}</p>
        {data.results.map(row=><details key={row.method}><summary>{names[row.method]||row.method} · {row.execution_error?'执行失败':'已保存答案'}</summary>
          {row.execution_error?<p role="alert" className="quality-error">{row.execution_error}</p>:<p>{row.parsed?.answer||'格式解析失败'}</p>}
          {row.parse_error&&<p role="alert" className="quality-error">{row.parse_error}</p>}
          {row.parsed&&<p>引用：{row.parsed.citations.map(sid=>sid+' · '+(data.selected?.documents[Number(sid.slice(1))]?.title??'待核对')).join('；')||'无引用'}</p>}
        </details>)}
        {data.contexts.map(context=><details key={context.method}><summary>{names[context.method]} · {context.evidence.entities} 个实体 / {context.evidence.relationships} 条关系 · {context.evidence.graph_tokens} Token</summary>
          <p>原文片段：{context.evidence.selected_paragraphs.join('；')}</p>
          {context.graph.map((row,index)=><p key={index}><strong>{row.kind==='relationships'?`${row.from} → ${row.to}`:row.name}</strong>：{row.description} <small>来源 {row.sources.join('、')}</small></p>)}
        </details>)}
        {data.selected.documents.map((source,index)=><details key={source.id}><summary>S{index} · {source.title}</summary><p>{source.text}</p></details>)}
      </details>}
    </>}
  </article>
}
