import {useEffect, useState} from 'react'

type Budget={requests:number;cost_charged_to_cap:number;input_tokens_charged_to_cap:number;output_tokens_charged_to_cap:number;unknown_usage_requests:number}
type Pilot={state:string;completed_answers:number;planned_answers:number;completed_graphs:number;planned_graphs:number;caps?:{usd:number};
  successful_answer_records?:number;failed_method_tasks?:number;failed_graphs?:number;
  llm_usage?:Budget;embedding_usage?:Budget;questions:{id:string;question:string;type:string}[];
  summary?:{complete?:boolean;methods?:Record<string,{completed:number;planned:number;answer_em:number|null;answer_f1:number|null;parse_errors:number;execution_failures?:number}>;
    primary?:{completed_pairs:number;planned_pairs:number;mean_em_difference:number|null;cluster_ci95:number[]|null;wins:number;ties:number;losses:number}};
  selected:{id:string;question:string;documents:{id:string;title:string;text:string}[];reference:{answer:string;gold_documents:string[]}}|null;
  results:{method:string;parsed:{answer:string;citations:string[]}|null;raw_answer:string;parse_error:string|null;
    execution_error?:string;
    scores?:{answer_em:number;answer_f1:number}|null;evidence:{selected_paragraphs:string[];graph_present:boolean}}[]}
const names:Record<string,string>={title_bm25:'标题 BM25',bge:'BGE',hyde:'HyDE',lightrag_text:'LightRAG 文本消融',lightrag_full:'LightRAG 图谱与原文',lightrag_provenance:'LightRAG 来源选择改进',full_context_control:'全部上下文对照'}
const states:Record<string,string>={not_prepared:'尚未准备',awaiting_budget:'待预算批准',running:'真实模型执行中',complete:'全部计划任务已记录',stopped_or_pending:'作业已停止或等待恢复'}

export function HotpotModelPilot(){
  const [data,setData]=useState<Pilot>()
  const [error,setError]=useState('')
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/hotpot-model'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('公开模型实验读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics">
    <h2>真实模型：独立问答验证</h2>
    {error&&<p className="quality-error" role="alert">{error}</p>}
    {!data&&!error&&<p role="status">正在读取独立模型作业…</p>}
    {data&&<>
      <p>{states[data.state]||data.state} · 图谱 {data.completed_graphs??0}/{data.planned_graphs??0} · 任务 {data.completed_answers}/{data.planned_answers}</p>
      {(data.failed_method_tasks??0)>0&&<p role="status">成功答案 {data.successful_answer_records} 份，失败方法任务 {data.failed_method_tasks} 项，建图失败 {data.failed_graphs} 题；失败任务保留在计划分母。</p>}
      <p>公开人工标注题，每题独立图谱。采用官方 EM/F1，桥接题和比较题均保留；课程 Gold 另行审核。</p>
      {data.llm_usage&&<p>DeepSeek {data.llm_usage.requests} 次尝试 · 峰价预算占用 US${data.llm_usage.cost_charged_to_cap.toFixed(5)} / {data.caps?.usd.toFixed(2)}
        {' · '}BGE {data.embedding_usage?.requests??0} 次
        {data.llm_usage.unknown_usage_requests>0&&` · ${data.llm_usage.unknown_usage_requests} 次请求按保守预留计入`}</p>}
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新模型实验</button>
      {data.summary?.methods&&<div className="table-scroll"><table><thead><tr><th>方法</th><th>已记录</th><th>EM</th><th>F1</th><th>执行／格式失败</th></tr></thead>
        <tbody>{Object.entries(data.summary.methods).map(([method,row])=><tr key={method}><td>{names[method]||method}</td><td>{row.completed}/{row.planned}</td>
          <td>{row.answer_em==null?'待完成':(100*row.answer_em).toFixed(1)+'%'}</td><td>{row.answer_f1==null?'待完成':(100*row.answer_f1).toFixed(1)+'%'}</td><td>{row.execution_failures??0} / {row.parse_errors}</td></tr>)}</tbody></table></div>}
      {data.state==='running'&&<p>当前为部分结果，完整对比在全部计划完成后判断。</p>}
      {data.summary?.primary&&<p>预设主比较（桥接题，来源选择改进相对图谱与原文）：
        {data.summary.primary.mean_em_difference==null?'待完成':(100*data.summary.primary.mean_em_difference).toFixed(2)+' 个百分点 EM 差值'}
        {data.summary.primary.cluster_ci95&&`；95% 区间 [${data.summary.primary.cluster_ci95.map(value=>(100*value).toFixed(2)).join(', ')}]`}
        {'；'}完成 {data.summary.primary.completed_pairs}/{data.summary.primary.planned_pairs} 对，
        {data.summary.primary.wins} 胜 / {data.summary.primary.ties} 平 / {data.summary.primary.losses} 负。
        {data.summary.complete?' 本次小规模结果仍需结合强基线与独立验证判断。':' 完整任务尚未完成。'}</p>}
      <label>逐题核对 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择问题</option>
        {data.questions.map(q=><option key={q.id} value={q.id}>{q.type} · {q.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary>
        <p>数据发布方参考答案：{data.selected.reference.answer}；支持段落：{data.selected.reference.gold_documents.join('；')}</p>
        {data.results.map(row=><details key={row.method}><summary>{names[row.method]||row.method} · {row.execution_error?'执行失败':row.scores?'EM '+(100*row.scores.answer_em).toFixed(0)+'%':'评分待落盘'}</summary>
          {row.execution_error&&<p className="quality-error" role="alert">图谱抽取未满足完成格式，按本轮规则保留失败，未再次请求生成答案。该任务仍计入计划分母。</p>}
          <p>{row.parsed?.answer??row.raw_answer}</p>{row.parse_error&&<p className="quality-error">{row.parse_error}</p>}
          {row.parsed&&<p>回答引用：{row.parsed.citations.map(source=>{
            const index=/^S\d+$/.test(source)?Number(source.slice(1)):-1
            return source+' · '+(data.selected?.documents[index]?.title??'来源待核对')
          }).join('；')||'无引用'}</p>}
          {!row.execution_error&&<p>原文来源：{row.evidence.selected_paragraphs.join('；')} · {row.evidence.graph_present?'含图谱描述':'原文上下文'}</p>}
        </details>)}
        {data.selected.documents.map((doc,index)=><details key={doc.id}><summary>S{index} · {doc.title}</summary><p>{doc.text}</p></details>)}
      </details>}
    </>}
  </article>
}
