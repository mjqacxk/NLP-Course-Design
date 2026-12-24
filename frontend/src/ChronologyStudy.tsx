import {useEffect, useState} from 'react'

type Score={completed:number;planned:number;answer_f1:number|null;support_f1:number|null;joint_f1:number|null;deterministic_applications:number}
type Comparison={planned_pairs:number;complete_pairs:number;mean_difference:number|null;cluster_ci95:number[]|null;wins:number;ties:number;losses:number}
type Operand={subject:string;source_id:string;quote:string;value:number[];span:number[]}
type Result={method:string;parsed:{answer:string;citations:string[]}|null;answer_f1:number;answer_origin:string;evidence:{id:string;text:string;title:string}[];
  comparison?:{applied:boolean;reason?:string;proof?:{attribute:string;operation:string;operands:Operand[]}}}
type Study={state:string;completed_tasks:number;planned_tasks:number;local_requests:number;dataset:{n?:number;types?:Record<string,number>};
  summary:{complete?:boolean;methods?:Record<string,Score>;primary?:Comparison;comparisons?:({candidate:string;comparator:string;subset:string}&Comparison)[]};
  questions:{id:string;question:string;type:string}[];selected:{question:string;reference:{reference_answer:string;gold_documents:string[]}}|null;results:Result[]}
const names:Record<string,string>={original_reader:'原 Prompt',instructed_reader:'明确比较 Prompt',untyped_dates:'无类型日期消融',grounded_dates:'原文日期约束比较'}
const percent=(value:number|null)=>value==null?'待完成':(100*value).toFixed(2)+'%'

export function ChronologyStudy(){
  const [data,setData]=useState<Study>()
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/chronology'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('证据比较实验读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics">
    <h2>独立验证：原文日期约束比较</h2>
    <p>仅在问题类型明确、两方原文日期可追溯且精度足够时执行比较。证据不足时保留本地模型答案，确定性比较新增模型调用 0 次。</p>
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取独立证据比较实验…</p>}
    {data&&<>
      <p role="status">{data.state==='complete'?'全部计划任务已记录':data.state==='preparing'?'题集准备中':'真实本地实验'} · {data.completed_tasks}/{data.planned_tasks} 项 · 本地推理 {data.local_requests} 次 · 云端调用 0 次</p>
      {data.dataset.types&&<p>新题集：{data.dataset.types.comparison??0} 道比较题、{data.dataset.types.bridge??0} 道桥接负对照。方法和抽样规则在读取新题前冻结。</p>}
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新证据比较实验</button>
      {data.summary.methods&&<div className="table-scroll"><table><thead><tr><th>方法（全题）</th><th>已记录</th><th>答案 F1</th><th>支持句 F1</th><th>联合 F1</th><th>确定性比较</th></tr></thead>
        <tbody>{Object.entries(data.summary.methods).map(([method,row])=><tr key={method}><td>{names[method]||method}</td><td>{row.completed}/{row.planned}</td>
          <td>{percent(row.answer_f1)}</td><td>{percent(row.support_f1)}</td><td>{percent(row.joint_f1)}</td><td>{row.deterministic_applications}</td></tr>)}</tbody></table></div>}
      {data.summary.primary&&<p>预设主比较（比较题，相对明确比较 Prompt）：{data.summary.primary.mean_difference==null?'待完成':(100*data.summary.primary.mean_difference).toFixed(2)+' 个百分点答案 F1'}
        {data.summary.primary.cluster_ci95&&`；95% 区间 [${data.summary.primary.cluster_ci95.map(value=>(value*100).toFixed(2)).join(', ')}]`}
        {'；'}{data.summary.primary.wins} 胜 / {data.summary.primary.ties} 平 / {data.summary.primary.losses} 负。
        {data.summary.complete?'这是日期比较组件的结果，完整 LightRAG 收益另行验证。':'当前为部分结果。'}</p>}
      <label>核对日期与原文 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择证据比较问题</option>
        {data.questions.map(question=><option key={question.id} value={question.id}>{question.type} · {question.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary><p>发布方参考答案：{data.selected.reference.reference_answer}</p>
        {data.results.map(row=><details key={row.method}><summary>{names[row.method]||row.method} · F1 {percent(row.answer_f1)} · {row.comparison?.applied?'确定性原文比较':'本地模型回答'}</summary>
          <p>{row.parsed?.answer??'执行或解析失败'}</p><p>引用：{row.parsed?.citations.join('；')||'无'}</p>
          {row.comparison?.proof&&<><p>属性 {row.comparison.proof.attribute} · 操作 {row.comparison.proof.operation}</p>
            {row.comparison.proof.operands.map(operand=><blockquote key={operand.source_id}><p>{operand.subject}：{operand.quote} → [{operand.value.join(', ')}]</p>
              <p>{operand.source_id} · {row.evidence.find(source=>source.id===operand.source_id)?.text}</p></blockquote>)}</>}
          {row.comparison&&!row.comparison.applied&&<p>保留模型答案：{row.comparison.reason}</p>}
        </details>)}
      </details>}
    </>}
  </article>
}
