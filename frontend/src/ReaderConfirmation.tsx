import {useEffect, useState} from 'react'

type Score={completed:number;planned:number;answer_em:number|null;answer_f1:number|null;support_f1:number|null;joint_f1:number|null;failures:number}
type Comparison={mean_difference:number|null;cluster_ci95:number[]|null;complete_pairs:number;planned_pairs:number;wins:number;ties:number;losses:number}
type Study={state:string;completed_tasks:number;planned_tasks:number;local_requests:number;dataset:{n?:number;types?:Record<string,number>};
  summary:{complete?:boolean;criterion_met?:boolean;methods?:Record<string,Score>;primary?:Comparison};
  questions:{id:string;question:string;type:string}[];selected:{question:string;reference:{reference_answer:string}}|null;
  results:{method:string;parsed:{answer:string;citations:string[]}|null;answer_f1:number;evidence:{id:string;title:string;text:string}[]}[]}
const names:Record<string,string>={original_reader:'原阅读器 Prompt',instructed_reader:'问题类型与主体约束 Prompt'}
const percent=(value:number|null)=>value==null?'待完成':(100*value).toFixed(2)+'%'

export function ReaderConfirmation(){
  const [data,setData]=useState<Study>()
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/reader-confirmation'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('阅读器确认实验读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics">
    <h2>阅读器改进：单一主比较确认</h2>
    <p>保持模型、检索证据和输出预算相同，只比较两套 Prompt。新题来自公开训练集中的项目独立保留部分，排除此前暴露的来源。</p>
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取阅读器确认实验…</p>}
    {data&&<>
      <p role="status">{data.state==='complete'?'全部确认任务已记录':data.state==='preparing'?'题集准备中':'本地确认实验'} · {data.completed_tasks}/{data.planned_tasks} 项 · 本地推理 {data.local_requests} 次 · 云端调用 0 次</p>
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新阅读器确认</button>
      {data.summary.methods&&<div className="table-scroll"><table><thead><tr><th>方法</th><th>已记录</th><th>答案 EM</th><th>答案 F1</th><th>支持句 F1</th><th>联合 F1</th></tr></thead>
        <tbody>{Object.entries(data.summary.methods).map(([method,row])=><tr key={method}><td>{names[method]||method}</td><td>{row.completed}/{row.planned}</td><td>{percent(row.answer_em)}</td><td>{percent(row.answer_f1)}</td><td>{percent(row.support_f1)}</td><td>{percent(row.joint_f1)}</td></tr>)}</tbody></table></div>}
      {data.summary.primary&&<p>预设全题 F1 差值：{data.summary.primary.mean_difference==null?'待完成':(100*data.summary.primary.mean_difference).toFixed(2)+' 个百分点'}
        {data.summary.primary.cluster_ci95&&`；来源聚类 95% 区间 [${data.summary.primary.cluster_ci95.map(value=>(value*100).toFixed(2)).join(', ')}]`}
        {'；'}{data.summary.primary.wins} 胜 / {data.summary.primary.ties} 平 / {data.summary.primary.losses} 负。
        {data.summary.complete?(data.summary.criterion_met?' 达到预设正向判定条件。':' 未达到预设正向判定条件。'):' 当前为部分结果。'}</p>}
      <p>该结果评价阅读器配置，完整 LightRAG 算法收益及课程迁移另行验证。</p>
      <label>对照原回答与改进回答 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择确认实验问题</option>
        {data.questions.map(question=><option key={question.id} value={question.id}>{question.type} · {question.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary><p>发布方参考答案：{data.selected.reference.reference_answer}</p>
        {data.results.map(row=><details key={row.method}><summary>{names[row.method]} · F1 {percent(row.answer_f1)}</summary><p>{row.parsed?.answer??'执行或解析失败'}</p>
          <p>引用：{row.parsed?.citations.join('；')||'无'}</p>{row.evidence.map(source=><details key={source.id}><summary>{source.id} · {source.title}</summary><p>{source.text}</p></details>)}</details>)}
      </details>}
    </>}
  </article>
}
