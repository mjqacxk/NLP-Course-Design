import {useEffect, useState} from 'react'

type Score={completed:number;planned:number;answer_em:number|null;answer_f1:number|null;support_f1:number|null;joint_f1:number|null;failures:number}
type Study={state:string;runtime_ready:boolean;local_requests:number;model:{repository:string;filename:string};dataset:{cohorts?:Record<string,{questions:number;qa_questions:number;types:Record<string,number>}>};
  course:{total?:number;autonomous_approved?:number;revision_required?:number;dataset_version?:string};
  qa:{complete?:boolean;local_requests?:number;phases?:Record<string,{completed:number;planned:number;methods:Record<string,Score>;primary:{mean_difference:number|null;cluster_ci95:number[]|null}}>};
  questions:{id:string;question:string;phase:string;type:string}[];
  selected?:{question:string;reference_answer?:string;review_status?:string;issues?:string[];judges?:{verdict:string;reason:string}[];
    reference?:{reference_answer:string;gold_documents:string[]};sources?:{physical_page:number;url:string;text:string}[];documents?:{title:string;text:string}[]};
  answers:{method:string;parsed:{answer:string;citations:string[]}|null;execution_error?:string;parse_error?:string;answer_f1:number;support_f1:number;joint_f1:number}[]}
const names:Record<string,string>={title_bm25:'标题 BM25',facet_bridge:'来源连接对照',attribute_evidence:'属性与来源保留',oracle_support:'人工支持句诊断上限'}
const phases:Record<string,string>={validation:'验证集',test:'独立测试子集'}
const percent=(value:number|null)=>value==null?'待运行':(100*value).toFixed(2)+'%'

export function AutonomousStudy(){
  const [data,setData]=useState<Study>()
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/autonomous'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('自主审核记录读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics" id="autonomous-study">
    <h2>自主审核与本地科研实验</h2>
    <p>公开题采用发布方人工答案与支持事实，自动核验完整性和数据隔离。课程题使用本地模型审核，作为自主审核 Silver 数据集记录。</p>
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取自主审核进度…</p>}
    {data&&<>
      <p>本地模型 {data.model?.repository??'待配置'} · {data.runtime_ready?'权重与运行时已校验':'运行时准备中'} · 云端付费调用 0 次 · 本地调用 {data.local_requests??0} 次</p>
      {data.dataset.cohorts&&<p>{Object.entries(data.dataset.cohorts).map(([phase,row])=>`${phase==='validation'?'验证集':'测试集'} ${row.questions} 题，首轮生成子集 ${row.qa_questions} 题`).join('；')}。生成子集按冻结规则抽取，完整题集用于证据检索评测。</p>}
      <p>课程审核 {data.course.total??0}/26 · 自主通过 {data.course.autonomous_approved??0} · 待修订 {data.course.revision_required??0}
        {data.course.dataset_version&&` · 冻结版本 ${data.course.dataset_version.slice(0,12)}`}</p>
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新自主审核与本地实验</button>
      {Object.entries(data.qa.phases??{}).map(([phase,result])=><details key={phase} open={phase==='test'}><summary>{phases[phase]||phase} · 已记录 {result.completed}/{result.planned}</summary>
        <div className="table-scroll"><table><thead><tr><th>方法</th><th>已记录</th><th>答案 EM</th><th>答案 F1</th><th>支持句 F1</th><th>联合 F1</th></tr></thead>
          <tbody>{Object.entries(result.methods).map(([method,row])=><tr key={method}><td>{names[method]||method}</td><td>{row.completed}/{row.planned}</td><td>{percent(row.answer_em)}</td><td>{percent(row.answer_f1)}</td><td>{percent(row.support_f1)}</td><td>{percent(row.joint_f1)}</td></tr>)}</tbody></table></div>
        <p>候选相对来源连接对照：{result.primary.mean_difference==null?'待完成':(100*result.primary.mean_difference).toFixed(2)+' 个百分点答案 F1'}
          {result.primary.cluster_ci95&&`；95% 区间 [${result.primary.cluster_ci95.map(value=>(100*value).toFixed(2)).join(', ')}]`}。
          {data.qa.complete?'全部计划任务已记录。':'当前为部分结果。'}这是证据选择组件实验，完整 LightRAG 及强向量基线另行验证。</p>
      </details>)}
      <label>查看自主审核与逐题证据 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择自主审核记录</option>
        {data.questions.map(question=><option key={question.id} value={question.id}>{question.phase} · {question.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary>
        <p>参考答案：{data.selected.reference?.reference_answer??data.selected.reference_answer}</p>
        {data.selected.review_status&&<p>审核状态：{data.selected.review_status}；{data.selected.issues?.join('；')||'来源检查通过'}</p>}
        {data.selected.judges?.map((judge,index)=><p key={index}>本地核验 {index+1}：{judge.verdict} · {judge.reason}</p>)}
        {data.answers.map(answer=><details key={answer.method}><summary>{names[answer.method]||answer.method} · 答案 F1 {percent(answer.answer_f1)}</summary>
          <p>{answer.parsed?.answer??answer.execution_error??answer.parse_error??'未完成'}</p><p>支持句引用：{answer.parsed?.citations.join('；')||'无'} · 联合 F1 {percent(answer.joint_f1)}</p>
        </details>)}
        {data.selected.documents?.map((doc,index)=><details key={index}><summary>S{index} · {doc.title}</summary><p>{doc.text}</p></details>)}
        {data.selected.sources?.map((source,index)=><details key={index}><summary><a href={source.url} target="_blank" rel="noreferrer">课件 PDF 物理第 {source.physical_page} 页</a></summary><p>{source.text}</p></details>)}
      </details>}
    </>}
  </article>
}
