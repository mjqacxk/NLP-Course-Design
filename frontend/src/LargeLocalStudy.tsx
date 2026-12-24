import {useEffect, useState} from 'react'

type Score={completed:number;planned:number;answer_em:number|null;answer_f1:number|null;support_f1:number|null;joint_f1:number|null;joint_source_hit:number|null;failures:number}
type Comparison={mean_difference:number|null;cluster_ci97_5:number[]|null;complete_pairs:number;planned_pairs:number;wins:number;ties:number;losses:number}
type Cohort={questions:number;completed_tasks:number;planned_tasks:number;complete:boolean;methods:Record<string,Score>;
  reader_comparison:Comparison;algorithm_comparison:Comparison|null;reader_criterion_met:boolean;algorithm_criterion_met:boolean}
type Study={state:string;dataset:{n?:number;types?:Record<string,number>;secondary_questions?:number};summary:{cohorts?:Record<string,Cohort>};
  simple_control:Comparison|null;formatting:Record<string,Record<string,{n:number;valid_format_and_citation_identity:number}>>;
  course_check:{complete?:boolean;completed_tasks?:number;valid_format_and_citation_identity?:number;all_pages_supplied_questions?:number;questions?:number};
  progress:Record<string,number>;local_requests:number;diagnostics:{complete?:boolean;conditions?:Record<string,{n:number;expected_response_matches:number}>};
  questions:{id:string;question:string;type:string}[];selected:{question:string;reference:{reference_answer:string;gold_documents:string[]}}|null;
  results:{cohort:string;method:string;model:string;parsed:{answer:string;citations:string[]}|null;answer_f1:number;support_f1:number;
    packing:{trace:{identity_resolution?:{alias:string;candidate_ids:string[];chosen_id:string;ambiguous:boolean}[]}};
    evidence:{id:string;title:string;text:string}[]}[]}
const names:Record<string,string>={original_reader:'原阅读器',strong_reader:'已确认强阅读器',exact_priority:'直接标题优先修复',contextual_pairs:'上下文消歧与证据配对'}
const percent=(value:number|null)=>value==null?'待完成':(100*value).toFixed(2)+'%'
function Difference({row,label,complete}:{row:Comparison;label:string;complete:boolean}){
  return <p>{label}：{row.mean_difference==null?'待完成':(100*row.mean_difference).toFixed(2)+' 个百分点 F1'}
    {row.cluster_ci97_5&&`；97.5% 区间 [${row.cluster_ci97_5.map(value=>(100*value).toFixed(2)).join(', ')}]`}
    {'；'}{row.wins} 胜 / {row.ties} 平 / {row.losses} 负，{row.complete_pairs}/{row.planned_pairs} 对。{complete?'完整结果。':'当前为部分结果，未作最终判断。'}</p>
}

export function LargeLocalStudy(){
  const [data,setData]=useState<Study>()
  const [id,setId]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function refresh(selected=''){
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/large-local'+(selected?'?question_id='+encodeURIComponent(selected):''),{cache:'no-store'})
      if(!response.ok)throw new Error('大样本实验读取失败（HTTP '+response.status+'）')
      setData(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void refresh()},[])
  return <article className="panel research-diagnostics" id="large-local-study">
    <h2>大样本复核：阅读器与实体证据选择</h2>
    <p>模型、方法与抽样规则在新数据访问前冻结。两项主比较使用来源聚类 97.5% 区间控制多重比较；第二模型与合成诊断单独展示。</p>
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取大样本本地实验…</p>}
    {data&&<>
      <p role="status">{data.state==='complete'?'全部阶段已记录':data.state==='preparing'?'新题准备中':'本地作业执行或等待恢复'} · 冻结题数 {data.dataset.n??0} · 主实验 {data.progress.primary??0}/{(data.dataset.n??0)*4} 项 · 本地请求 {data.local_requests} 次 · 云端 0 次</p>
      <button className="text-button" disabled={busy} onClick={()=>void refresh(id)}>刷新大样本实验</button>
      {Object.entries(data.summary.cohorts??{}).map(([cohort,row])=><details key={cohort} open={cohort==='primary'}><summary>{cohort==='primary'?'Qwen3 主实验':'Qwen2.5 第二模型稳健性'} · {row.completed_tasks}/{row.planned_tasks}</summary>
        <div className="table-scroll"><table><thead><tr><th>方法</th><th>答案 EM</th><th>答案 F1</th><th>支持句 F1</th><th>联合 F1</th><th>双来源命中</th><th>失败</th></tr></thead>
          <tbody>{Object.entries(row.methods).map(([method,score])=><tr key={method}><td>{names[method]}</td><td>{percent(score.answer_em)}</td><td>{percent(score.answer_f1)}</td><td>{percent(score.support_f1)}</td><td>{percent(score.joint_f1)}</td><td>{percent(score.joint_source_hit)}</td><td>{score.failures}</td></tr>)}</tbody></table></div>
        <Difference row={row.reader_comparison} label="强阅读器相对原阅读器" complete={row.complete}/>
        {row.algorithm_comparison&&<Difference row={row.algorithm_comparison} label="候选证据选择相对强阅读器对照" complete={row.complete}/>}
        {row.complete&&cohort==='primary'&&<p>阅读器预设条件：{row.reader_criterion_met?'达到':'未达到'}。{row.algorithm_comparison&&`算法候选预设条件：${row.algorithm_criterion_met?'达到':'未达到'}。`}</p>}
        {cohort==='secondary'&&<p>第二模型使用主实验中预先固定的 80 题，不额外增加独立题数。格式及引用编号通过：{Object.entries(data.formatting?.secondary??{}).map(([method,value])=>`${names[method]} ${value.valid_format_and_citation_identity}/${value.n}`).join('；')||'待统计'}。失败按原规则计零，整体差值不能直接解释为语义能力收益。</p>}
      </details>)}
      {data.simple_control&&<details open><summary>简单修复控制（次要分析）</summary><Difference row={data.simple_control} label="上下文候选相对直接标题优先" complete={data.simple_control.complete_pairs===data.simple_control.planned_pairs}/><p>相对旧选择器的收益，不等同于超过简单修复。区间跨零时，复杂策略的额外收益尚未确认。</p></details>}
      {data.diagnostics.conditions&&<details><summary>输入依赖诊断（单独分母）</summary>{Object.entries(data.diagnostics.conditions).map(([condition,row])=><p key={condition}>{condition==='empty_evidence'?'空证据拒答':'合成日期替换'}：预期响应匹配 {row.expected_response_matches}/{row.n}。这些探针不计入普通题准确率。</p>)}</details>}
      {data.course_check?.complete&&<p>中文课程 Silver 功能检查：格式与引用编号通过 {data.course_check.valid_format_and_citation_identity}/{data.course_check.completed_tasks} 项；全部参考页进入证据预算 {data.course_check.all_pages_supplied_questions}/{data.course_check.questions} 题。此项不计算人工语义准确率。</p>}
      <label>核对实体候选与证据 <select value={id} disabled={busy} onChange={event=>{setId(event.target.value);void refresh(event.target.value)}}><option value="">选择大样本问题</option>
        {data.questions.map(question=><option key={question.id} value={question.id}>{question.type} · {question.question}</option>)}</select></label>
      {data.selected&&<details open><summary>{data.selected.question}</summary><p>发布方参考答案：{data.selected.reference.reference_answer}；支持来源：{data.selected.reference.gold_documents.join('；')}</p>
        {data.results.map(row=><details key={row.cohort+row.method}><summary>{row.model} · {names[row.method]} · F1 {percent(row.answer_f1)}</summary><p>{row.parsed?.answer??'执行或解析失败'}</p><p>引用：{row.parsed?.citations.join('；')||'无'}</p>
          {row.packing.trace.identity_resolution?.map((item,index)=><p key={index}>查询实体 {item.alias} → {item.chosen_id}；候选 {item.candidate_ids.join('、')}{item.ambiguous?'（存在歧义）':''}</p>)}
          {row.evidence.map(source=><details key={source.id}><summary>{source.id} · {source.title}</summary><p>{source.text}</p></details>)}</details>)}
      </details>}
      <p>当前为公开候选段落中的组件实验，标题连接不等于官方 LightRAG 知识图谱；完整课程与共享知识库实验另行记录。</p>
    </>}
  </article>
}
