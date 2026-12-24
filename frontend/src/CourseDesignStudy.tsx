import {useEffect, useState} from 'react'
import type {CourseSource} from './SourceViewer'
import {startVisiblePolling} from './visiblePolling'

type Sample={id:string;question:string;category:string;reference_answer:string;answers:{method:string;answer:string;citations:CourseSource[];error?:string}[]}
type Comparison={completed_tasks:number;planned_tasks:number;answerable_questions:number;refusal_questions:number;complete:boolean;grading_outcomes:number;grading_planned:number;
  methods:Record<string,{outcomes:number;all_reference_pages_hit:number|null;point_coverage:number|null;faithful_answer_fraction:number|null;correct_refusals:number;refusal_outcomes:number;citation_identity_valid:number;mean_latency_s:number|null}>;
  samples:Sample[]}
type QualityMethod={answerable_n:number;refusal_n:number;term_coverage_proxy:number;refusal_cue_n:number}
type State={ready:boolean;pages:number;model:string;comparison:Comparison|null;
  answer_quality?:{v1?:{id:string};v2?:{id:string;summary:Record<string,Record<string,QualityMethod>>};
    ranking?:{id:string;summary:Record<string,{n:number;original_hits:number;reranked_hits:number}>}}}
const methodNames:Record<string,string>={bm25:'词项检索',bge:'向量检索',lightrag:'LightRAG',fusion:'LightRAG + 证据融合'}
const percentage=(value:number|null)=>value==null?'未采集':(value*100).toFixed(1)+'%'

export function CourseDesignStudy({onSource,active=true}:{onSource:(source:CourseSource)=>void;active?:boolean}){
  const [state,setState]=useState<State>()
  const [error,setError]=useState('')
  const [selected,setSelected]=useState('')
  async function refresh(){
    try{
      const response=await fetch('/api/course-demo/status',{cache:'no-store'})
      if(!response.ok)throw new Error('课程演示状态读取失败')
      setState(await response.json());setError('')
    }catch(cause){setError((cause as Error).message)}
  }
  useEffect(()=>{if(active)void refresh()},[active])
  useEffect(()=>{
    if(!active||state?.comparison?.complete)return
    return startVisiblePolling(refresh,30000)
  },[active,state?.comparison?.complete])
  const result=state?.comparison
  const sample=result?.samples.find(row=>row.id===selected)||result?.samples[0]
  return <article className="panel research-diagnostics" id="course-design-study">
    <h2>课程设计演示与小规模优化</h2>
    <p>本页对比固定使用 40 页真实图谱、本地 Qwen3-4B 与 BGE-M3。课程入口另提供 890 页文本问答。</p>
    <p role="status">{state?.ready?'本地问答已就绪':'正在读取本地服务状态'} · 此页为已完成的小规模课程对照</p>
    <button className="text-button" onClick={()=>void refresh()}>刷新课程实验</button>
    {error&&<p role="alert">{error}</p>}
    {state?.answer_quality?.v1&&<details className="answer-quality-study"><summary>最新：回答证据约束与排序诊断</summary>
      <p>逐字摘录候选存在误拒答，未替换默认阅读器；逐条核对功能作为可选试用。原文编号版单独记录，保留所有退步。</p>
      {state.answer_quality.ranking?.summary.validation&&<p>参考页命中：原排序 {state.answer_quality.ranking.summary.validation.original_hits}/{state.answer_quality.ranking.summary.validation.n}，候选排序 {state.answer_quality.ranking.summary.validation.reranked_hits}/{state.answer_quality.ranking.summary.validation.n}；原排序继续使用。</p>}
      {state.answer_quality.v2?.summary.fresh_chapter_check&&<p>新章节功能复查已记录：{state.answer_quality.v2.summary.fresh_chapter_check.checked.answerable_n} 道可回答题、{state.answer_quality.v2.summary.fresh_chapter_check.checked.refusal_n} 道拒答题。题集为自主 Silver，仅用于工程复查。</p>}
      <p>当前自动评审出现将原文明确结论误判为无依据的情况，尚不能作为可靠的忠实度裁判。</p>
    </details>}
    <p>对比词项检索、向量检索、LightRAG 和证据融合，统一模型、原文范围、阅读提示与上下文预算。参考答案沿用 10 道自主审核 Silver 题，属于已知开发样本。</p>
    <p>{result?`${result.completed_tasks}/${result.planned_tasks} 份结果已记录，${result.grading_outcomes}/${result.grading_planned} 项核验已完成。可答 ${result.answerable_questions} 题，拒答 ${result.refusal_questions} 题单列。`:'正在读取历史对照记录。'}</p>
    {result&&<>
      <div className="table-scroll" role="region" aria-label="课程实验比较表，可横向滚动" tabIndex={0}><table><thead><tr><th>方法</th><th>完整参考页命中</th><th>必要得分点覆盖</th><th>模型判定忠实度</th><th>拒答（单列）</th><th>平均响应</th></tr></thead><tbody>
        {Object.entries(result.methods).map(([method,value])=><tr key={method}><td>{methodNames[method]}</td><td>{percentage(value.all_reference_pages_hit)}</td><td>{percentage(value.point_coverage)}</td><td>{percentage(value.faithful_answer_fraction)}</td><td>{value.correct_refusals}/{value.refusal_outcomes}</td><td>{value.mean_latency_s==null?'未记录':value.mean_latency_s.toFixed(2)+' 秒'}</td></tr>)}
      </tbody></table></div>
      <p>表中忠实度为同一 Qwen 模型的历史自动评分，得分点取两种提示的交集；模型评审仍需校准。展开逐题结果可用 PDF 原页检查引用。</p>
      {sample&&<details><summary>逐题查看答案与来源</summary>
        <select aria-label="课程对比问题" value={sample.id} onChange={event=>setSelected(event.target.value)}>{result.samples.map(row=><option key={row.id} value={row.id}>{row.question}</option>)}</select>
        <p><strong>{sample.question}</strong></p><p>历史 Silver 参考 · {sample.reference_answer}</p>
        <div className="research-columns">{sample.answers.map(answer=><section className="panel" key={answer.method}><h3>{methodNames[answer.method]}</h3><p style={{whiteSpace:'pre-wrap'}}>{(answer.answer||answer.error||'无归档答案').replace(/\[SOURCE\s+document=[^\s\]]+\s+pages=(\d+)-(\d+)[^\]]*\]/g,(_marker,start)=>`（PDF 第 ${start} 页）`)}</p>{answer.citations.map((source,index)=><button className="text-button" key={index} onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}</button>)}</section>)}</div>
      </details>}
    </>}
  </article>
}
