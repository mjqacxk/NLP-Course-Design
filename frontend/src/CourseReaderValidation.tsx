import {lazy, Suspense, useEffect, useState} from 'react'
import {ArrowUpRight, RefreshCw} from 'lucide-react'
import type {CourseSource} from './SourceViewer'
import {VersionBadge} from './ui'

const Markdown = lazy(()=>import('./MarkdownContent'))
type Answer = {answer:string;citations:CourseSource[];error?:string;timings?:{total_s?:number};grounding?:{comparison_subjects?:string[]}}
type Review = {id:string;verdict:string;reason:string;baseline_verdict?:string;baseline_reason?:string}
type Study = {state:string;questions?:number;completed?:number;errors?:number;implementation_id?:string;model?:string;
  verified?:boolean;totals?:Record<string,number>;baseline_totals?:Record<string,number>;semantic_review?:{summary:string;cases?:Review[]}}
type Case = {id:string;question:string;kind:string;candidate:Answer;baseline?:Answer;metrics:{refusal:boolean;source_identity_valid:boolean;spans_valid:boolean}}
type State = {studies:{development:Study;extension:Study};
  production?:{policy:string;implementation_id:string};
  selected?:{cases:{id:string;question:string;kind:string}[];case:Case|null}|null;
  graph_retrieval?:{questions:number;results:{text:{all_reference_pages_hit:number};text_plus_lexical:{all_reference_pages_hit:number};text_plus_graph:{all_reference_pages_hit:number}}}|null}

export function CourseReaderValidation({onSource}:{onSource:(source:CourseSource)=>void}) {
  const [cohort,setCohort]=useState('development')
  const [question,setQuestion]=useState('')
  const [reload,setReload]=useState(0)
  const [data,setData]=useState<State>()
  const [error,setError]=useState('')
  useEffect(()=>{
    const controller=new AbortController()
    setError('')
    const params=new URLSearchParams({cohort})
    if(question)params.set('question',question)
    fetch('/api/research/course-reader?'+params,{signal:controller.signal,cache:'no-store'})
      .then(async response=>{const result=await response.json();if(!response.ok)throw new Error(result.detail||'无法读取问答验证');return result as State})
      .then(result=>{if(!controller.signal.aborted)setData(result)})
      .catch(cause=>{if(!controller.signal.aborted)setError((cause as Error).message)})
    return()=>controller.abort()
  },[cohort,question,reload])
  const study=data?.studies[cohort as 'development'|'extension']
  const selected=data?.selected?.case
  const review=study?.semantic_review?.cases?.find(item=>item.id===selected?.id)
  const graph=data?.graph_retrieval
  return <div>
    <section className="panel">
      <div className="section-heading"><h2>课程问答改进</h2><button className="text-button" onClick={()=>setReload(value=>value+1)}><RefreshCw size={14}/>刷新记录</button></div>
      <p>段落引用定位到课件原文片段，比较题分别检索两个对象。开发对照与扩展回归均使用已有课程资料。</p>
      <nav className="study-tabs" aria-label="问答验证题集">{[['development','24 题开发对照'],['extension','60 题扩展回归']].map(([key,label])=>
        <button key={key} aria-pressed={cohort===key} onClick={()=>{setCohort(key);setQuestion('');setData(undefined)}}>{label}</button>)}</nav>
      {error&&<p role="alert" className="quality-error">{error}</p>}
      {!data&&!error&&<p role="status">正在读取冻结实验记录…</p>}
      {study&&<><p role="status">完成 {study.completed??0}/{study.questions??(cohort==='development'?24:60)} 项 · {study.verified?'结果指纹已核对':study.state==='unavailable'?'尚无执行记录':'正在运行'}</p>
        {study.model&&<p>生成模型 {study.model}</p>}
        {study.implementation_id&&<VersionBadge value={study.implementation_id} label="问答实现"/>}
        {study.implementation_id&&data?.production&&<p>{study.implementation_id===data.production.implementation_id?'本轮验证与当前运行的问答实现一致。':'本轮记录采用历史实现，当前服务已更新。'}</p>}
        <div className="quality-metrics">
          <div><span>引用身份通过</span><strong>{study.totals?.source_identity_valid??0}</strong></div>
          <div><span>引用片段定位通过</span><strong>{study.totals?.spans_valid??0}</strong></div>
          <div><span>全部参考页引用</span><strong>{cohort==='extension'?(study.totals?.reference_pages_all_cited??0):'—'}</strong></div>
          <div><span>运行失败</span><strong>{study.errors??0}</strong></div>
        </div>
        {study.baseline_totals&&<p>同题功能规则通过 {study.baseline_totals.proxy_pass}/{study.completed} → {study.totals?.proxy_pass}/{study.completed}。规则检查题集要求的关键词、拒答和引用，内容判断见逐题复查。</p>}
        <p>定位检查核对出处与字符范围。参考页指标采用题集标注页，允许存在其他有效来源。扩展题复用历史 Silver 题集，含 15 道单问、15 道比较、20 道明确双问和 10 道缺页题。</p>
        {study.semantic_review&&<p>{study.semantic_review.summary}</p>}
      </>}
    </section>
    {data?.selected?.cases.length? <section className="panel">
      <label>逐题查看<select aria-label="选择问答对照案例" value={question||data.selected.cases[0].id} onChange={event=>setQuestion(event.target.value)}>
        {data.selected.cases.map(row=><option key={row.id} value={row.id}>{row.question}</option>)}
      </select></label>
      {selected&&<><h3>{selected.question}</h3><div className="research-columns">
        {([['原策略',selected.baseline,review?.baseline_verdict,review?.baseline_reason],['本轮实验策略',selected.candidate,review?.verdict,review?.reason]] as const).filter(([,value])=>value).map(([label,value,verdict,reason])=>
          <article key={label}><h3>{label}</h3>{verdict&&<p><strong>{verdict}</strong> · {reason}</p>}{value?.error?<p role="alert">{value.error}</p>:<>
            <Suspense fallback={<p>{value?.answer}</p>}><div className="markdown"><Markdown text={value?.answer||''} sources={value?.citations} onSource={onSource}/></div></Suspense>
            <details><summary>引用片段</summary>{value?.citations.map((source,index)=><p key={source.citation_id||index}>
              <button className="text-button" onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}<ArrowUpRight size={13}/></button>
              <span style={{display:'block',whiteSpace:'pre-wrap'}}>{source.excerpt||source.text.slice(0,280)}</span>
            </p>)}</details>
          </>}</article>)}
      </div></>}
    </section>:null}
    {graph&&<section className="panel"><h2>全课图谱检索试验</h2><p>{graph.questions} 道已暴露的跨讲题，统一 8 页和 2800 token 上限，检查参考页是否齐全。</p>
      <div className="quality-table-wrap"><table><thead><tr><th>检索方式</th><th>全部参考页进入上下文</th></tr></thead><tbody>
        <tr><td>文本检索</td><td>{graph.results.text.all_reference_pages_hit}/{graph.questions}</td></tr>
        <tr><td>文本加词项检索</td><td>{graph.results.text_plus_lexical.all_reference_pages_hit}/{graph.questions}</td></tr>
        <tr><td>文本加图谱关系</td><td>{graph.results.text_plus_graph.all_reference_pages_hit}/{graph.questions}</td></tr>
      </tbody></table></div><p>当前试验未显示图谱补充带来额外参考页收益。默认问答继续采用文本检索，图谱提供关系浏览与原文追溯。</p>
    </section>}
  </div>
}
