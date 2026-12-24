import {useEffect, useState} from 'react'
import type {CourseSource} from './SourceViewer'

type Phase={n:number;baseline:number;candidate:number;difference:number;paired_95ci:number[];exact_p:number;gains:number;losses:number}
type Example={id:string;question:string}
type PilotRow={question_id:string;question:string;mode:string;reference:string;baseline_answer:string;calibrated_answer:string;reference_page_hit:boolean;citations:CourseSource[];error?:string}
type State={enabled:boolean;indexed:boolean;models_ready:boolean;pages:number;index_id?:string;reason?:string;examples:Example[];
  adapter_replay?:{gains:number;losses:number;modes:Record<string,{n:number;updated_checker:number}>};
  graph?:{entities:number;relations:number};pilot?:{complete:boolean;completed:number;planned:number;question_count:number;samples:PilotRow[];
    modes:Record<string,{n:number;baseline_correct:number;calibrated_correct:number;reference_page_hit:number}>;refusal?:{n:number;correct:boolean;answer:string}};
  public_research:{state:string;reason?:string;protocol_id?:string;scope?:string;verified_requests?:number;failed_generations?:number;
    phases?:Record<string,{complete:boolean}&Phase>}}
type Result={id:string;question:string;baseline_answer:string;calibrated_answer:string;calculation:string;changed:boolean;cache_hit:boolean;
  calibration:{state:string};citations:CourseSource[];numeric_sources:(CourseSource&{literal:string;canonical_value:string;unit_literal:string})[];elapsed_s:number}
const names:Record<string,string>={confirmation_percent:'独立验证',replication_percent:'独立复验',mixed_regression:'混合回归'}
const stateNames:Record<string,string>={source_bound_unit_aware_difference:'已按原文数值校准',consistent_unit_representation:'计算与单位一致',normalized_original:'保留模型回答',
  course_percentage_point_conversion:'已按原文核对概率与百分点表示',
  insufficient_course_evidence:'证据不足，已拒答',unbound_step:'算式数值未全部找到来源',compound_expression:'多步算式，保留模型回答',ambiguous_units_or_operands:'数值或单位存在歧义'}
const pp=(value:number)=>(value*100).toFixed(2)

export function NumericCourseStudy({onSource}:{onSource:(source:CourseSource)=>void}){
  const [state,setState]=useState<State>()
  const [question,setQuestion]=useState('')
  const [mode,setMode]=useState('mix')
  const [result,setResult]=useState<Result>()
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  async function refresh(){
    try{
      const response=await fetch('/api/course-numeric/status',{cache:'no-store'})
      if(!response.ok)throw new Error('数值研究状态读取失败（HTTP '+response.status+'）')
      const value:State=await response.json();setState(value);setQuestion(current=>current||value.examples?.[0]?.question||'');setError('')
    }catch(cause){setError((cause as Error).message)}
  }
  useEffect(()=>{void refresh()},[])
  async function query(){
    setBusy(true);setError('');setResult(undefined)
    try{
      const response=await fetch('/api/course-numeric/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,mode,calibrate:true})})
      const value=await response.json();if(!response.ok)throw new Error(typeof value.detail==='string'?value.detail:'请求参数无效，请检查问题后重试')
      setResult(value)
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  const research=state?.public_research
  const ready=state?.enabled&&state.indexed&&state.models_ready
  return <article className="panel research-diagnostics numeric-lab" id="numeric-course-study">
    <div className="section-heading"><div><span className="eyebrow">GROUNDED ANSWERS</span><h2>带来源的数值问答</h2></div><button className="text-button" onClick={()=>void refresh()} disabled={busy}>刷新状态</button></div>
    <p className="study-intro">比较课件中的百分比，查看模型算式、校验结果与原始出处。</p>
    {research?.state==='verified'&&<div className="numeric-metrics" aria-label="公开题集组件验证摘要">
      {Object.entries(research.phases||{}).filter(([key])=>key!=='mixed_regression').map(([key,row])=><section key={key}>
        <span>公开题集 · {names[key]}</span><strong>+{pp(row.difference)}<small>个百分点</small></strong><p>{row.baseline} → {row.candidate} / {row.n} 题</p>
      </section>)}
      <section><span>已核验的本地生成</span><strong>{research.verified_requests}<small>条</small></strong><p>原始段落证据 · 阅读与计算组件</p></section>
    </div>}
    <section className="numeric-tryout" aria-label="课程数值问答试点">
      <div className="tryout-heading"><div><h3>用真实课件试一试</h3><p>课程实施 PDF 4 · HMM PDF 4 · Transformer PDF 62</p></div><span className={'availability-tag '+(ready?'is-ready':'')}>{ready?'本地模型就绪':'正在检查服务'}</span></div>
      <form onSubmit={event=>{event.preventDefault();void query()}} className="numeric-query">
        <div className="numeric-query-presets">
          <label>选择示例<select aria-label="数值试点示例" disabled={busy} value={state?.examples?.find(row=>row.question===question)?.id||''} onChange={event=>setQuestion(state?.examples.find(row=>row.id===event.target.value)?.question||'')}><option value="" disabled>选择一个课件问题</option>{state?.examples?.map(row=><option key={row.id} value={row.id}>{({spam_delete:'垃圾邮件：概率与删除阈值',spam_folder:'垃圾邮件：概率与垃圾箱阈值',thresholds:'垃圾邮件：两项阈值',hard_soft:'垃圾邮件：硬/软模型输出',grades:'课程实施：评分占比',bert_pairs:'BERT：真实与假样本占比'} as Record<string,string>)[row.id]||row.question}</option>)}</select></label>
          <label>检索模式<select aria-label="数值试点检索模式" value={mode} disabled={busy} onChange={event=>setMode(event.target.value)}>{['naive','local','global','hybrid','mix'].map(name=><option key={name} value={name}>{name.toUpperCase()}</option>)}</select></label>
        </div>
        <label>你的问题<textarea aria-label="数值试点问题" maxLength={1200} rows={3} value={question} disabled={busy} onChange={event=>setQuestion(event.target.value)} required/></label>
        <div className="numeric-query-actions"><span className="tryout-scope">独立 {state?.pages||3} 页试点 · 图谱问答为 40 页</span><button className="primary" disabled={!ready||busy||!question.trim()}>{busy?'正在检索与核验…':'运行本地数值问答'}</button></div>
      </form>
      {!ready&&state&&<p role="status" className="tryout-notice">{!state.enabled?'请启动本地课程演示配置':state.reason||'本地模型或试点索引尚未就绪，可稍后刷新状态。'}</p>}
      {busy&&<p role="status">正在检索真实课件证据并核对计算依据…</p>}
      {error&&<p role="alert" className="quality-error">{error}</p>}
      {result&&<section className="numeric-answer" aria-label="数值问答结果" aria-live="polite">
        <p className="numeric-answer-status">{stateNames[result.calibration.state]||result.calibration.state}<span>{result.cache_hit?'复用缓存':'本地推理'} · {result.elapsed_s.toFixed(2)} 秒</span></p>
        <div className="numeric-answer-pair"><section><h4>模型原回答</h4><p>{result.baseline_answer}</p></section><section><h4>校验后回答</h4><p>{result.calibrated_answer}</p></section></div>
        <p className="numeric-calculation">计算依据 <code>{result.calculation||'未提供（证据不足）'}</code></p>
        <div className="numeric-answer-sources">{result.citations.map((source,i)=><button className="source-pill" key={i} onClick={()=>onSource(source)}>打开 {source.name} · PDF {source.page_start}</button>)}</div>
        {result.numeric_sources.length>0&&<details className="study-details"><summary>数值与原文位置的对应</summary>{result.numeric_sources.map((source,i)=><p key={i}><code>{source.literal}{source.unit_literal}</code> → {source.canonical_value} <button className="text-button" onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}</button></p>)}</details>}
      </section>}
    </section>
    <details className="study-details"><summary>公开题集 · 独立验证完整数据</summary>
      {research?.state==='verified'?<div className="study-details-body">
        <p>Qwen3-4B Q4_K_M · DROP 原始段落作为证据 · 同一回答的格式归一化基线。评价阅读与计算组件。</p>
        <div className="table-scroll" role="region" aria-label="数值组件独立验证结果" tabIndex={0}><table><thead><tr><th>题集</th><th>题数</th><th>基线正确</th><th>校验后正确</th><th>提升（百分点）</th><th>差值 95% 区间</th><th>配对 p</th></tr></thead><tbody>
          {Object.entries(research.phases||{}).map(([name,row])=><tr key={name}><td>{names[name]||name}</td><td>{row.n}</td><td>{row.baseline}</td><td>{row.candidate}</td><td>+{pp(row.difference)}</td><td>[{row.paired_95ci.map(pp).join(', ')}]</td><td>{row.exact_p.toFixed(4)}</td></tr>)}
        </tbody></table></div>
        <p>共核验 {research.verified_requests} 次本地生成；{research.failed_generations} 次长度失败保留在分母中。更激进的原型在百分比题上正确数更高，当前版本选择更严格的单位与多步检查。小数逗号修复的事后回放单列记录。</p>
        <small>冻结版本 <code>{research.protocol_id}</code> · <a href="/api/course-numeric/report" target="_blank" rel="noreferrer">完整报告与负面结果</a></small>
      </div>:<p role="status">{research?.state==='unverified'?'研究记录校验未通过：'+research.reason:research?.state==='not_prepared'?'尚未准备冻结的数值研究记录':'正在读取数值研究记录…'}</p>}
    </details>
    <details className="study-details"><summary>课程迁移 · 原始结果与修复回放</summary><div className="study-details-body">
      <p>{state?.pages||3} 页真实课件 · {state?.graph?.entities??'—'} 实体 · {state?.graph?.relations??'—'} 关系。问题为自主整理的 Silver 样本，原图已核对。</p>
      {state?.pilot&&<>
        <p>{state.pilot.completed}/{state.pilot.planned} 份回答来自 {state.pilot.question_count} 道题。这是端到端接入检查，规模不足以估计课程场景的稳定提升。</p>
        <div className="table-scroll"><table><thead><tr><th>真实检索模式</th><th>基线正确</th><th>校验后正确</th><th>参考页引用命中</th></tr></thead><tbody>{Object.entries(state.pilot.modes).map(([name,row])=><tr key={name}><td>{name}</td><td>{row.baseline_correct}/{row.n}</td><td>{row.calibrated_correct}/{row.n}</td><td>{row.reference_page_hit}/{row.n}</td></tr>)}</tbody></table></div>
        {state.pilot.refusal&&<p>缺失证据检查（单列）：{state.pilot.refusal.correct?'通过':'未通过'} · {state.pilot.refusal.answer}</p>}
        {state.adapter_replay&&<p>单位适配修复后的事后回放：{Object.entries(state.adapter_replay.modes).map(([name,row])=>`${name} ${row.updated_checker}/${row.n}`).join('；')}，新增修正 {state.adapter_replay.gains} 份回答、退步 {state.adapter_replay.losses} 份，未新增模型调用。上表保留修复前的原始结果；回放用于开发回归，尚需新题独立验证。</p>}
        <details className="study-details"><summary>逐题答案与来源</summary>{state.pilot.samples.map(row=><section key={row.question_id+row.mode} className="numeric-sample"><strong>{row.mode} · {row.question}</strong><p>参考：{row.reference} 个百分点 · 原回答：{row.baseline_answer||row.error} · 校验后：{row.calibrated_answer}</p>{row.citations.map((source,i)=><button className="text-button" key={i} onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}</button>)}</section>)}</details>
      </>}
    </div></details>
  </article>
}
