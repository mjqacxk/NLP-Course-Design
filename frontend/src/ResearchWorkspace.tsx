import {lazy, useEffect, useState} from 'react'
import {ArrowUpRight, BookOpen, Check, FlaskConical, Network, Search} from 'lucide-react'
import {EmptyState, MetricCard, PageHeader, StatusBadge, VersionBadge} from './ui'
import {contentTypes, evidenceTypes} from './ResearchLabels'
import {ServiceReadiness, type ModelState} from './RetrievalControls'
import {NumericCourseStudy} from './NumericCourseStudy'
import {CourseRoundProgress} from './CourseRoundProgress'
import {BCProgress} from './BCProgress'
import {ReleaseReview} from './ReleaseReview'
import {CourseDesignStudy} from './CourseDesignStudy'
const LearningFlowChecks=lazy(()=>import('./LearningFlowChecks').then(module=>({default:module.LearningFlowChecks})))
const AttributionStudy=lazy(()=>import('./AttributionStudy').then(module=>({default:module.AttributionStudy})))
const SplitRetrievalStudy=lazy(()=>import('./SplitRetrievalStudy').then(module=>({default:module.SplitRetrievalStudy})))
const ResearchEvidenceTransfer=lazy(()=>import('./ResearchEvidenceTransfer').then(module=>({default:module.ResearchEvidenceTransfer})))
const ComparisonPilot=lazy(()=>import('./ComparisonPilot').then(module=>({default:module.ComparisonPilot})))
const LivePilot=lazy(()=>import('./LivePilot').then(module=>({default:module.LivePilot})))
const EvidenceSelection=lazy(()=>import('./EvidenceSelection').then(module=>({default:module.EvidenceSelection})))
const HotpotModelPilot=lazy(()=>import('./HotpotModelPilot').then(module=>({default:module.HotpotModelPilot})))
const GraphContextStudy=lazy(()=>import('./GraphContextStudy').then(module=>({default:module.GraphContextStudy})))
const AutonomousStudy=lazy(()=>import('./AutonomousStudy').then(module=>({default:module.AutonomousStudy})))
const ChronologyStudy=lazy(()=>import('./ChronologyStudy').then(module=>({default:module.ChronologyStudy})))
const ReaderConfirmation=lazy(()=>import('./ReaderConfirmation').then(module=>({default:module.ReaderConfirmation})))
const LargeLocalStudy=lazy(()=>import('./LargeLocalStudy').then(module=>({default:module.LargeLocalStudy})))
const ReproductionProgress=lazy(()=>import('./ReproductionProgress').then(module=>({default:module.ReproductionProgress})))
const CourseReaderValidation=lazy(()=>import('./CourseReaderValidation').then(module=>({default:module.CourseReaderValidation})))

type Resource = {version?: string; updated_at?: string; link?: string}
type Source = {document_id:string; page_start:number; page_end:number; name:string; title:string; text:string; url:string}
type Diagnostic = {question:string; mode:string; index_id:string; answer:string; citations:Source[]; elapsed_s:number|null; status:string}
type Model = {model:string; configured:boolean; historical_connected_at:string|null; historical_model:string|null; same_spec:boolean}
type PublicBenchmark = {state:string;version?:string;verified_at?:string;original_paper_queries:number;expected_paper_queries:number;
  domains:{domain:string;documents:number;source_qa:number;paper_document_count_matches:boolean}[]}
type Summary = {
  course:Resource & {documents:number; pages:number}
  candidate_pool:Resource & {count:number}
  review:Resource & {
    total:number; approved_answerable:number; approved_refusal:number; recommended_total:number; reserve:number; refusal:number
    scope_pages:number; current_version:string; approved_content_types:number
    splits:Record<string,number>; content_types:Record<string,number>; evidence_types:Record<string,number>
    legacy_categories:Record<string,number>; frozen:{version_hash:string; kind:string; count:number; created_at:string}[]
  }
  semantic:(Resource & {id:string; pages:number; chunks:number}) | null
  source_search_pages:number
  graphs:(Resource & {id:string; pages:number; available:boolean; nodes:number|null; edges:number|null})[]
  models:Record<string,Model>
  runtime:ModelState
  research_snapshot:Resource & {state:string;id:string|null;pages:number;chunks:number}
  public_benchmark:PublicBenchmark
  history:Resource & {count:number; questions:number; passed:number; scope_pages:number|null; index_id:string|null}
  formal:(Resource & {id:string; kind:string; questions:number; method_count:number; successful:number; total_answers:number; revealed_sessions:number;finished:boolean})[]
  build:Resource & {pages:number|null; chunks:number|null; index_id:string|null}
}

type Plan = {
  preview_hash:string; blockers:string[]
  dataset:{id:string; version:string|null; content_sha256:string; frozen:boolean; planned_questions:number; eligible_answerable:number; text_diagnostic_ids:string[]}
  retrieval:{methods:string[]; context_tokens:number; max_output_tokens:number}
  budget:{tasks:number; expected_llm_requests:number; llm_request_cap:number; llm_usd_cap:number|null; price_checked_at:string|null}
} & Record<string,unknown>

type FormalRun = {
  run_id:string; index_id:string; dataset_version:string; planned_methods:string[]
  methods:Record<string,{planned:number; scorable:number; states:Record<string,number>}>
}

const methods:Record<string,string> = {
  naive:'文本向量', local:'实体与局部关联', global:'关系与全局主题', hybrid:'实体与关系融合',
  mix:'图谱与文本融合', bm25:'词项检索', bge:'BGE-M3 向量', hybrid_text:'BM25 与 BGE-M3 排名融合',
}
const splitNames:Record<string,string> = {development:'开发', validation:'验证', held_out:'独立测试', unassigned:'未分配'}
const date = (value?:string|null) => value ? new Date(value).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'}) : '未记录'
const counts = (values:Record<string,number>, labels:Record<string,string>={}) =>
  Object.entries(values).map(([key,value])=>`${labels[key]||key} ${value}`).join(' · ') || '无'
async function read<T>(path:string):Promise<T> {
  const result = await fetch('/api/research'+path, {cache:'no-store'})
  if (!result.ok) throw new Error('研究记录读取失败（HTTP '+result.status+'）')
  return result.json()
}

function Provenance({value}:{value:Resource}) {
  return <small className="research-provenance">
    {value.version ? <VersionBadge value={value.version} label="记录"/> : '版本未记录'}
    <span>更新 {date(value.updated_at)}</span>
    {value.link&&<a href={value.link}>查看来源 <ArrowUpRight size={12}/></a>}
  </small>
}

export function ResearchWorkspace({onSource,onSemanticQuestion,courseDemo=false}:{onSource:(source:Source)=>void;onSemanticQuestion:(q:string)=>void;courseDemo?:boolean}) {
  const [studyView,setStudyView]=useState<'reader'|'bc'|'progress'|'numeric'|'course'|'history'>('reader')
  const [visited,setVisited]=useState(()=>new Set(['numeric']))
  const showHistory=!courseDemo
  useEffect(()=>setVisited(previous=>previous.has(studyView)?previous:new Set([...previous,studyView])),[studyView])
  const [summary,setSummary] = useState<Summary>()
  const [plan,setPlan] = useState<Plan>()
  const [formalRun,setFormalRun] = useState<FormalRun>()
  const [rows,setRows] = useState<Diagnostic[]>()
  const [build,setBuild] = useState<{seed_index:string;added_chunks:number;usage?:Record<string,{attempts:number;estimated_cost:number|null;currency:string}>}>()
  const [selected,setSelected] = useState(0)
  const [error,setError] = useState('')
  const [publicDetails,setPublicDetails] = useState<{plan:{planned_questions:number;lower_bound_answer_requests:number;lower_bound_pairwise_judge_requests:number;blockers:string[]};diagnostic:{domains?:{domain:string;unique_questions:number;source_context_hit_at_5:number}[]};
    workflow?:{question_versions:{id:string;count:number}[];generation_inputs:{domain:string;input_tokens:number}[];adapters:Record<string,string>;
      baseline_probes?:{graphrag:{verified:boolean;version?:string;communities?:number};rq_rag:{verified:boolean;checkpoint_loaded:boolean;final_paths?:number}}};
    lexical_study?:{state?:string;protocol_id:string;heldout_domain:string;heldout:{n:number;methods:Record<string,{reciprocal_source_context_rank_at_5:number;source_context_hit_at_5:number}>};primary_mrr_difference:{mean_difference:number;cluster_ci95:number[]};primary_improvement_supported:boolean}}>()
  const [loading,setLoading] = useState(false)
  async function refreshSummary() {
    setLoading(true)
    setError('')
    try {setSummary(await read<Summary>(''))} catch(cause) {setError((cause as Error).message)}
    finally {setLoading(false)}
  }
  useEffect(() => {
    if(courseDemo&&!showHistory)return
    let alive=true
    read<Summary>('').then(value=>{if(alive)setSummary(value)}).catch(e=>{if(alive)setError(e.message)})
    return ()=>{alive=false}
  },[courseDemo,showHistory])
  async function load(action:()=>Promise<void>) {
    setLoading(true); setError('')
    try {await action()} catch(e) {setError((e as Error).message)}
    finally {setLoading(false)}
  }
  const selectedRow=rows?.[selected]
  const graph=summary?.graphs.find(g=>g.pages===summary.review.scope_pages)
  const steps=summary?[
    {label:'语料解析',done:summary.course.documents>0,href:'#library'},
    {label:'研究快照构建',done:summary.research_snapshot.state==='verified',href:'#research'},
    {label:'人工 Gold',done:summary.review.approved_answerable>=15&&summary.review.approved_content_types>=3,href:'#review'},
    {label:'题集冻结',done:summary.review.frozen.some(v=>v.kind==='answerable'),href:'#review'},
    {label:'正式实验',done:summary.formal.some(run=>run.finished),href:'#research'},
    {label:'答案盲评',done:summary.formal.some(run=>run.revealed_sessions>0),href:'#grading'},
  ]:[]
  const currentStep=steps.findIndex(step=>!step.done)
  return <section className="content-page research-page">
    <PageHeader eyebrow="RESEARCH WORKSPACE" title={courseDemo?'研究与验证':'研究概览'}
      description="从论文复现到课程迁移，用实验解释每一次改进。"
      actions={<>{!courseDemo&&<a className="secondary-link" href="#autonomous-study" onClick={event=>{event.preventDefault();document.getElementById('autonomous-study')?.scrollIntoView({behavior:'smooth'})}}>查看自主审核与本地实验<ArrowUpRight size={16}/></a>}
        <a className="secondary-link" href="#baseline">交付质量</a>{(!courseDemo||showHistory)&&<button className="secondary-link" disabled={loading} onClick={()=>void refreshSummary()}>刷新实际状态</button>}</>}/>
    {(!courseDemo||showHistory)&&error&&<p role="alert" className="quality-error">{error}</p>}
    {(!courseDemo||showHistory)&&!summary&&<p role="status">{error?'研究摘要暂不可用':'正在读取研究摘要…'}</p>}
    {courseDemo&&<div className="research-intro"><div><h2>复现 LightRAG</h2><p>在四个领域对照朴素检索与 LightRAG，分两批扩样，并由两位本地评委交换答案顺序判断。</p></div><div><h2>定位引用瓶颈</h2><p>100道本地短答案确认题中，明确问题类型和主体后，答案 F1 从54.42%升至62.21%。</p></div><div><h2>验证课程迁移</h2><p>全课问答按段引用课件，可查看24道开发题与60道课程回归题的回答和来源。</p></div></div>}
    {courseDemo&&<nav className="study-tabs" aria-label="研究内容">{[
      ['reader','问答改进'],['bc','B+C 联合审核'],['progress','本阶段进展'],['numeric','数值问答'],['course','课程对比'],['history','研究档案'],
    ].map(([key,label])=><button key={key} aria-pressed={studyView===key} onClick={()=>setStudyView(key as typeof studyView)}>{label}</button>)}</nav>}
    {courseDemo&&studyView==='progress'&&<CourseRoundProgress onSource={onSource}/>}
    {courseDemo&&studyView==='reader'&&<><ResearchEvidenceTransfer/><SplitRetrievalStudy onSemanticQuestion={onSemanticQuestion}/><AttributionStudy/><ComparisonPilot/><LearningFlowChecks/><CourseReaderValidation onSource={onSource}/></>}
    {courseDemo&&studyView==='bc'&&<BCProgress/>}
    {courseDemo&&studyView==='history'&&<ReleaseReview view="archive" onSource={onSource}/>}
    {(!courseDemo||visited.has('numeric'))&&<div hidden={courseDemo&&studyView!=='numeric'}><NumericCourseStudy onSource={onSource}/></div>}
    {courseDemo&&visited.has('course')&&<div hidden={studyView!=='course'}><CourseDesignStudy onSource={onSource} active={studyView==='course'}/></div>}
    {summary&&(!courseDemo||showHistory)&&<>
      <ReproductionProgress/>
      <LargeLocalStudy/>
      <AutonomousStudy/>
      <ReaderConfirmation/>
      <ChronologyStudy/>
      <LivePilot onSource={onSource}/>
      <HotpotModelPilot/>
      <GraphContextStudy/>
      <EvidenceSelection/>
      <ServiceReadiness models={summary.runtime}/>
      <p className="status-observation">状态读取于 {date(summary.runtime.observed_at)} · {summary.runtime.connection_probe==='local_health_cache'?'当前连通性来自本地服务健康缓存':'当前连通性按历史验证记录展示'}</p>
      <div className="research-key-metrics">
        <MetricCard label="已导入资料" value={summary.course.documents} unit="份" icon={<BookOpen size={19}/>} detail={summary.course.pages+' 个 PDF 物理页'}/>
        <MetricCard label="原文检索范围" value={summary.source_search_pages} unit="页" icon={<Search size={19}/>}
          detail={'语义 '+(summary.runtime.services?.semantic?.index?.pages??summary.semantic?.pages??'—')+' 页 · 图谱问答 '+(summary.runtime.course_demo?.enabled?summary.runtime.course_demo.pages:summary.graphs[0]?.available?summary.graphs[0].pages:'—')+' 页'}/>
        <MetricCard label="研究快照" value={summary.research_snapshot.pages} unit="页" icon={<Network size={19}/>}
          detail={summary.research_snapshot.state==='verified'?(graph?.nodes??'未记录')+' 实体 · '+(graph?.edges??'未记录')+' 关系 · 哈希已校验':'独立快照待准备或校验失败'}/>
        <MetricCard label="人工 Gold 实验" value={summary.formal.length} unit="组" icon={<FlaskConical size={19}/>}
          detail={'可答获批 '+summary.review.approved_answerable+' 题 · 冻结 '+summary.review.frozen.length+' 版'}/>
      </div>
      <article className="panel public-benchmark-panel">
        <div className="section-heading"><h2>原论文公共基准</h2><StatusBadge tone={summary.public_benchmark.state==='prepared'?'info':'neutral'}>{summary.public_benchmark.state==='prepared'?'语料已准备':'待准备'}</StatusBadge></div>
        <p>独立于下方课程迁移实验；公共基准按论文协议准备，不受课程 Gold 的 15 题门槛阻塞。</p>
        <div className="public-benchmark-metrics"><span><strong>{summary.public_benchmark.domains.length}</strong> 个领域</span>
          <span><strong>{summary.public_benchmark.domains.reduce((n,r)=>n+r.documents,0)}</strong> 份去重文档</span>
          <span><strong>{summary.public_benchmark.domains.reduce((n,r)=>n+r.source_qa,0)}</strong> 条随附问答 · 辅助数据</span>
          <span><strong>{summary.public_benchmark.original_paper_queries} / {summary.public_benchmark.expected_paper_queries}</strong> 道原论文综合题已取得</span></div>
        <p>随附问答与原论文按“用户 × 任务”生成的综合题分开保存。原论文 500 题综合问答与对应评判尚未执行；已完成的缩小复现和组件验证见上方研究记录。</p>
        {summary.public_benchmark.verified_at&&<small>语料上次完整校验：{date(summary.public_benchmark.verified_at)} · <code>{summary.public_benchmark.version}</code></small>}
        <div className="public-benchmark-actions"><button className="secondary-link" disabled={loading} onClick={()=>void load(async()=>setPublicDetails(await read('/public-benchmark')))}>查看公共基准准备</button></div>
        {publicDetails&&<div className="public-benchmark-details">
          <div className="quality-table-wrap"><table><thead><tr><th>领域</th><th>文档</th><th>辅助问答</th><th>论文文档数对照</th></tr></thead><tbody>{summary.public_benchmark.domains.map(row=><tr key={row.domain}><td>{row.domain}</td><td>{row.documents}</td><td>{row.source_qa}</td><td>{row.paper_document_count_matches?'一致':'待核对'}</td></tr>)}</tbody></table></div>
          <p>完整协议计划 {publicDetails.plan.planned_questions} 题，答案生成至少 {publicDetails.plan.lower_bound_answer_requests} 次、双顺序成对评判 {publicDetails.plan.lower_bound_pairwise_judge_requests} 次；构图、改写、Embedding 与重试另计。预算尚未申请。</p>
          <p>下一步：取得原始题文件，或以明确的新版本重新生成综合题；补齐模型配置、基线运行器并申请独立预算。</p>
          {publicDetails.workflow&&<div className="paper-readiness"><h3>论文执行链准备</h3>
            <p>公共题集封存 {publicDetails.workflow.question_versions.length} 版；已具备问题导入、答案对齐、AB/BA 导出、四维评判统计和离线断点日志。</p>
            <p>Naive / HyDE 已具备独立文本向量索引，建库不调用图谱抽取。HyDE 保留假设文本与均值向量追踪，最终引用只来自真实资料。LightRAG 现代官方核心适配器已通过隔离模型测试。</p>
            {publicDetails.workflow.baseline_probes&&<>
              <p>GraphRAG：{publicDetails.workflow.baseline_probes.graphrag.verified?`官方 ${publicDetails.workflow.baseline_probes.graphrag.version} 的抽取解析、社区、报告和 Global map/reduce 测试已通过（Fixture，独立环境）`:'结构验证待完成'}。真实资料构图与预算执行链仍待完成。</p>
              <p>RQ-RAG：{publicDetails.workflow.baseline_probes.rq_rag.verified?'官方改写、分解、消歧控制流测试已通过':'控制流验证待完成'}；训练检查点{publicDetails.workflow.baseline_probes.rq_rag.checkpoint_loaded?'已加载':'尚未加载'}，不能当作正式模型验收。</p>
            </>}
            <p>真实公开语料的模型问答尚未执行；历史配置、训练模型和完整运行条件分别核验。</p>
            {publicDetails.workflow.generation_inputs.map(input=><p key={input.domain}>待生成问题输入：{input.domain.toUpperCase()} · {input.input_tokens.toLocaleString()} Token · 未发请求</p>)}
          </div>}
          {publicDetails.lexical_study?.state==='complete'&&<div className="lexical-study-result"><h3>外部领域检索验证</h3>
            <p>{publicDetails.lexical_study.heldout_domain.toUpperCase()} · {publicDetails.lexical_study.heldout.n} 个问题 · 无模型调用。方案在读取外部题目前冻结。</p>
            <div className="quality-table-wrap"><table><thead><tr><th>方法</th><th>来源文档 Hit@5</th><th>MRR@5</th></tr></thead><tbody>{Object.entries(publicDetails.lexical_study.heldout.methods).map(([key,row])=><tr key={key}><td>{({doc_bm25:'整篇 BM25',chunk_bm25:'分块 BM25',doc_chunk_rrf:'整篇与分块 RRF'} as Record<string,string>)[key]||key}</td><td>{(row.source_context_hit_at_5*100).toFixed(2)}%</td><td>{row.reciprocal_source_context_rank_at_5.toFixed(4)}</td></tr>)}</tbody></table></div>
            <p>融合相对分块 MRR 差值 {publicDetails.lexical_study.primary_mrr_difference.mean_difference.toFixed(4)}；95% 聚类区间 [{publicDetails.lexical_study.primary_mrr_difference.cluster_ci95.map(x=>x.toFixed(4)).join(', ')}]。{publicDetails.lexical_study.primary_improvement_supported?'当前来源检索指标支持改进。':'本次未支持融合优于分块检索，保留负面结果。'}</p>
            <small>这是随附问答的来源文档检索验证，不是 LightRAG 问答质量或原论文胜率；RRF 是已有方法。</small>
          </div>}
          {!!publicDetails.diagnostic.domains?.length&&<details><summary>无需模型的辅助检索诊断</summary><p>文档级 BM25 对照随附问答的来源上下文，不是问答准确率或原论文胜率。</p>{publicDetails.diagnostic.domains.map(row=><p key={row.domain}>{row.domain} · {row.unique_questions} 个不同问题 · 来源文档 Hit@5 {(row.source_context_hit_at_5*100).toFixed(1)}%</p>)}</details>}
        </div>}
      </article>
      <section className="research-workflow" aria-label="课程研究流程">
        <div className="section-heading"><h2>历史人工审核分支（可选）</h2><StatusBadge tone={currentStep>=0?'neutral':'success'}>{currentStep>=0?'保留状态：'+steps[currentStep].label:'历史流程已完成'}</StatusBadge></div>
        <p>当前按自主审核策略推进，上方公开题集与本地实验独立运行。此处保留既有人工审核记录。</p>
        <ol>{steps.map((step,i)=><li key={step.label} className={step.done?'complete':i===currentStep?'current':''}>
          <a href={step.href}><span>{step.done?<Check size={16}/>:String(i+1).padStart(2,'0')}</span><strong>{step.label}</strong><small>{step.done?'已完成':i===currentStep?'进行中':'待推进'}</small></a>
        </li>)}</ol>
      </section>
      <div className="section-heading resource-heading"><h2>资源快照与历史云端记录</h2><a href="https://aclanthology.org/2025.findings-emnlp.568/" target="_blank" rel="noreferrer">LightRAG 论文<ArrowUpRight size={14}/></a></div>
      <div className="research-resource-grid">
        <article className="panel"><h2>独立研究输入</h2><p>{summary.research_snapshot.state==='verified'?'已封存并通过文件哈希校验':'快照待准备或校验失败'} · {summary.research_snapshot.chunks} 片段</p>
          {summary.research_snapshot.id&&<p><code>{summary.research_snapshot.id}</code></p>}<Provenance value={summary.research_snapshot}/><p>实验使用单独运行副本，查询缓存不会写回封存输入。</p></article>
        <article className="panel"><h2>原始课程范围</h2><p>{summary.course.documents} 份 · {summary.course.pages} 个 PDF 物理页</p><Provenance value={summary.course}/></article>
        <article className="panel"><h2>候选题池</h2><p>全课程 {summary.candidate_pool.count} 道候选题。当前 {summary.review.scope_pages} 页审核子集含 {summary.review.recommended_total} 道推荐、{summary.review.reserve} 道备选可答与 {summary.review.refusal} 道单列拒答。</p><Provenance value={summary.candidate_pool}/></article>
        <article className="panel"><h2>人工批准与冻结</h2><p>可答 {summary.review.approved_answerable} · 拒答 {summary.review.approved_refusal} · 冻结 {summary.review.frozen.length} 版。</p><p>审核用途 {counts(summary.review.splits,splitNames)}。</p>
          <Provenance value={{...summary.review,version:summary.review.current_version}}/>
          <details><summary>类别、证据与冻结版本</summary><p>内容类型 {counts(summary.review.content_types,contentTypes)}。</p><p>证据类型可多选 {counts(summary.review.evidence_types,evidenceTypes)}。</p><p>旧类别 {counts(summary.review.legacy_categories)}。</p><p>获批可答题覆盖 {summary.review.approved_content_types}/{Object.keys(contentTypes).length} 种内容类型。</p>
            {summary.review.frozen.map(v=><p key={v.version_hash}>{v.kind==='answerable'?'可答':'拒答'} · {v.count} 题 · {date(v.created_at)} · <a href={`/api/stage6/frozen/${v.version_hash}/manifest.json`}><code>{v.version_hash.slice(0,16)}</code></a></p>)}
          </details>
        </article>
        <article className="panel"><h2>历史云端语义索引</h2>{summary.semantic?<><p>{summary.semantic.pages} 页 · {summary.semantic.chunks} 片段 · <code>{summary.semantic.id}</code></p><Provenance value={summary.semantic}/></>:<p>暂无可读取的历史索引。</p>}<p>当前全课文本问答范围见上方运行状态。</p></article>
        <article className="panel"><h2>历史云端图谱</h2>{summary.graphs.map(g=><div key={g.id}><p>{g.pages} 页 · <code>{g.id}</code> · {g.available?`${g.nodes??'未记录'} 实体 / ${g.edges??'未记录'} 关系`:'文件未就绪'}</p><Provenance value={g}/></div>)}<p>当前图谱问答 {summary.runtime.course_demo?.enabled?summary.runtime.course_demo.pages:summary.graphs[0]?.pages??'—'} 页。上方保留各阶段云端图谱。</p></article>
        <article className="panel"><h2>40 页构图任务</h2><p>{summary.build.pages??'未记录'} 页 · {summary.build.chunks??'未记录'} 片段 · <code>{summary.build.index_id??'未记录'}</code></p><Provenance value={summary.build}/>
          <button className="text-button" disabled={loading} onClick={()=>void load(async()=>setBuild(await read('/build')))}>查看构图用量</button>
          {build&&<><p>新增 {build.added_chunks??'未记录'} 个片段。复用索引 <code>{build.seed_index??'未记录'}</code>。</p>{Object.entries(build.usage||{}).map(([key,v])=><p key={key}>{key.toUpperCase()} · {v.attempts} 次请求 · 估算 {v.estimated_cost??'未记录'} {v.currency}</p>)}</>}
        </article>
      </div>
      <div className="research-columns">
        <article className="panel"><h2>历史云端连接与诊断</h2>
          {Object.entries(summary.models).map(([key,m])=><div key={key}>
            <p><strong>{key==='llm'?'LLM':'Embedding'}</strong> {m.model||'未记录'} · {m.configured?'配置已填写':'配置未齐'}</p>
            <p>历史连接 {m.historical_connected_at?`${date(m.historical_connected_at)} · ${m.historical_model||'模型未记录'} · ${m.same_spec?'与当前规格一致':'规格有差异'}`:'未记录'}</p>
          </div>)}
          <p>历史功能诊断 {summary.history.passed}/{summary.history.count} 条通过。当前服务状态见上方运行卡片。</p>
          <p>{summary.formal.some(run=>run.revealed_sessions>0)?'已揭示的人工评分可在答案盲审页核查。':'人工 Gold 分支的质量评分尚未完成。'}</p>
        </article>
        <article className="panel"><h2>人工 Gold 效果实验 <span className="section-count">{summary.formal.length}</span></h2>
          {summary.formal.length?summary.formal.map(run=><div key={run.id}><p>{run.kind==='refusal'?'拒答':'可答'} · {run.questions} 题 · {run.method_count} 方法 · {run.successful}/{run.total_answers} 成功 · 已揭示评分 {run.revealed_sessions} 份</p><Provenance value={run}/><button className="text-button" disabled={loading} onClick={()=>void load(async()=>setFormalRun(await read('/formal/'+encodeURIComponent(run.id))))}>查看方法结果</button> <a href="#grading">答案盲审</a></div>):<EmptyState title="人工 Gold 分支尚无正式实验" description="人工题集审核与冻结后可在这里查看结果。自主研究与公开题集的本地结果见上方各项研究记录。"/>}
          <button className="primary" disabled={loading} onClick={()=>void load(async()=>setPlan(await read('/plan')))}>查看只读实验计划</button>
        </article>
      </div>
      {formalRun&&<article className="panel research-plan"><h2>正式运行 · 方法任务统计</h2>
        <p>运行 {formalRun.run_id} · 索引 {formalRun.index_id}</p><VersionBadge value={formalRun.dataset_version} label="冻结题集"/>
        <div className="quality-table-wrap"><table><thead><tr><th>方法</th><th>成功 / 计划</th><th>可评分</th><th>任务状态</th></tr></thead><tbody>
          {formalRun.planned_methods.map(method=>{const row=formalRun.methods[method];return <tr key={method}><td>{method}</td><td>{row?`${row.states.success}/${row.planned}`:'—'}</td><td>{row?.scorable??'—'}</td><td>{row?counts(Object.fromEntries(Object.entries(row.states).filter(([,count])=>count>0))):'未记录'}</td></tr>})}
        </tbody></table></div>
      </article>}
      {plan&&<article className="panel research-plan"><h2>实验计划预览</h2>
        <p>{plan.dataset.frozen?'冻结版本':'推荐队列估算'} · {plan.dataset.planned_questions} 题 · {plan.budget.tasks} 个任务 · 文本准入 {plan.dataset.eligible_answerable} 题。</p>
        <ul>{plan.blockers.map(reason=><li key={reason}>{reason}</li>)}</ul>
        <p>预计 LLM {plan.budget.expected_llm_requests} 次 · 请求上限 {plan.budget.llm_request_cap} · 费用上限 {plan.budget.llm_usd_cap==null?'未记录':`USD ${plan.budget.llm_usd_cap}`}。历史核价 {date(plan.budget.price_checked_at)}。</p>
        <p>上下文 {plan.retrieval.context_tokens} Token · 单次输出 {plan.retrieval.max_output_tokens} Token。</p>
        <div className="method-list">{plan.retrieval.methods.map((key,i)=><div key={key}><span className={'method-mark mark-'+i}/><strong>{key.toUpperCase()}</strong><span>{methods[key]}</span></div>)}</div>
        <details><summary>题集、模型、提示词、缓存与版本明细</summary><div className="plan-sections">{Object.entries(plan).filter(([key])=>!['blockers','kind','authorized','preview_hash'].includes(key)).map(([key,value])=><section key={key}><h3>{({dataset:'题集与用途',index:'图谱、索引与 OCR',code:'代码版本',models:'模型配置',prompt:'生成提示词',retrieval:'检索参数',execution:'执行与恢复',budget:'预算与价格'} as Record<string,string>)[key]||key}</h3><pre>{JSON.stringify(value,(_key,v)=>v===null||v===''?'未记录':v,2)}</pre></section>)}</div></details>
      </article>}
      <article className="panel research-diagnostics"><h2>历史功能诊断 {summary.history.count} 条</h2>
        <p>{summary.history.questions} 题 · {summary.history.scope_pages??'未记录'} 页试点 · <code>{summary.history.index_id??'未记录'}</code> · 答案准确率待人工审核。</p>
        <Provenance value={summary.history}/>
        <button className="text-button" disabled={loading} onClick={()=>void load(async()=>setRows((await read<{results:Diagnostic[]}>('/diagnostics')).results))}>只读重放已保存结果</button>
        {rows?.length===0&&<p>没有历史诊断记录。</p>}
        {selectedRow&&<><label>历史诊断记录<select value={selected} onChange={e=>setSelected(Number(e.target.value))}>{rows?.map((row,i)=><option key={i} value={i}>{row.mode.toUpperCase()} · {row.question}</option>)}</select></label>
          <p>{selectedRow.mode.toUpperCase()} · {selectedRow.elapsed_s==null?'延迟未记录':selectedRow.elapsed_s.toFixed(2)+' 秒'} · {selectedRow.status==='passed'?'历史诊断通过':selectedRow.status}</p>
          <pre>{selectedRow.answer||'未记录答案'}</pre>
          <ul>{selectedRow.citations?.map((source,i)=><li key={i}><button className="text-button" onClick={()=>onSource(source)}>{source.name} · PDF {source.page_start}</button></li>)}</ul>
        </>}
      </article>
    </>}
  </section>
}
