import {useEffect,useState} from 'react'
import type {CourseSource} from './SourceViewer'
import {CourseQuestionBank} from './CourseQuestionBank'
import {BCProgress} from './BCProgress'
import {CourseRuleLab} from './CourseRuleLab'
import {PageHeader} from './ui'

type Summary={id:string;published_at:string;current_catalog?:{state:string;changed_documents:string[];new_documents:string[]};completion:{total:number;disposed:number;open_items:number};graph_items:number;graph_counts:Record<string,number>;graphs:{key:string;original_nodes:number;original_edges:number;published_nodes:number;published_edges:number}[];ocr_count:number;ocr_modes:Record<string,number>;legacy_count:number;course_questions:number;visual_questions:number;audit_protocol:Record<string,string>}
type Decision={name:string;kind:string;disposition:string;reason:string;support_quote?:string;display_description:string;sources:CourseSource[]}
type Page=CourseSource&{disposition:string;reason:string}
type Legacy={group:string;id:string;question:string;disposition:string;reason:string}
const graphNames:Record<string,string>={main40:'主图谱 · 40 页',pilot5:'早期图谱 · 5 页',chapter12:'第 12 讲',chapter7:'第 7 讲',chapter10:'第 10 讲'}
export function ReleaseReview({view='overview',onSource}:{view?:'overview'|'questions'|'answers'|'archive';onSource:(s:CourseSource)=>void}){
 const [data,setData]=useState<Summary>(),[error,setError]=useState(''),[tab,setTab]=useState('graph'),[filter,setFilter]=useState(''),[kind,setKind]=useState('published')
 const [graph,setGraph]=useState<Decision[]>([]),[pages,setPages]=useState<Page[]>([]),[legacy,setLegacy]=useState<Legacy[]>([])
 const [recordLimit,setRecordLimit]=useState(20)
 useEffect(()=>setRecordLimit(20),[tab,kind,filter])
 const graphRecords=graph.filter(r=>r.disposition===kind&&r.name.toLowerCase().includes(filter.toLowerCase()))
 const pageRecords=pages.filter(p=>(p.name+' '+p.page_start).includes(filter))
 const legacyRecords=legacy.filter(r=>r.question.includes(filter))
 const recordCount=tab==='graph'?graphRecords.length:tab==='ocr'?pageRecords.length:legacyRecords.length
 async function get(path:string){const r=await fetch('/api/release-review'+path);if(!r.ok)throw new Error('交付审核记录暂不可用，请检查服务版本。');return r.json()}
 useEffect(()=>{get('').then(setData).catch(e=>setError(e.message))},[])
 async function load(which:string){setTab(which);setFilter('');try{if(which==='graph')setGraph(Object.values(await get('/graph_decisions')));if(which==='ocr')setPages(await get('/ocr_pages'));if(which==='archive')setLegacy(await get('/legacy_records'))}catch(e){setError((e as Error).message)}}
 useEffect(()=>{if(view==='archive')void load('archive');else if(view==='overview')void load('graph')},[view])
 return <section className="content-page release-page"><PageHeader eyebrow={view==='questions'?'PRACTICE & DISCOVERY':view==='answers'?'EXPERIMENT EVALUATION':'RELEASE & EVIDENCE'} title={view==='questions'?'课程题库':view==='answers'?'答案评测':view==='archive'?'审核档案':'交付质量'} description={view==='questions'?'从概念理解到规则计算，让每一次练习都有据可查。':view==='answers'?'比较方法、读懂指标，沿原始记录核查研究结论。':'检查发布范围、处置结论与原文来源。'}/>{(view==='overview'||view==='archive')&&<div className="panel"><h2>{view==='archive'?'历史审核记录':'发布质量与来源'}</h2>
 <p>当前课程发布版的审核结果、处置理由和原文来源。自主审核与历史人工工作区分开保存。</p>
 {error&&<p role="alert">{error}</p>}
 {!data&&!error&&<p role="status">正在读取交付记录…</p>}
 {data&&<><div className="quality-metrics"><div><span>交付审核处置</span><strong>{data.completion.disposed}/{data.completion.total}</strong></div><div><span>结项版本未结事项</span><strong>{data.completion.open_items}</strong></div><div><span>结项版题库</span><strong>{data.course_questions} 题</strong></div><div><span>课件原页</span><strong>{data.ocr_count} 页</strong></div></div>
 <p>结项版本 {data.id.slice(0,12)} · {new Date(data.published_at).toLocaleDateString()} · 当前课件目录{data.current_catalog?.state==='matched'?'与结项版本一致':data.current_catalog?.state==='changed'?'已变化，历史结项不代表新增资料已审核':'状态未核对'}</p><p>100% 表示本版本清单中的条目均已有保留、修订、隔离或归档结论。内容采用自主 Silver 标签；不表示模型回答或 OCR 达到 100% 正确率。</p>
 {view==='overview'&&<><nav className="study-tabs" aria-label="交付审核内容">{[['graph','图谱审核'],['ocr','课件与 OCR'],['archive','旧任务结档']].map(([id,label])=><button key={id} aria-pressed={tab===id} onClick={()=>void load(id)}>{label}</button>)}</nav>
 {tab==='graph'&&<><p>{data.audit_protocol.entities} {data.audit_protocol.relations}</p><p>去重条目 {data.graph_items} · 发布 {data.graph_counts.published||0} · 隔离 {data.graph_counts.isolated||0}。原始抽取与研究索引保持可追溯。</p><div className="quality-table-wrap"><table><thead><tr><th>图谱</th><th>原实体／关系</th><th>发布实体／关系</th></tr></thead><tbody>{data.graphs.map(g=><tr key={g.key}><td>{graphNames[g.key]||g.key}</td><td>{g.original_nodes} / {g.original_edges}</td><td>{g.published_nodes} / {g.published_edges}</td></tr>)}</tbody></table></div><label>处置筛选<select aria-label="图谱处置筛选" value={kind} onChange={e=>setKind(e.target.value)}><option value="published">已审核发布</option><option value="isolated">已隔离留档</option></select></label></>}
 {tab==='ocr'&&<><p>{data.audit_protocol.ocr}</p><p>原页优先 {data.ocr_modes.image_priority||0} 页 · 普通文本 {data.ocr_modes.text_search||0} 页。图表、箭头和复杂公式通过课件原页查看。</p></>}
 </>}
 {(view==='archive'||(view==='overview'&&tab==='archive'))&&<><p>{data.legacy_count} 条旧候选记录已结档，由该结项版本的 {data.course_questions} 题题库替代。当前冻结练习题集见“课程题库”。旧研究的失败、未采用方案和未采集指标保留为历史记录，不构成本版使用前置任务。</p><p><a href="/api/release-review/legacy_records" target="_blank" rel="noreferrer">导出结档明细</a> · <a href="/api/research/bc-review" target="_blank" rel="noreferrer">已完成实验与校验记录</a></p></>}
 {(view==='overview'||view==='archive')&&<label className="search-field">筛选记录<input aria-label="筛选审核记录" placeholder="输入概念、课件或问题关键词" value={filter} onChange={e=>setFilter(e.target.value)}/></label>}
 {(view==='overview'||view==='archive')&&<p className="release-record-count" role="status">匹配 {recordCount} 条记录 · 已显示 {Math.min(recordCount,recordLimit)} 条</p>}
 {view==='overview'&&tab==='graph'&&<div className="release-records">{graphRecords.slice(0,recordLimit).map((r,i)=><details key={r.name+i}><summary>{r.kind==='entity'?'实体':'关系'} · {r.name} · {r.disposition==='published'?'已审核发布':'已隔离'}</summary><p>{r.reason}</p>{r.support_quote&&<blockquote>{r.support_quote}</blockquote>}{r.display_description&&<p style={{whiteSpace:'pre-wrap'}}>{r.display_description}</p>}{r.sources.map((s,j)=><button className="secondary-link" key={j} onClick={()=>onSource(s)}>{s.name} · PDF {s.page_start}</button>)}</details>)}</div>}
 {view==='overview'&&tab==='ocr'&&<div className="release-records">{pageRecords.slice(0,recordLimit).map(p=><details key={p.document_id+p.page_start}><summary>{p.name} · PDF {p.page_start} · {p.disposition==='image_priority'?'原页优先':'正文可检索'}</summary><p>{p.reason}</p><button className="secondary-link" onClick={()=>onSource(p)}>查看已核对的原页</button></details>)}</div>}
 {(view==='archive'||(view==='overview'&&tab==='archive'))&&<div className="release-records">{legacyRecords.slice(0,recordLimit).map((r,i)=><details key={r.group+r.id+i}><summary>{r.question||r.id} · 已结档</summary><p>{r.reason}</p><small>历史集合 {r.group} · {r.id}</small></details>)}</div>}
 {(view==='overview'||view==='archive')&&recordCount>recordLimit&&<button className="secondary-link" onClick={()=>setRecordLimit(n=>n+20)}>继续显示 20 条记录</button>}
 <p><a href="/api/release-review" target="_blank" rel="noreferrer">交付审核清单 JSON</a></p></>}
 </div>}{view==='questions'&&<><CourseQuestionBank onSource={onSource}/><CourseRuleLab onSource={onSource}/></>} {view==='answers'&&<BCProgress/>}</section>
}
