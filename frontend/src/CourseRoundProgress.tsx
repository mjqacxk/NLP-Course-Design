import {useEffect,useState} from 'react'
import {startVisiblePolling} from './visiblePolling'
import type {CourseSource} from './SourceViewer'
type State={catalog?:{n:number;id:string;human_gold:number;types:Record<string,number>;review_routes:Record<string,number>};latest_catalog?:{id:string;n:number;holdout:number;all_types:Record<string,number>}|null;pipeline?:{stages:Record<string,{state:string}>};comparison?:{summaries?:Record<string,{n:number;joint_proxy:number;recall_at5:number;failures:number}>};role?:{n?:number;passes_gate?:boolean};performance?:Record<string,{n:number;complete:number;total_s:{p50:number;p95:number}}>}
type Case={id:string;question:string;answer:string;type:string;split?:string;review_route:string;sources:Record<string,CourseSource>;points:{claim?:string;quote?:string;source?:string}[]}
const names:Record<string,string>={chapters:'两章图谱初次构建',chapters_recovery:'图谱隔离修复与重载',study_prepare:'冻结对照',comparison:'文本基线对照',role_confirmation:'角色确认',http_performance:'问答性能',refusals:'拒答检查'}
const categories:Record<string,string>={definition:'定义',principle:'原理',comparison:'比较',cross_chapter:'跨课件',numeric_formula:'数值与公式',source_short_answer:'原文短答练习'}
export function CourseRoundProgress({onSource}:{onSource:(s:CourseSource)=>void}){
 const [state,setState]=useState<State>(),[error,setError]=useState(''),[cases,setCases]=useState<Case[]>([]),[selected,setSelected]=useState('')
 const [query,setQuery]=useState('')
 useEffect(()=>{const refresh=async()=>{try{const r=await fetch('/api/course-rounds/status');if(!r.ok)throw new Error('阶段记录暂不可用');setState(await r.json());setError('')}catch(e){setError((e as Error).message)}};void refresh();return startVisiblePolling(refresh,15000)},[])
 const term=query.trim().toLowerCase()
 const visible=cases.filter(row=>[row.question,...Object.values(row.sources).map(source=>source.name)].some(text=>text.toLowerCase().includes(term)))
 const current=visible.find(r=>r.id===selected)??visible[0]
 const datasetUrl=state?.latest_catalog?'/api/course-rounds/dataset/latest':'/api/course-rounds/dataset'
 const [datasetError,setDatasetError]=useState('')
 async function showQuestions(){try{const r=await fetch(datasetUrl);if(!r.ok)throw new Error('冻结题集读取失败（HTTP '+r.status+'）');const data=await r.json();setCases(data.questions);setSelected(data.questions[0]?.id||'');setDatasetError('')}catch(e){setDatasetError((e as Error).message)}}
 return <section className="content-page"><div className="panel"><h2>本阶段实施与验收</h2><p>全课文本问答、两个独立章节、冻结 Silver 题集与真实本地对照。失败和未通过门槛的候选保留在记录中。</p>{error&&<p role="alert">{error}</p>}
 {state?.latest_catalog&&<><p>最新冻结题集 {state.latest_catalog.n} 题 · 已完成自主复核 · 其中 {state.latest_catalog.holdout} 题来自扩展批次。题集标签为 Silver。</p><p>题集版本 <code>{state.latest_catalog.id}</code> · {Object.entries(state.latest_catalog.all_types).map(([type,n])=>`${categories[type]||type} ${n}`).join(' · ')}</p></>}
 <p>历史阶段题集 {state?.catalog?.n??'读取中'} 题 · 自主 Silver · 下方文本对照沿用该阶段的确认子集。</p>
 <p>角色诊断结论：{state?.role?.n!=null?`${state.role.n}组 · ${state.role.passes_gate?'通过预定门槛':'已结项，候选未采用'}`:'正在读取归档结论'}</p>
 <div className="quality-table-wrap"><table><thead><tr><th>阶段</th><th>状态</th></tr></thead><tbody>{Object.entries(state?.pipeline?.stages||{}).map(([key,row])=><tr key={key}><td>{names[key]||key}</td><td>{key==='chapters'&&row.state==='failed'&&state?.pipeline?.stages.chapters_recovery?.state==='completed'?'初次失败，已另建隔离版本恢复':({completed:'已执行',running:'运行中',failed:'已记录失败'} as Record<string,string>)[row.state]||row.state}</td></tr>)}</tbody></table></div>
 {state?.comparison?.summaries&&<><h3>同范围文本对照</h3><p>以下为必要词项与指定页引用的代理指标，语义正确性另列。</p><table><thead><tr><th>方法</th><th>题数</th><th>词项＋引用</th><th>Recall@5</th><th>失败</th></tr></thead><tbody>{Object.entries(state.comparison.summaries).map(([key,r])=><tr key={key}><td>{key.toUpperCase()}</td><td>{r.n}</td><td>{(r.joint_proxy*100).toFixed(1)}%</td><td>{(r.recall_at5*100).toFixed(1)}%</td><td>{r.failures}</td></tr>)}</tbody></table></>}
 {state?.performance&&<><h3>历史阶段 HTTP 性能</h3><p>以下来自原冻结版本；当前发布的性能需单独测量。</p>{Object.entries(state.performance).map(([key,r])=><p key={key}>{key==='True'?'复用':'首次'} · {r.complete}/{r.n} 完成 · P50 {r.total_s?.p50.toFixed(2)}s / P95 {r.total_s?.p95.toFixed(2)}s</p>)}</>}
 <button className="secondary-link" disabled={!state} onClick={()=>void showQuestions()}>查看冻结题目与证据</button><a className="secondary-link" href={datasetUrl} target="_blank" rel="noreferrer">导出当前题集 JSON</a>
 {state?.latest_catalog&&<a className="secondary-link" href="/api/course-rounds/dataset" target="_blank" rel="noreferrer">历史题集 JSON</a>}
 {datasetError&&<p role="alert">{datasetError}</p>}
 {cases.length>0&&<><label className="search-field">搜索练习题<input value={query} onChange={e=>setQuery(e.target.value)} placeholder="输入问题关键词或课件名称"/></label><p role="status">匹配 {visible.length} / {cases.length} 题</p>{visible.length>0&&<label>已冻结问题<select aria-label="本阶段冻结问题" value={current?.id??''} onChange={e=>setSelected(e.target.value)}>{visible.map(r=><option key={r.id} value={r.id}>{r.question}</option>)}</select></label>}</>}
 {current&&<article><h3>{current.question}</h3><p>{current.answer}</p><p>类型 {categories[current.type]||current.type}{current.split&&(current.split==='confirmation'?' · 确认子集':' · 开发子集')}</p><details><summary>必要得分点与原文</summary><ul>{current.points.map((point,i)=><li key={i}>{point.claim||point.quote||JSON.stringify(point)}{point.claim&&point.quote&&<blockquote>{point.quote}</blockquote>}</li>)}</ul></details>{Object.entries(current.sources).map(([key,source])=><button key={key} className="secondary-link" onClick={()=>onSource({...source,excerpt:current.points.find(point=>point.source===key)?.quote??source.excerpt})}>{source.name} · PDF {source.page_start}</button>)}</article>}
 </div></section>
}
