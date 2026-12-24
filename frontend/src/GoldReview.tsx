import {useEffect,useLayoutEffect,useRef,useState} from 'react'
import {Check,ChevronLeft,ChevronRight,FileText,LoaderCircle,Plus,Save,X} from 'lucide-react'
import './gold.css'
import {EditableText} from './EditableText'
import {StatusBadge} from './ui'
import {matchesReview, reconcileDraft, selectReview, sourceId} from './reviewState'
import {ResearchLabels,contentTypes,evidenceTypes,type ResearchLabelsValue} from './ResearchLabels'

type Source={printed_slide?:number;document_id:string;page_start:number;page_end:number;name:string;title:string;text:string;url:string}
type Evidence={document_id:string;document_name?:string;page:number;quote:string;image_url?:string;url?:string;printed_slide?:number}
type ScopeEvidence=Evidence & {index_id:string;indexed_chunks:{chunk_id:string;text:string}[]}
type Point={id:string;text:string;weight:number;evidence_indices:number[]}
type EvidenceOption={label:string;point_id:string;point_text:string;groups:string[][]}
type Row={suggestion?:{note:string;point_groups?:Record<string,string[][]>;options?:EvidenceOption[]};research?:ResearchLabelsValue;research_audit?:{automatic_check:string;ai_recommendation:string;findings:string[]};approval_kind?:string;id:string;question:string;reference_answer:string;category:string;difficulty:string;scoring_points:Point[];gold_evidence:Evidence[];review_notes:string;scope_absence_confirmed?:boolean;recommended:boolean;recommendation_rank:number|null;recommendation_reason:string;requires_image:boolean;review_checks:{kind:string;finding:string}[];review_status:string;revision:number;material_version:string;reviewer:string;reviewed_at:string;last_saved_at?:string;has_unapproved_changes?:boolean}
const categories:Record<string,string>={definition:'定义型',principle:'原理型',comparison:'比较型',cross_chapter:'跨章节',multi_hop:'多跳推理',unanswerable:'拒答'}
const statuses:Record<string,string>={pending:'待审核',approved:'已批准',rejected:'人工拒绝',verification_needed:'需进一步核验'}
const content=(r:Row)=>({question:r.question,reference_answer:r.reference_answer,category:r.category,difficulty:r.difficulty,scoring_points:r.scoring_points,gold_evidence:r.gold_evidence,review_notes:r.review_notes||'',scope_absence_confirmed:!!r.scope_absence_confirmed,research:r.research||null})
async function api(path:string,body?:unknown){const response=await fetch('/api/stage6/'+path,{cache:'no-store',...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});const value=await response.json();if(!response.ok)throw new Error(typeof value.detail==='string'?value.detail:'字段校验失败，请检查得分点和证据');return value}

function stableGroups(row:Row): Record<string,string[][]> {
  return row.research?.point_evidence_id_groups ?? Object.fromEntries(
    Object.entries(row.research?.point_evidence_groups ?? {}).map(([id, groups]) => [
      id, groups.map(group => group.map(i => row.gold_evidence[i]).filter(Boolean).map(sourceId)),
    ]),
  )
}

function EvidenceGroups({sources, point, groups, disabled, onChange}:{
  sources:Evidence[]; point:Point; groups:string[][]; disabled:boolean; onChange:(groups:string[][])=>void
}) {
  return <details className="gold-groups" open={sources.length>1}>
    <summary>必要证据组合 · {groups.length} 组</summary>
    <p>各组必须同时覆盖。每组内任选一页。先勾选上方支持来源，再分组。</p>
    {groups.map((group,index) => <fieldset key={index}>
      <legend>必要组 {index+1}（组内任选）</legend>
      {sources.map((source,i) => {
        const id = sourceId(source)
        if (!point.evidence_indices.includes(i) && !group.includes(id)) return null
        return <label key={id}><input type="checkbox" disabled={disabled}
          checked={group.includes(id)}
          onChange={e=>onChange(groups.map((g,j)=>j!==index?g:e.target.checked?[...g,id]:g.filter(key=>key!==id)))}
        />{source.document_name} · PDF {source.page}{source.printed_slide ? ' / 幻灯片 '+source.printed_slide : ''}</label>
      })}
      {!group.length&&<p>空组需要补充来源或移除。</p>}
      <button disabled={disabled} onClick={()=>onChange(groups.filter((_,i)=>i!==index))}>移除此组</button>
    </fieldset>)}
    <button disabled={disabled||!point.evidence_indices.length} onClick={()=>onChange([...groups,[]])}>添加必要组</button>
  </details>
}

const draftKey = 'gold-review-local-drafts-v1'

function readDrafts(): Record<string, Row> {
  try {
    return JSON.parse(localStorage.getItem(draftKey) || '{}') ?? {}
  } catch {
    return {}
  }
}

export function GoldReview({onSource, active}:{onSource:(source:Source)=>void; active:boolean}) {
 const [rows, setRows] = useState<Row[]>([])
 const [drafts, setDrafts] = useState(readDrafts)
 const draftRef = useRef(drafts)
 const [selectedId, setSelectedId] = useState<string>()
 const [queueOpen,setQueueOpen]=useState(false)
 const [compactView,setCompactView]=useState('question')
 const [evidenceTab,setEvidenceTab]=useState('image')
 const [queue, setQueue] = useState('recommended')
 const [category, setCategory] = useState('')
 const [contentFilter, setContentFilter] = useState('')
 const [evidenceFilter, setEvidenceFilter] = useState('')
 const [reviewer, setReviewer] = useState(() => { try { return localStorage.getItem('gold-reviewer') || '' } catch { return '' } })
 const [sourceIndex, setSourceIndex] = useState(0)
 const [sourceChoice, setSourceChoice] = useState('0')
 const [scope, setScope] = useState<ScopeEvidence[]>([])
 const [status, setStatus] = useState('')
 const [error, setError] = useState('')
 const [loaded, setLoaded] = useState(false)
 const [busy, setBusy] = useState(false)
 const locked = useRef(false)
 const [saving, setSaving] = useState<string[]>([])
 const requests = useRef(new Map<string, Promise<Row>>())
 const [saveErrors, setSaveErrors] = useState<Record<string, string>>({})
 const [versions, setVersions] = useState<any[]>([])
 const [plan, setPlan] = useState<any>()
 const [history, setHistory] = useState<Record<string, any[]>>({})
 const [imageFailed, setImageFailed] = useState(false)
 const editor = useRef<HTMLElement>(null)
 const evidencePanel = useRef<HTMLElement>(null)
 const answerable = rows.filter(r => r.category !== 'unanswerable')
 const approved = answerable.filter(r => r.review_status === 'approved' && !drafts[r.id])
 const textEligible = approved.filter(r => r.research?.text_sufficiency === 'sufficient' && r.research.index_support === 'sufficient')
 const textCoverage = new Set(textEligible.map(r => r.research?.content_type))
 const approvedRefusal = rows.filter(r => r.category === 'unanswerable' && r.review_status === 'approved' && !drafts[r.id])
 const coverage = new Set(approved.map(r => r.research?.content_type || r.category))
 const recommended = rows.filter(r => r.recommended)
 const approvedRecommended = approved.filter(r => r.recommended).length
 const filters = {queue, category, content:contentFilter, evidence:evidenceFilter}
 const ordered = rows.filter(r => matchesReview(r, filters))
   .sort((a,b) => (a.recommendation_rank ?? 99) - (b.recommendation_rank ?? 99) || a.id.localeCompare(b.id))
 const saved = selectReview(ordered, selectedId)
 const item = saved && (drafts[saved.id] ?? saved)
 const activeId = item?.id
 const position = ordered.findIndex(r => r.id === activeId)
 const evidence = item?.gold_evidence[sourceIndex] ?? item?.gold_evidence[0]
 const indexedPage = evidence && scope.find(page => sourceId(page) === sourceId(evidence))
 const saveError = activeId && saveErrors[activeId]
 const approvalReason = !reviewer.trim() ? '请先填写审核人' : !item ? '请选择题目'
   : item.category === 'unanswerable' && !item.scope_absence_confirmed ? '请确认 40 页范围无法回答'
   : item.research && !item.research.classification_confirmed ? '请核对研究标签和必要证据后勾选人工确认'
   : item.research && item.gold_evidence.length && (!item.research.image_support || !item.research.index_support || item.research.text_sufficiency === 'pending')
   ? '请分别标记原图、OCR 和实际索引是否充分' : ''
 const freezeReason = !reviewer.trim() ? '请填写审核人' : approved.length < 15 || coverage.size < 3
   ? `至少 15 道获批题和 3 种内容类型，当前 ${approved.length} 题、${coverage.size} 类` : ''
 const textFreezeReason = !reviewer.trim() ? '请填写审核人' : textEligible.length < 15 || textCoverage.size < 3
   ? `文本准入至少 15 题和 3 类，当前 ${textEligible.length} 题、${textCoverage.size} 类` : ''

 useEffect(() => {
   if (!active || loaded) return
   let cancelled = false
   Promise.all([
     api('questions'), api('versions'), api('scope'),
     api('cursor?reviewer='+encodeURIComponent(reviewer)),
   ]).then(([data, frozen, pages, previous]) => {
     if (cancelled) return
     let cursor = previous
     try { cursor = JSON.parse(localStorage.getItem('gold-review-cursor') || 'null') ?? previous } catch {}
     setQueue(['recommended','pending','answerable','reserve','refusal','approved'].includes(cursor.queue) ? cursor.queue : 'recommended')
     setSelectedId(cursor.selected_id || data.items.find((r:Row) => r.recommended && r.review_status === 'pending')?.id)
     setRows(data.items)
     setVersions(frozen)
     setScope(pages)
     setLoaded(true)
   }).catch(e => { if (!cancelled) setError(e.message) })
   return () => { cancelled = true }
 }, [active, loaded])

 useEffect(() => {
   if (loaded && activeId) {
     try { localStorage.setItem('gold-review-cursor', JSON.stringify({selected_id:activeId, queue})) } catch {}
   }
 }, [loaded, activeId, queue])

 useEffect(() => {
   try { localStorage.setItem('gold-reviewer', reviewer) } catch {}
 }, [reviewer])

 useLayoutEffect(() => {
   setSourceIndex(0)
   setSourceChoice('0')
   setImageFailed(false)
   setEvidenceTab('image')
   setCompactView('question')
 }, [activeId, active])

 useLayoutEffect(()=>{
   if (!active || !activeId) return
   const panel=compactView==='evidence'?(window.matchMedia('(max-width:1023px)').matches?evidencePanel.current:null):editor.current
   panel?.scrollIntoView({block:'start'})
 },[activeId,active,compactView])

 function keepDraft(id:string, value?:Row) {
   const next = {...draftRef.current}
   if (value) next[id] = value
   else delete next[id]
   draftRef.current = next
   setDrafts(next)
   try {
     localStorage.setItem(draftKey, JSON.stringify(next))
     return true
   } catch {
     setError('浏览器存储不可用，草稿目前保留在本页。请保存到服务器后再刷新。')
     return false
   }
 }

 function updateSaved(row:Row) {
   setRows(previous => previous.map(r => r.id === row.id ? row : r))
 }

 function saveDraft(id:string):Promise<Row> | undefined {
   const pending = requests.current.get(id)
   if (pending) return pending
   const snapshot = draftRef.current[id]
   if (!snapshot) return
   setSaving(ids => [...ids, id])
   const task = api('questions/'+id+'/draft', {
     revision:snapshot.revision, material_version:snapshot.material_version, content:content(snapshot),
   }).then((result:Row) => {
     updateSaved(result)
     const remaining = reconcileDraft(snapshot, draftRef.current[id], result)
     keepDraft(id, remaining)
     setSaveErrors(previous => ({...previous, [id]:''}))
     setStatus(remaining ? '服务器已保存较早版本，后续改动待同步 '+id : '服务器已保存 '+id)
     return result
   }).catch(e => {
     setSaveErrors(previous => ({...previous, [id]:e.message}))
     throw e
   }).finally(() => {
     requests.current.delete(id)
     setSaving(ids => ids.filter(value => value !== id))
   })
   requests.current.set(id, task)
   return task
 }

 useEffect(() => {
   if (!item || !drafts[item.id] || busy || saving.includes(item.id) || saveError) return
   const timer = setTimeout(() => { void saveDraft(item.id)?.catch(() => {}) }, 750)
   return () => clearTimeout(timer)
 }, [item, busy, saving, saveError])

 function choose(id:string) {
   if (locked.current || !ordered.some(row => row.id === id)) return
   if (activeId && activeId !== id && !saveErrors[activeId]) void saveDraft(activeId)?.catch(() => {})
   setCompactView('question')
   setQueueOpen(false)
   setSelectedId(id)
   setError('')
   setStatus('')
 }

 function move(offset:number) {
   const target = ordered[position + offset]
   if (position >= 0 && target) choose(target.id)
 }

 function changeFilter(setter:(value:string)=>void, value:string) {
   if (locked.current) return
   if (activeId && !saveErrors[activeId]) void saveDraft(activeId)?.catch(() => {})
   setter(value)
   setError('')
   setStatus('')
 }

 async function runAction(action:()=>Promise<void>) {
   if (locked.current) return
   locked.current = true
   setBusy(true)
   setError('')
   try { await action() } catch (e) { setError((e as Error).message) }
   finally { locked.current = false; setBusy(false) }
 }

 async function decide(decision:string) {
   if (!item || !saved || !reviewer.trim() || requests.current.has(item.id)) return
   const snapshot = item
   await runAction(async () => {
     const result:Row = await api('questions/'+snapshot.id+'/decision', {
       revision:snapshot.revision, material_version:snapshot.material_version, content:content(snapshot),
       reviewer:reviewer.trim(), evidence_confirmed:decision==='approve', decision,
     })
     updateSaved(result)
     keepDraft(snapshot.id)
     setSaveErrors(previous => ({...previous, [snapshot.id]:''}))
     const next = [...ordered.slice(position+1), ...ordered.slice(0,position)]
       .find(r => r.review_status === 'pending')
     if (next) setSelectedId(next.id)
     setStatus('服务器已保存裁决 '+result.id)
   })
 }

 async function freeze(kind:string, textOnly=false) {
   await runAction(async () => {
     for (const id of Object.keys(draftRef.current)) {
       while (draftRef.current[id]) await saveDraft(id)
     }
     const result = await api('freeze', {kind, reviewer:reviewer.trim(), text_only:textOnly})
     setVersions(await api('versions'))
     setStatus('已冻结 '+result.count+' 题，版本 '+result.version_hash.slice(0,16))
   })
 }

 async function prepare(version:string) {
   await runAction(async () => setPlan(await api('plan/'+version)))
 }

 function edit(patch:Partial<Row>) {
   if (!item || locked.current) return
   const row = draftRef.current[item.id] ?? item
   if (row.research && !patch.research && Object.keys(patch).some(key => key !== 'review_notes')) {
     patch.research = {...row.research, classification_confirmed:false}
     if (patch.question !== undefined || patch.reference_answer !== undefined || patch.gold_evidence || patch.scoring_points) {
       patch.research = {...patch.research, image_support:null, index_support:null, text_sufficiency:'pending'}
     }
   }
   const persisted = keepDraft(row.id, {
     ...row, ...patch, review_status:'pending', approval_kind:undefined,
     has_unapproved_changes:row.review_status === 'approved' || row.has_unapproved_changes,
   })
   setStatus(persisted ? '本地草稿已保存，等待服务器同步' : '草稿保留在本页')
 }

 function editPoint(index:number, patch:Partial<Point>) {
   if (!item) return
   edit({scoring_points:item.scoring_points.map((p,i) => i === index ? {...p,...patch} : p)})
 }

 function addSource() {
   const next = scope[Number(sourceChoice)]
   if (!item || !next) return
   if (item.gold_evidence.some(e => sourceId(e) === sourceId(next))) {
     setError('此页已在证据中，请编辑现有摘录')
     return
   }
   const {indexed_chunks, index_id, ...page} = next
   edit({gold_evidence:[...item.gold_evidence,page]})
   setSourceIndex(item.gold_evidence.length)
   setImageFailed(false)
 }

 function removeSource() {
   if (!item || !evidence) return
   const removed = item.gold_evidence.indexOf(evidence)
   const remap = (ids:number[]) => ids.filter(i => i !== removed).map(i => i > removed ? i-1 : i)
   const research = item.research && {
     ...item.research, classification_confirmed:false, image_support:null, index_support:null, text_sufficiency:'pending',
     point_evidence_id_groups:Object.fromEntries(Object.entries(stableGroups(item))
       .map(([id, groups]) => [id, groups.map(group => group.filter(key => key !== sourceId(evidence)))])),
     reasoning_steps:item.research.reasoning_steps.map(step => ({...step, evidence_indices:remap(step.evidence_indices)})),
   }
   edit({
     research, gold_evidence:item.gold_evidence.filter(e => e !== evidence),
     scoring_points:item.scoring_points.map(p => ({...p,evidence_indices:remap(p.evidence_indices)})),
   })
   setSourceIndex(0)
   setImageFailed(false)
 }

 function applyEvidenceOption(option:EvidenceOption) {
   if (!item?.research) return
   const evidenceIds=new Set(option.groups.flat())
   const evidenceIndices=item.gold_evidence.flatMap((source,index)=>evidenceIds.has(sourceId(source))?[index]:[])
   if (evidenceIndices.length!==evidenceIds.size || !item.scoring_points.some(point=>point.id===option.point_id)) {
     setError('建议对应的得分点或证据页已修改，请手动核对。')
     return
   }
   edit({
     scoring_points:item.scoring_points.map(point=>point.id===option.point_id?{...point,text:option.point_text,evidence_indices:evidenceIndices}:point),
     research:{...item.research,classification_confirmed:false,point_evidence_id_groups:{...stableGroups(item),[option.point_id]:option.groups}},
   })
 }

 function openSource() {
   if (!evidence) return
   onSource({
     document_id:evidence.document_id, page_start:evidence.page, page_end:evidence.page,
     name:evidence.document_name || evidence.document_id, printed_slide:evidence.printed_slide, title:'人工审核证据', text:evidence.quote,
     url:evidence.url || `/api/documents/${evidence.document_id}/file#page=${evidence.page}`,
   })
 }

 async function loadHistory(row:Row) {
   try {
     const records = await api('questions/'+row.id+'/history')
     setHistory(previous => ({...previous, [row.id+':'+row.revision]:records}))
   } catch (e) { setError((e as Error).message) }
 }

 if (!loaded) return active ? <div className="quality-loading"><LoaderCircle className="spin"/>正在读取审核材料{error&&<p role="alert">{error}</p>}</div> : null
 return <section className="content-page gold-page"><div className="gold-heading"><div><span className="eyebrow">GOLD DATASET REVIEW</span><h1>金标准审核</h1><p>核对答案与原始证据，逐题建立正式评测集。</p></div><label>审核人<input aria-label="金标准审核人" value={reviewer} onChange={e=>setReviewer(e.target.value)} placeholder="填一次，自动记住"/></label></div>
 <div className="gold-progress"><div><strong>{approved.length}<small> / 至少15道可答题</small></strong><progress value={approvedRecommended} max={recommended.length}/><span>推荐队列 {approvedRecommended}/{recommended.length} · 已批准内容类型 {coverage.size}/{Object.keys(contentTypes).length} · 拒答单列 {approvedRefusal.length}题</span></div><div className="gold-top-actions"><a href="/api/stage6/export/all">导出审核进度</a><details className="gold-freeze"><summary>题集冻结与版本</summary><p>{freezeReason||'可冻结获批可答题。冻结后保存独立版本和内容哈希。'}</p><div><button disabled={busy||!!freezeReason} title={freezeReason} onClick={()=>freeze('answerable')}>冻结全部获批可答题</button><button disabled={busy||!!textFreezeReason} title={textFreezeReason} onClick={()=>freeze('answerable',true)}>冻结文本主评测子集（{textEligible.length}）</button><button disabled={busy||!approvedRefusal.length||!reviewer.trim()} title={!reviewer.trim()?'请填写审核人':!approvedRefusal.length?'暂无获批拒答题':''} onClick={()=>freeze('refusal')}>冻结拒答集</button></div></details></div></div>
 <div className="gold-filters"><select aria-label="审核队列" value={queue} disabled={busy} onChange={e=>changeFilter(setQueue,e.target.value)}><option value="recommended">推荐18题</option><option value="pending">待审可答题</option><option value="answerable">全部24道可答题</option><option value="reserve">6道备选题</option><option value="refusal">2道拒答题（单独）</option><option value="approved">已批准，可复查</option></select><select aria-label="题目类别筛选" value={category} disabled={busy} onChange={e=>changeFilter(setCategory,e.target.value)}><option value="">全部类别</option>{Object.entries(categories).map(([key,name])=><option key={key} value={key}>{name}</option>)}</select><select aria-label="内容类型筛选" value={contentFilter} disabled={busy} onChange={e=>changeFilter(setContentFilter,e.target.value)}><option value="">全部内容类型</option>{Object.entries(contentTypes).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select><select aria-label="证据类型筛选" value={evidenceFilter} disabled={busy} onChange={e=>changeFilter(setEvidenceFilter,e.target.value)}><option value="">全部证据类型</option>{Object.entries(evidenceTypes).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select><span className="gold-save" role="status">{status||'改动先保存在浏览器，再同步服务器'}</span></div>
 {error&&<div className="quality-error" role="alert">{error}</div>}
 {saveError&&<div className="quality-error" role="alert">服务器保存失败。草稿保留在浏览器。{saveError}
   <button onClick={()=>{void saveDraft(activeId!)?.catch(()=>{})}}>重试同步</button>
   <button onClick={()=>{const link=document.createElement('a');const url=URL.createObjectURL(new Blob([JSON.stringify(content(item!),null,2)],{type:'application/json'}));link.href=url;link.download=activeId+'-draft.json';link.click();URL.revokeObjectURL(url)}}>下载本地草稿</button>
 </div>}
 {Object.keys(drafts).length>0&&<p className="gold-save">待同步草稿 {Object.keys(drafts).length} 份。返回对应题目可继续编辑。</p>}
 {!reviewer.trim()&&<p className="gold-save">填写审核人后可提交人工裁决。可答集冻结需至少 15 道获批题并覆盖 3 种内容类型。文本主评测还需逐题确认 OCR 和实际索引充分。</p>}
 <div className="review-mobile-toolbar">
   <button aria-expanded={queueOpen} onClick={()=>setQueueOpen(value=>!value)}>题目队列 · {ordered.length} 题</button>
   {item&&<div className="segmented-control"><button aria-pressed={compactView==='question'} onClick={()=>setCompactView('question')}>题目与评分点</button><button aria-pressed={compactView==='evidence'} onClick={()=>setCompactView('evidence')}>课件证据</button></div>}
 </div>
 <div className={'gold-grid '+(queueOpen?'queue-open ':'')+'view-'+compactView}><aside className="gold-queue" aria-label="待审核题目">{ordered.map(row=><button disabled={busy} key={row.id} className={item?.id===row.id?'selected':''} onClick={()=>choose(row.id)}><span>{row.recommendation_rank?String(row.recommendation_rank).padStart(2,'0'):row.id.slice(-3)} · {categories[row.category]}<i className={row.review_status}>{statuses[row.review_status]}</i></span><strong>{row.question}</strong></button>)}</aside>
 {!item&&<div className="gold-empty"><p role="status">此筛选下没有题目。请调整筛选条件。</p><button onClick={()=>{setQueue('recommended');setCategory('');setContentFilter('');setEvidenceFilter('')}}>清除筛选</button></div>}
 {item&&<><article key={item.id} className="gold-editor" ref={editor}>{item.research_audit&&<details className="gold-checks"><summary>自动核查{item.research_audit.automatic_check==='passed'?'已完成':'需复核'} · 查看候选建议</summary>{item.research_audit.findings.map((note,i)=><p key={i}>{note}</p>)}</details>}<div className="gold-item-top"><span>{item.id} · {categories[item.category]}</span><StatusBadge tone={item.review_status==='approved'?'success':item.review_status==='rejected'?'danger':item.has_unapproved_changes?'warning':'neutral'}>{item.has_unapproved_changes?'修改待重审':item.approval_kind==='human_modified_approved'?'人工修改后批准':statuses[item.review_status]}</StatusBadge></div><EditableText label="完整题干" value={item.question} onChange={question=>edit({question})} disabled={busy}/><div className="gold-meta"><select aria-label="旧版兼容类别" value={item.category} disabled={busy||item.category==='unanswerable'} onChange={e=>edit({category:e.target.value})}>{Object.entries(categories).filter(([key])=>item.category==='unanswerable'?key==='unanswerable':key!=='unanswerable').map(([key,name])=><option key={key} value={key}>{name}</option>)}</select><select aria-label="题目难度" value={item.difficulty} disabled={busy} onChange={e=>edit({difficulty:e.target.value})}><option value="easy">基础</option><option value="medium">中等</option><option value="hard">较难</option></select></div><EditableText label="参考答案草稿" value={item.reference_answer} onChange={reference_answer=>edit({reference_answer})} disabled={busy} multiline/>
 <div className="gold-points-title"><h2>评分点与必要证据</h2><span>总分 {item.scoring_points.reduce((n,p)=>n+p.weight,0)}</span></div>{item.scoring_points.map((point,index)=><div className="gold-point" key={point.id}><div><span>{index+1}</span><textarea aria-label={'得分点'+(index+1)} value={point.text} disabled={busy} onChange={e=>editPoint(index,{text:e.target.value})}/><input aria-label={'得分点'+(index+1)+'权重'} type="number" min={1} max={10} value={point.weight} disabled={busy} onChange={e=>editPoint(index,{weight:Math.max(1,Math.min(10,Number(e.target.value)||1))})}/><button aria-label={'移除得分点'+(index+1)} disabled={busy} onClick={()=>edit({scoring_points:item.scoring_points.filter((_,i)=>i!==index),research:item.research&&{...item.research,classification_confirmed:false,point_evidence_id_groups:Object.fromEntries(Object.entries(stableGroups(item)).filter(([id])=>id!==point.id))}})}><X size={14}/></button></div>{!!item.gold_evidence.length&&<details className="point-support"><summary>编辑支持来源 · {point.evidence_indices.length} 页</summary><section>{item.gold_evidence.map((source,i)=><label key={i}><input type="checkbox" checked={point.evidence_indices.includes(i)} disabled={busy} onChange={e=>editPoint(index,{evidence_indices:e.target.checked?[...point.evidence_indices,i]:point.evidence_indices.filter(n=>n!==i)})}/>{source.document_name} · PDF {source.page}{source.printed_slide?' / 幻灯片 '+source.printed_slide:''}</label>)}</section></details>}
 {item.research&&item.gold_evidence.length>0&&<EvidenceGroups
   sources={item.gold_evidence}
   point={point}
   groups={stableGroups(item)[point.id] || []}
   disabled={busy}
   onChange={groups=>edit({research:{...item.research!,classification_confirmed:false,point_evidence_id_groups:{...stableGroups(item),[point.id]:groups}}})}
 />}
 {point.evidence_indices.length>0&&<div className="point-source-links" aria-label={'得分点'+(index+1)+'证据跳转'}>{point.evidence_indices.map(i=>item.gold_evidence[i]&&<button key={i} disabled={busy} onClick={()=>{setSourceIndex(i);setImageFailed(false);setEvidenceTab('image');setCompactView('evidence')}}>查看 {item.gold_evidence[i].document_name?.match(/^lec\d+/)?.[0]} · PDF {item.gold_evidence[i].page}</button>)}</div>}
 </div>)}<button className="gold-add" disabled={busy} onClick={()=>edit({scoring_points:[...item.scoring_points,{id:'p-'+Date.now(),text:'',weight:1,evidence_indices:item.gold_evidence.length?[0]:[]}]})}><Plus size={14}/>添加得分点</button>
 {item.research&&<details className="gold-label-details"><summary>研究标签与开发记录 · {item.research.classification_confirmed?'已确认':'待确认'}</summary><ResearchLabels value={item.research} sources={item.gold_evidence} disabled={busy} onChange={research=>edit({research:research.classification_confirmed?{...research,point_evidence_id_groups:stableGroups(item)}:research})}/></details>}
 {item.suggestion&&<div className="gold-content-check"><strong>待人工确认的逐题建议</strong><p>{item.suggestion.note}</p>{item.suggestion.point_groups&&item.research&&<button disabled={busy} onClick={()=>edit({research:{...item.research!,classification_confirmed:false,point_evidence_id_groups:{...stableGroups(item),...item.suggestion!.point_groups}}})}>将建议分组载入草稿</button>}{item.suggestion.options?.map(option=><button key={option.label} disabled={busy} onClick={()=>applyEvidenceOption(option)}>{option.label}</button>)}</div>}
 <details className="gold-checks"><summary>检查意见与推荐理由</summary><p>{item.recommendation_reason}</p>{item.review_checks.map((c,i)=><p key={i}>{c.finding}</p>)}</details><label>审核备注（可选）<textarea aria-label="金标准审核备注" value={item.review_notes} disabled={busy} onChange={e=>edit({review_notes:e.target.value})}/></label>{item.category==='unanswerable'&&<label className="gold-refusal-check"><input type="checkbox" checked={!!item.scope_absence_confirmed} disabled={busy} onChange={e=>edit({scope_absence_confirmed:e.target.checked})}/>已确认当前40页不足以回答，且不会混入可答题准确率</label>}
 <details onToggle={e=>{if(e.currentTarget.open)void loadHistory(item)}}><summary>修改与审核历史 · 当前版本{item.revision}</summary>{(history[item.id+':'+item.revision]||[]).map(h=><p className="gold-history" key={h.revision}>v{h.revision} · {h.kind==='draft'?'保存草稿':h.decision==='approve'?'明确批准':h.decision==='reject'?'拒绝':h.decision==='verify'?'需进一步核验':'转待审'} · {h.reviewer||'草稿'} · {new Date(h.at).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'})}</p>)}</details>
</article>
 <aside ref={evidencePanel} key={item.id+'-source'} className="gold-evidence"><div className="gold-evidence-heading"><FileText size={17}/><strong>原始课件证据</strong><span>{item.requires_image?'图示/公式请核对原图':'核对原图、OCR 与索引'}</span></div>{item.gold_evidence.length?<><div className="gold-source-tabs">{item.gold_evidence.map((e,i)=><button key={i} className={sourceIndex===i?'active':''} onClick={()=>{setSourceIndex(i);setImageFailed(false);setEvidenceTab('image')}}>{e.document_name?.match(/^lec\d+/)?.[0]||'证据'+(i+1)} · PDF {e.page}</button>)}</div>{evidence&&<><h3>{evidence.document_name}</h3><p>PDF物理第 {evidence.page} 页{evidence.printed_slide&&evidence.printed_slide!==evidence.page?` / 幻灯片 ${evidence.printed_slide}`:''}</p><div className="segmented-control evidence-tabs" aria-label="证据内容视图">{[['image','课件原页'],['ocr','OCR 摘录'],['index','实际索引']].map(([key,label])=><button key={key} aria-pressed={evidenceTab===key} onClick={()=>setEvidenceTab(key)}>{label}</button>)}</div>
 {evidenceTab==='image'&&<><button className="gold-page-image" aria-label="放大当前原始课件页" onClick={openSource}>{imageFailed?<span>原页预览加载失败，请使用下方PDF入口核对。</span>:<img src={evidence.image_url||`/api/documents/${evidence.document_id}/pages/${evidence.page}/image`} onError={()=>setImageFailed(true)} alt={`${evidence.document_name} PDF物理第${evidence.page}页`}/>}</button><div className="gold-evidence-links"><button onClick={openSource}>放大原页</button><a href={evidence.url} target="_blank" rel="noreferrer">打开原始PDF</a></div></>}
 {evidenceTab==='ocr'&&<section className="evidence-text-tab"><h4>原始 OCR</h4><pre>{indexedPage?.quote||'此页原始 OCR 暂不可用。'}</pre><h4>审核引用摘录</h4><textarea aria-label="金标准原文证据" value={evidence.quote} disabled={busy} onChange={e=>edit({gold_evidence:item.gold_evidence.map((source,i)=>i===sourceIndex?{...source,quote:e.target.value}:source)})}/></section>}
 {evidenceTab==='index'&&<section className="evidence-text-tab"><h4>实际索引片段</h4><small>{indexedPage?.index_id||'未记录'}</small>
   {indexedPage?.indexed_chunks.length?indexedPage.indexed_chunks.map(chunk=><div key={chunk.chunk_id}><code>{chunk.chunk_id}</code><pre className="gold-index-text">{chunk.text}</pre></div>):<p>该页没有可核验的索引片段。</p>}
 </section>}</>}</>:<p className="gold-no-evidence">此为拒答候选，没有伪造的来源页。请检查完整范围后确认是否确实证据不足。</p>}{item.category!=='unanswerable'&&<details className="gold-source-edit"><summary>修改证据来源（限当前40页）</summary><select aria-label="选择补充证据页" value={sourceChoice} onChange={e=>setSourceChoice(e.target.value)}>{scope.map((e,i)=><option key={i} value={i}>{e.document_name} / PDF {e.page}</option>)}</select><div><button disabled={busy||item.gold_evidence.length>=30} onClick={addSource}>添加此页证据</button><button disabled={busy||!item.gold_evidence.length} onClick={removeSource}>移除当前证据页</button></div><p>新增页后，请勾选它支持的得分点；摘录须保留在实际索引块中。</p></details>}</aside>
 <footer className="gold-actions"><p>点击批准表示你已核对答案、得分点和课件证据。修改已批准内容会转为待重审。</p>{approvalReason&&<p>{approvalReason}</p>}<div><button disabled={busy||saving.includes(item.id)||!reviewer.trim()} onClick={()=>decide('verify')}>需进一步核验</button><button disabled={busy||saving.includes(item.id)||!reviewer.trim()} onClick={()=>decide('reject')}>拒绝并下一题</button><button disabled={busy||saving.includes(item.id)||!drafts[item.id]} onClick={()=>{void saveDraft(item.id)?.catch(()=>{})}}><Save size={15}/>保存到服务器</button><button className="primary" disabled={busy||saving.includes(item.id)||!!approvalReason} title={approvalReason} onClick={()=>decide('approve')}>{busy?<LoaderCircle className="spin" size={16}/>:<Check size={16}/>}批准并下一题</button></div><nav><button disabled={busy||position<=0} onClick={()=>move(-1)}><ChevronLeft size={14}/>上一题</button><button disabled={busy||position>=ordered.length-1} onClick={()=>move(1)}>下一题<ChevronRight size={14}/></button>{item.review_status==='approved'&&<button disabled={busy||saving.includes(item.id)||!reviewer.trim()} onClick={()=>decide('pending')}>撤回批准，转待审</button>}</nav></footer></>}
 </div>
 {!!versions.length&&<section className="gold-versions"><h2>已冻结数据集</h2>{versions.map(v=><article key={v.version_hash}><strong>{v.kind==='answerable'?'可答金标准':'独立拒答集'} · {v.count}题</strong><code>{v.version_hash}</code><div><a href={`/api/stage6/frozen/${v.version_hash}/${v.data_file}`}>下载冻结JSONL</a><a href={`/api/stage6/frozen/${v.version_hash}/manifest.json`}>版本与SHA256</a><button disabled={busy} onClick={()=>prepare(v.version_hash)}>生成实验计划（不调用模型）</button></div></article>)}</section>}
 {plan?.protocol==='course-evaluation-v2'&&<section className="gold-plan"><h2>八组受控实验计划 · 待新预算批准</h2><p>{plan.campaign.questions}题 × {plan.campaign.methods.length}方法 × {plan.campaign.repeats}次 = {plan.campaign.planned_tasks}个任务。预计DeepSeek {plan.campaign.expected_llm_requests_without_retries}次（不含重试），BGE请求上界估计 {plan.campaign.embedding_request_upper_estimate_without_retries}次。</p><p>DeepSeek硬上限 {plan.campaign.llm_caps.requests}次 / {plan.campaign.llm_caps.input_tokens}输入 / {plan.campaign.llm_caps.output_tokens}输出Token / US${plan.campaign.llm_caps.cost}。采用历史配置价估算，执行前须重新核价。</p><code>{plan.campaign.plan_hash}</code><p>同一生成Prompt，保留官方检索与额外关键词调用。独立预算 {plan.campaign.llm_budget_id}。只生成提案，不发模型请求。</p></section>}{plan&&!plan.protocol&&<section className="gold-plan"><h2>实验计划 · 等待新预算批准</h2><p>冻结{plan.approved_questions}题 × {plan.campaign.modes.length}模式 × {plan.campaign.repeats}次 = {plan.queries}次问答。预计DeepSeek {plan.expected_llm_requests}次，费用约US${plan.estimated_usd_no_cache.join('–')}。</p><p>硬上限：{plan.campaign.llm_caps.requests}请求，{plan.campaign.llm_caps.input_tokens}输入 / {plan.campaign.llm_caps.output_tokens}输出Token，US${plan.campaign.llm_caps.cost}。独立预算ID {plan.campaign.llm_budget_id}，已用{plan.persistent_llm_usage.requests}次。</p><code>计划哈希：{plan.campaign.plan_hash}</code><p>此操作仅生成计划，没有启动模型调用。</p></section>}
 </section>
}
