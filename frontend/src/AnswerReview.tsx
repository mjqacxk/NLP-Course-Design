import {useEffect, useRef, useState} from 'react'
import {Check, ChevronLeft, ChevronRight, FileText, LoaderCircle, Save} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import './answer-review.css'
import {RaterAgreement} from './RaterAgreement'

type Source = {document_id:string; page_start:number; page_end:number; name:string; title:string; text:string; url:string; image_url?:string}
type Point = {id:string; text:string; weight:number}
type Grade = 'correct'|'partial'|'incorrect'
type Scores = {claims?:{text:string;support:string;source_indices:number[];citation_supported:boolean|null}[];retrieval_sufficiency?:string|null;refusal_correct?:boolean|null;points:Record<string,Grade|null>; evidence_support:string|null; citation_grade:string|null; error_tags:string[]; notes:string}
type Answer = {scorable:boolean;execution_status:string;failure_reason:string;id:string; label:string; text:string; citations:Source[]; revision:number; status:string; scores:Scores; answer_sha256:string; rubric_score:number|null; mode?:string}
type Group = {id:string; question_id:string; repeat:number; question:string; reference_answer:string; question_type:string; scoring_points:Point[]; gold_sources:Source[]; answers:Answer[]}
type Study = {id:string; reviewer:string; kind:string; created_at:string; revealed_at:string|null; groups:Group[]; cursor:{answer_id?:string}; progress:{submitted:number; total:number; planned:number; not_scorable:number}; summary:any}
type Session = {id:string; kind:string; created_at:string; revealed_at:string|null}
type Run = {id:string; ready:boolean; kind?:string; questions?:number; method_count?:number; total_answers?:number; successful?:number; message:string}
const grades:Record<Grade,string> = {correct:'正确', partial:'部分正确', incorrect:'错误'}
const values:Record<Grade,number> = {correct:1, partial:0.5, incorrect:0}
const errors:Record<string,string> = {retrieval_missing:'检索遗漏',alias:'实体别名',relation:'关系错误',ocr:'OCR缺失',generation:'生成错误',diagram_missing:'图示知识缺失',chunk_break:'分块断裂',entity_missing:'实体遗漏',relation_direction:'关系方向',retrieval_noise:'检索噪声',context_truncation:'上下文截断',citation_error:'引用错误',api_failure:'API失败',other:'其他'}
const ratio = (n:number|null|undefined)=>n==null?'未判断':(n*100).toFixed(1)+'%'
async function api(path:string, body?:unknown) {
  const response = await fetch('/api/answer-review/'+path, {cache:'no-store', ...(body?{method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}:{})})
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'请检查评分字段')
  return data
}

export function AnswerReview({onSource,active}:{onSource:(s:Source)=>void;active:boolean}) {
  const [reviewer,setReviewer] = useState(()=>localStorage.getItem('answer-reviewer')||localStorage.getItem('gold-reviewer')||'')
  const [runs,setRuns] = useState<Run[]>([]), [sessions,setSessions] = useState<Session[]>([]), [study,setStudy] = useState<Study>()
  const [selected,setSelected] = useState(''), [scores,setScores] = useState<Scores>(), [runId,setRunId] = useState('')
  const [busy,setBusy] = useState(false), [notice,setNotice] = useState(''), [error,setError] = useState('')
  const [sourceIndex,setSourceIndex] = useState(0)
  const studyRef = useRef<Study|undefined>(undefined), currentRef = useRef<{id:string;scores:Scores}|undefined>(undefined)
  const saved = useRef(new Map<string,Answer>()), chain = useRef<Promise<any>>(Promise.resolve()), timer = useRef<ReturnType<typeof setTimeout>|undefined>(undefined)
  const all = study?.groups.flatMap(g=>g.answers)||[]
  const group = study?.groups.find(g=>g.answers.some(a=>a.id===selected))
  const answer = group?.answers.find(a=>a.id===selected)
  const locked = !!study?.revealed_at
  const totalPoints = group?.scoring_points.reduce((n,p)=>n+p.weight,0)||0
  const earned = group?.scoring_points.reduce((n,p)=>n+p.weight*(values[scores?.points[p.id] as Grade]??0),0)||0
  const answered = group?.scoring_points.filter(p=>scores?.points[p.id]).length||0

  function install(value:Study) {
    studyRef.current=value; setStudy(value)
    saved.current=new Map(value.groups.flatMap(g=>g.answers).map(a=>[a.id,a]))
    const candidates=value.groups.flatMap(g=>g.answers)
    const first=candidates.find(a=>a.id===value.cursor.answer_id)||candidates.find(a=>a.scorable&&a.status!=='submitted')||candidates[0]
    if(first) selectLocal(first)
    localStorage.setItem('answer-review-session',value.id)
  }
  function selectLocal(a:Answer) {
    setSelected(a.id); setScores(a.scores); currentRef.current={id:a.id,scores:a.scores}; setSourceIndex(0)
  }
  async function refresh() {
    const [r,s]=await Promise.all([api('runs'), api('sessions?reviewer='+encodeURIComponent(reviewer))])
    setRuns(r); setSessions(s)
    if(!runId&&r.some((x:Run)=>x.ready))setRunId(r.find((x:Run)=>x.ready).id)
  }
  useEffect(()=>{refresh().catch(e=>setError(e.message))},[reviewer])
  useEffect(()=>{localStorage.setItem('answer-reviewer',reviewer)},[reviewer])
  useEffect(()=>{if(active&&!reviewer.trim()&&!study)setReviewer(localStorage.getItem('gold-reviewer')||'')},[active])
  useEffect(()=>{
    const id=localStorage.getItem('answer-review-session')
    if(id&&reviewer.trim())api('sessions/'+id+'?reviewer='+encodeURIComponent(reviewer)).then(install).catch(()=>{})
  },[])

  function saveSnapshot(id:string, value:Scores, action:'draft'|'submit'='draft') {
    const task=chain.current.catch(()=>undefined).then(async()=>{
      const s=studyRef.current, a=saved.current.get(id)
      if(!s||!a||s.revealed_at)return
      if(action==='draft'&&JSON.stringify(a.scores)===JSON.stringify(value))return
      setNotice(action==='submit'?'正在提交评分…':'正在保存草稿…')
      const result=await api('sessions/'+s.id+'/answers/'+id,{reviewer:s.reviewer,revision:a.revision,answer_sha256:a.answer_sha256,action,scores:value})
      const q=s.groups.find(g=>g.answers.some(x=>x.id===id))!
      const complete=q.scoring_points.every(p=>value.points[p.id])
      const score=complete?q.scoring_points.reduce((n,p)=>n+p.weight*values[value.points[p.id] as Grade],0)/q.scoring_points.reduce((n,p)=>n+p.weight,0):null
      const updated={...a,...result,scores:value,rubric_score:score}
      saved.current.set(id,updated)
      const next={...studyRef.current!,groups:studyRef.current!.groups.map(g=>({...g,answers:g.answers.map(x=>x.id===id?updated:x)}))}
      next.progress={...next.progress,total:next.progress.total,submitted:next.groups.flatMap(g=>g.answers).filter(x=>x.status==='submitted').length}
      studyRef.current=next; setStudy(next)
      setNotice(action==='submit'?'评分已提交':'草稿已自动保存')
    })
    chain.current=task; return task
  }
  async function flush() {
    if(timer.current)clearTimeout(timer.current)
    const c=currentRef.current
    if(c)await saveSnapshot(c.id,c.scores)
    await chain.current
  }
  function edit(patch:Partial<Scores>) {
    if(!scores||!answer||locked||!answer.scorable)return
    const next={...scores,...patch}; setScores(next); currentRef.current={id:answer.id,scores:next}
    if(timer.current)clearTimeout(timer.current)
    setNotice('有修改，等待自动保存…')
    timer.current=setTimeout(()=>saveSnapshot(answer.id,next).catch(e=>setError(e.message)),700)
  }
  async function choose(a:Answer) {
    if(busy)return
    try{await flush();selectLocal(saved.current.get(a.id)||a)}catch(e){setError((e as Error).message)}
  }
  useEffect(()=>{
    if(study&&group&&answer)api('sessions/'+study.id+'/cursor',{reviewer:study.reviewer,question_id:group.question_id,answer_id:answer.id}).catch(()=>{})
  },[study?.id,selected])
  async function start(kind:string) {
    setBusy(true); setError('')
    try{await flush();install(await api('sessions',{reviewer:reviewer.trim(),kind,run_id:kind==='formal'?runId:''}));await refresh();setNotice(kind==='practice'?'离线练习已开启；不会产生正式分数':'盲审会话已建立，答案顺序已随机固定')}
    catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  async function resume(id:string) {
    setBusy(true);setError('')
    try{await flush();install(await api('sessions/'+id+'?reviewer='+encodeURIComponent(reviewer)))}catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  async function submit() {
    if(!answer||!scores||!answer.scorable)return
    setBusy(true);setError('')
    try{
      await flush();await saveSnapshot(answer.id,scores,'submit')
      const list=studyRef.current!.groups.flatMap(g=>g.answers), index=list.findIndex(a=>a.id===answer.id)
      const next=[...list.slice(index+1),...list.slice(0,index)].find(a=>a.scorable&&a.status!=='submitted')
      if(next)selectLocal(next);else setNotice('全部评分已提交，可点击完成并揭示模式')
    }catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  async function reveal() {
    if(!study)return
    setBusy(true);setError('')
    try{await flush();install(await api('sessions/'+study.id+'/reveal',{reviewer:study.reviewer}));await refresh();setNotice('模式已揭示，评分已锁定，可导出结果')}
    catch(e){setError((e as Error).message)}finally{setBusy(false)}
  }
  const displayedAnswer=answer?.text.replace(/\[SOURCE\s+document=([^\s\]]+)\s+pages=(\d+)-(\d+)[^\]]*\]/g,(original,id,start,end)=>{const s=answer.citations.find(s=>s.document_id===id&&s.page_start===Number(start)&&s.page_end===Number(end));return s?'[PDF '+start+']('+s.url+')':original})||''
  function resource(mode:string,field:string) {
    if(study?.kind==='practice')return '不适用'
    const m=study?.summary?.observed_resources?.[mode]
    const value=field==='cost'?m?.total_estimated_cost_by_currency?.USD:m?.elapsed_s
    return typeof value==='number'?value.toFixed(field==='cost'?6:2):'未记录'
  }
  const exportUrl=(kind:string)=>`/api/answer-review/sessions/${study!.id}/export/${kind}?reviewer=${encodeURIComponent(study!.reviewer)}`
  return <section className="content-page blind-page">
    <div className="blind-heading"><div><span className="eyebrow">BLIND ANSWER REVIEW</span><h1>先评分，再看模式。</h1><p>正确1分 · 部分正确0.5分 · 错误0分，按金标准权重计算。</p></div><label>评分人<input aria-label="盲审评分人" value={reviewer} disabled={busy||!!study} placeholder="填写后可保存与恢复" onChange={e=>setReviewer(e.target.value)}/></label></div>
    <div className="blind-start">
      <select aria-label="选择正式实验" value={runId} disabled={busy} onChange={e=>setRunId(e.target.value)}><option value="">{runs.length?'选择正式实验':'尚无正式实验'}</option>{runs.map(r=><option key={r.id} value={r.id} disabled={!r.ready}>{r.id} · {r.kind==='refusal'?'独立拒答':'可答题'} · {r.method_count??'—'} 种方法 · {r.successful??0}/{r.total_answers??'—'} · {r.message}</option>)}</select>
      <button disabled={busy||!reviewer.trim()||!runs.some(r=>r.id===runId&&r.ready)} onClick={()=>start('formal')}>开始正式盲审</button>
      <button disabled={busy||!reviewer.trim()} onClick={()=>start('practice')}>离线练习（5个示例回答）</button>
      <button disabled={busy} onClick={()=>refresh().catch(e=>setError(e.message))}>刷新结果</button>
    </div>
    {!!sessions.length&&<div className="blind-resume"><span>恢复会话</span><select aria-label="恢复盲审会话" value={study?.id||''} disabled={busy} onChange={e=>{if(e.target.value)resume(e.target.value)}}><option value="">选择已有会话</option>{sessions.map(s=><option key={s.id} value={s.id}>{s.kind==='practice'?'离线练习':'正式盲审'} · {new Date(s.created_at).toLocaleString('zh-CN')} · {s.revealed_at?'已揭示，评分锁定':'可继续评分'}</option>)}</select>{study&&<button disabled={busy} onClick={async()=>{try{await flush();studyRef.current=undefined;currentRef.current=undefined;setStudy(undefined);setSelected('');setScores(undefined);localStorage.removeItem('answer-review-session')}catch(e){setError((e as Error).message)}}}>切换评分人</button>}</div>}
    {error&&<div className="quality-error" role="alert">{error}</div>}
    {!study?<div className="blind-empty"><FileText size={30}/><h2>金标准 → 获批实验 → 匿名评分</h2><p>先在<a href="#review">金标准审核</a>批准至少15道可答题，冻结后生成实验计划。每次运行按实验清单载入匿名回答。</p><p>现在可填写评分人，使用离线练习检查逐点评分、断点恢复与导出。</p></div>:<>
      <div className={'blind-banner '+(study.kind==='practice'?'practice':'formal')}><strong>{study.kind==='practice'?'离线练习 · 合成示例，非课程数据和正式结果':group?.question_type==='unanswerable'?'正式拒答集盲审 · 与可答准确率分开':'正式可答题盲审'}</strong><span>{locked?'模式已揭示，评分锁定':'方法、延迟、Token 和费用隐藏。每题匿名顺序可恢复。'}</span></div>
      <div className="blind-progress"><strong>已提交 {study.progress.submitted}/{study.progress.total} 可评分回答 · 计划{study.progress.planned} · 失败/未完成{study.progress.not_scorable}</strong><progress value={study.progress.submitted} max={study.progress.total}/><span role="status">{notice}</span><a href={exportUrl('blind')}>导出当前进度</a><a href={exportUrl('history')}>评分历史</a><button disabled={busy||locked||study.progress.submitted!==study.progress.total} onClick={reveal}>完成并揭示模式（锁定评分）</button></div>
      {group&&answer&&scores&&<div className="blind-grid"><aside className="blind-queue">{study.groups.map((g,i)=><button disabled={busy} key={g.id} className={g.id===group.id?'selected':''} onClick={()=>choose(g.answers.find(a=>a.scorable&&a.status!=='submitted')||g.answers[0])}><small>{i+1} · {g.question_type==='unanswerable'?'拒答':'可答'} · {g.answers.filter(a=>a.status==='submitted').length}/{g.answers.filter(a=>a.scorable).length} 可评分 · 计划{g.answers.length}</small><strong>{g.question}</strong>{g.repeat>0&&<small>独立重复 {g.repeat+1}</small>}</button>)}</aside>
        <article className="blind-answer"><h2>{group.question}</h2><div className="blind-tabs">{group.answers.map(a=><button disabled={busy} className={a.id===answer.id?'selected':''} key={a.id} onClick={()=>choose(a)}>答案{a.label}{a.status==='submitted'&&<Check size={13}/>} {locked&&<small>{a.mode}</small>}</button>)}</div>
          {!answer.scorable&&<div className="quality-error">任务状态：{answer.execution_status}；{answer.failure_reason}。保留在完成率分母，不填答案分数。</div>}<div className="blind-markdown"><ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{a:({href,children})=>{const s=answer.citations.find(s=>s.url===href);return s?<button className="inline-source" onClick={()=>onSource(s)}>{children}</button>:<a href={href} target="_blank" rel="noreferrer">{children}</a>}}}>{displayedAnswer}</ReactMarkdown></div>
          <div className="blind-citations"><span>模型实际收到的检索证据；正文引用请逐条核对</span>{answer.citations.length?answer.citations.map((s,i)=><button key={i} onClick={()=>onSource(s)}>{s.name} · PDF物理{s.page_start}{s.page_end!==s.page_start?`–${s.page_end}`:''}页</button>):<p>此回答没有可核验的引用。</p>}{answer.citations.map((source,i)=><details key={i}><summary>证据{i} · 实际Chunk文本</summary><pre style={{whiteSpace:'pre-wrap',fontSize:11}}>{source.text}</pre></details>)}</div>
          <div className="blind-rubric-heading"><h3>按必要得分点评分</h3><span>{earned.toFixed(1)}/{totalPoints}分 · 已判断{answered}/{group.scoring_points.length}点</span><button disabled={busy||locked||!answer.scorable} onClick={()=>edit({points:Object.fromEntries(group.scoring_points.map(p=>[p.id,'correct']))})}>本答各得分点均正确</button></div>
          {group.scoring_points.map((p,i)=><div className="blind-point" key={p.id}><p>{i+1}. {p.text}<small>权重 {p.weight}</small></p><div role="group" aria-label={'得分点'+(i+1)}>{(Object.entries(grades) as [Grade,string][]).map(([value,label])=><button disabled={busy||locked||!answer.scorable} aria-pressed={scores.points[p.id]===value} className={scores.points[p.id]===value?'selected':''} key={value} onClick={()=>edit({points:{...scores.points,[p.id]:value}})}>{label}</button>)}</div></div>)}
          <label className="blind-label">检索证据是否足以回答原问题？<select aria-label="检索证据充分性" disabled={busy||locked||!answer.scorable} value={scores.retrieval_sufficiency||''} onChange={e=>edit({retrieval_sufficiency:e.target.value||null})}><option value="">待判断</option><option value="sufficient">充分</option><option value="partial">部分充分</option><option value="insufficient">不足</option><option value="uncertain">无法判断</option></select></label>{group.question_type==='unanswerable'&&<label className="blind-label">拒答是否正确？<select disabled={busy||locked||!answer.scorable} value={scores.refusal_correct===true?'yes':scores.refusal_correct===false?'no':''} onChange={e=>edit({refusal_correct:e.target.value===''?null:e.target.value==='yes'})}><option value="">待判断</option><option value="yes">正确拒答</option><option value="no">错误拒答或编造回答</option></select></label>}<label className="blind-label">回答中的主张是否有证据支持？<select aria-label="证据支持判断" disabled={busy||locked||!answer.scorable} value={scores.evidence_support||''} onChange={e=>edit({evidence_support:e.target.value||null})}><option value="">请选择</option><option value="supported">全部有支持，无额外无证据主张</option><option value="partial">部分有支持，含无证据主张</option><option value="unsupported">缺乏支持或与证据矛盾</option><option value="uncertain">无法判断（此指标不计分母）</option></select></label>
          <label className="blind-label">引用能否准确支持回答？<select aria-label="引用准确性判断" disabled={busy||locked||!answer.scorable} value={scores.citation_grade||''} onChange={e=>edit({citation_grade:e.target.value||null})}><option value="">请选择</option><option value="correct" disabled={!answer.citations.length}>引用准确</option><option value="partial" disabled={!answer.citations.length}>部分准确</option><option value="incorrect">引用错误或缺失</option>{(group.question_type==='unanswerable'||study.kind==='practice')&&!answer.citations.length&&<option value="not_applicable">不适用（无引用的拒答或练习）</option>}</select></label>
          <details className="blind-errors"><summary>逐条主张与引用支持（可选）</summary><p>未标注时主张无支持比例为空；部分支持计为含无支持内容。</p>{(scores.claims||[]).map((claim,i)=><div key={i}><textarea value={claim.text} placeholder="原答案中的具体主张" disabled={busy||locked||!answer.scorable} onChange={e=>edit({claims:scores.claims?.map((c,j)=>j===i?{...c,text:e.target.value}:c)})}/><select value={claim.support} disabled={busy||locked||!answer.scorable} onChange={e=>edit({claims:scores.claims?.map((c,j)=>j===i?{...c,support:e.target.value}:c)})}><option value="uncertain">待判断</option><option value="supported">证据支持</option><option value="partial">部分支持</option><option value="unsupported">无支持</option></select><label>对应证据编号（逗号分隔）<input value={claim.source_indices.join(',')} disabled={busy||locked||!answer.scorable} onChange={e=>edit({claims:scores.claims?.map((c,j)=>j===i?{...c,source_indices:e.target.value.split(',').filter(x=>x.trim()).map(Number)}:c)})}/></label><select value={claim.citation_supported===true?'yes':claim.citation_supported===false?'no':''} disabled={busy||locked||!answer.scorable} onChange={e=>edit({claims:scores.claims?.map((c,j)=>j===i?{...c,citation_supported:e.target.value===''?null:e.target.value==='yes'}:c)})}><option value="">引用支持待判断</option><option value="yes">所引来源支持该主张</option><option value="no">所引来源不支持该主张</option></select><button disabled={busy||locked} onClick={()=>edit({claims:scores.claims?.filter((_,j)=>j!==i)})}>移除</button></div>)}<button disabled={busy||locked||!answer.scorable} onClick={()=>edit({claims:[...(scores.claims||[]),{text:'',support:'uncertain',source_indices:[],citation_supported:null}]})}>添加主张标注</button></details><details className="blind-errors"><summary>错误归因（可选）</summary><p>可先记录观察到的错误；检索遗漏、别名或OCR等原因可在揭示后结合原始结果复核。</p>{Object.entries(errors).map(([key,label])=><label key={key}><input type="checkbox" disabled={busy||locked||!answer.scorable} checked={scores.error_tags.includes(key)} onChange={e=>edit({error_tags:e.target.checked?[...scores.error_tags,key]:scores.error_tags.filter(t=>t!==key)})}/>{label}</label>)}</details>
          <label className="blind-label">评分备注<textarea aria-label="答案评分备注" disabled={busy||locked||!answer.scorable} value={scores.notes} onChange={e=>edit({notes:e.target.value})}/></label>
          <footer className="blind-actions"><p>草稿自动保存；点击提交才计入正式评分。揭示模式后评分锁定。</p><div><button disabled={busy||all.findIndex(a=>a.id===answer.id)<=0} onClick={()=>choose(all[all.findIndex(a=>a.id===answer.id)-1])}><ChevronLeft size={14}/>上一答</button><button disabled={busy} onClick={()=>flush().then(()=>setNotice('进度已保存')).catch(e=>setError(e.message))}><Save size={14}/>保存草稿</button><button disabled={busy||all.findIndex(a=>a.id===answer.id)>=all.length-1} onClick={()=>choose(all[all.findIndex(a=>a.id===answer.id)+1])}>下一答<ChevronRight size={14}/></button><button className="primary" disabled={busy||locked||!answer.scorable} onClick={submit}>{busy?<LoaderCircle className="spin" size={15}/>:<Check size={15}/>}提交评分并下一答</button></div></footer>
        </article>
        <aside className="blind-reference"><span className="eyebrow">FROZEN REFERENCE</span><h3>冻结参考答案</h3><div className="blind-markdown"><ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]}>{group.reference_answer}</ReactMarkdown></div><h3>金标准课件证据</h3>{group.gold_sources.length?<><div className="blind-source-tabs">{group.gold_sources.map((s,i)=><button key={i} className={sourceIndex===i?'selected':''} onClick={()=>setSourceIndex(i)}>{s.name.match(/^lec\d+/)?.[0]||'证据'+(i+1)} · PDF{s.page_start}</button>)}</div>{group.gold_sources[sourceIndex]&&<><button className="blind-image" aria-label="放大金标准证据原图" onClick={()=>onSource(group.gold_sources[sourceIndex])}><img src={group.gold_sources[sourceIndex].image_url} alt={`${group.gold_sources[sourceIndex].name} PDF物理${group.gold_sources[sourceIndex].page_start}页`}/></button><button onClick={()=>onSource(group.gold_sources[sourceIndex])}>查看原始课件页</button><pre>{group.gold_sources[sourceIndex].text}</pre></>}</>:<p>{study.kind==='practice'?'练习使用合成参考内容，无课程PDF。':'此为拒答题，不伪造证据页。'}</p>}<small>评分按冻结版本，不修改原金标准和模型回答。</small></aside>
      </div>}
      {locked&&study.summary&&<section className="blind-results"><h2>{study.kind==='practice'?'练习评分汇总（不计入正式实验）':'实验方法人工评分汇总'}</h2><p>逐题按权重归一后取平均；严格全对率要求全部得分点正确。无法判断与不适用各自排除，并显示有效分母。</p><div className="quality-table-wrap"><table><thead><tr><th>模式</th><th>评分 / 可评分 / 计划</th><th>平均得分</th><th>严格全对率</th><th>证据忠实度 / n</th><th>引用得分 / n</th><th>含无证据主张 / n</th><th>平均秒</th><th>估算USD</th></tr></thead><tbody>{Object.entries(study.summary.modes).map(([mode,m]:any)=><tr key={mode}><td>{mode}</td><td>{m.n} / {study.summary.reliability?.[mode]?.scorable} / {study.summary.reliability?.[mode]?.planned}</td><td>{ratio(m.rubric_score)}</td><td>{ratio(m.human_accuracy)}</td><td>{ratio(m.faithfulness)} / {m.faithfulness_n}</td><td>{ratio(m.citation_accuracy)} / {m.citation_accuracy_n}</td><td>{ratio(m.unsupported_answer)} / {m.unsupported_answer_n}</td><td>{resource(mode,'latency')}</td><td>{resource(mode,'cost')}</td></tr>)}</tbody></table></div>{study.kind==='formal'&&<RaterAgreement session={study.id} reviewer={study.reviewer}/>}<div className="blind-downloads"><a href={exportUrl('labels')}>导出人工评分JSONL</a><a href={exportUrl('scored')}>导出答案与评分</a><a href={exportUrl('summary')}>导出汇总JSON</a></div></section>}
    </>}
  </section>
}
