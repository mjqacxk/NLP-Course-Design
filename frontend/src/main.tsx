import {PracticeAction} from './AnswerPractice'
import {AnswerGraph} from './AnswerGraph'
import React, {lazy, Suspense, useCallback, useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowUp, ArrowUpRight, BookOpen, Check, Copy, FileText, GitBranch, Layers3, LoaderCircle, Network, Plus, History, Sparkles, X, Archive} from 'lucide-react'
import './design-tokens.css'
import {AnswerDiagnostics, AnswerProgress, type AnswerMetadata} from './AnswerDiagnostics'
import './style.css'
import {NavigationDisclosure, WorkspaceNav, navigation} from './WorkspaceNav'
import {SourceViewer} from './SourceViewer'
import {PageBoundary} from './PageBoundary'
import {startVisiblePolling} from './visiblePolling'
import {readCourseRequest,saveCourseRequest,clearCourseRequest} from './requestState'
import {RetrievalControls, ModelStatus, type ModelState, type Retrieval} from './RetrievalControls'
import './workspace.css'
import {CommandPalette} from './CommandPalette'
import type {CourseDocument} from './LibraryWorkspace'
import './lab.css'
import './masthead.css'
import './night-theme.css'

const GraphWorkspace=lazy(()=>import('./GraphWorkspace').then(module=>({default:module.GraphWorkspace})))
const ResearchWorkspace=lazy(()=>import('./ResearchWorkspace').then(module=>({default:module.ResearchWorkspace})))
const ReleaseReview=lazy(()=>import('./ReleaseReview').then(module=>({default:module.ReleaseReview})))
const Markdown=lazy(()=>import('./MarkdownContent'))
const LearningHistory=lazy(()=>import('./LearningHistory').then(module=>({default:module.LearningHistory})))
const WorkbenchHome=lazy(()=>import('./WorkbenchHome').then(module=>({default:module.WorkbenchHome})))
const LibraryWorkspace=lazy(()=>import('./LibraryWorkspace').then(module=>({default:module.LibraryWorkspace})))

type Source = {printed_slide?:number;chunk_id?:string;score?:number; score_type?:string;matched_terms?:string[]; document_id:string; page?:number; page_start:number; page_end:number; name:string; title:string; text:string; url:string;excerpt?:string|null;ocr_sha256?:string;document_sha256?:string}
type RetrievalScope = {document_ids?:string[];kind?:string; page_count?:number; pages?:number|unknown[]; id?:string; index_id?:string; version?:string;parts?:RetrievalScope[]}
type Message = {role:string; content:string; metadata?:AnswerMetadata & {citations?:Source[]; mode?:string; scope?:RetrievalScope}}
type Doc = CourseDocument
type Stats = {documents:number; pages:number; indexed:number; model_ready:boolean; active_index:string}
class ApiError extends Error{constructor(message:string,public status:number){super(message)}}
async function api<T>(url:string, init?:RequestInit):Promise<T> {const r=await fetch(url,{cache:'no-store',...init}); if(!r.ok){const body=await r.json().catch(()=>({detail:'请求失败'}));throw new ApiError(typeof body.detail==='string'?body.detail:'请求参数不正确',r.status)}return r.json()}
const post=(url:string)=>api(url,{method:'POST'})
function ScopeInfo({scope}:{scope?:RetrievalScope}) {
  if (!scope) return null
  const pages=scope.page_count??(Array.isArray(scope.pages)?scope.pages.length:scope.pages)
  const label=scope.document_ids?.length?'所选 '+scope.document_ids.length+' 份课件':scope.kind==='course_fts'?'课程原文范围':scope.kind==='knowledge_graph'?'图谱问答范围':scope.kind==='course_text_qa'?'全课问答范围':'语义索引范围'
  const version=scope.version||scope.id||scope.index_id
  if(scope.kind==='course_text_qa_parts')return <p className="answer-scope">分项问答范围 · {scope.parts?.map((part,i)=>`第${i+1}项 ${part.page_count??part.pages??'—'} 页`).join(' · ')}{version&&<code title={version}>{version.slice(0,12)}</code>}</p>
  return <p className="answer-scope">{label} · {pages??'未记录'} 页{version&&<code title={version}>{version.slice(0,12)}</code>}</p>
}

function App(){
  const [page,setPage]=useState(navigation.some(n=>'#'+n.id===window.location.hash)?window.location.hash.slice(1):'home'),[stats,setStats]=useState<Stats>(),[docs,setDocs]=useState<Doc[]>([])
  const [documentIds,setDocumentIds]=useState<string[]>([])
  const [graphVisited,setGraphVisited]=useState(page==='graph')
  useEffect(()=>{if(page==='graph')setGraphVisited(true)},[page])
  const [graphOrigin,setGraphOrigin]=useState<{concept:string;index:number}>()
  const [commandOpen,setCommandOpen]=useState(false)
  const [mode,setMode]=useState('mix'),[retrieval,setRetrieval]=useState<Retrieval>('course'),[question,setQuestion]=useState(''),[messages,setMessages]=useState<Message[]>([]),[busy,setBusy]=useState(false)
  const [conversation,setConversation]=useState<string>(),[history,setHistory]=useState<{id:string;title:string}[]>([]),[error,setError]=useState(''),[source,setSource]=useState<Source>(),[copied,setCopied]=useState<number>()
  const [action,setAction]=useState(''),[confirmArchive,setConfirmArchive]=useState<Doc>()
  const [models,setModels]=useState<ModelState>()
  const [courseMethod,setCourseMethod]=useState('fusion')
  const [checkedAnswer,setCheckedAnswer]=useState(false),[progress,setProgress]=useState('')
  const [pendingRun,setPendingRun]=useState(()=>readCourseRequest(localStorage)?.request_id||'')
  const returnAnswer=useRef<number|null>(null)
  const questionInput=useRef<HTMLTextAreaElement>(null)
  const refreshing=useRef<Promise<void>|null>(null)
  const followResponse=useRef(true)
  const scroll=useRef<HTMLDivElement>(null),abort=useRef<AbortController|null>(null)
  const refresh=useCallback(async(full=true)=>{
    if(refreshing.current){await refreshing.current;if(!full)return}
    const pending=(async()=>{
      try{
        await Promise.all([
          api<Stats>('/api/stats').then(setStats),
          api<ModelState>('/api/models/status').then(setModels),
          full&&api<Doc[]>('/api/documents').then(d=>setDocs(d.sort((a,b)=>a.name.localeCompare(b.name,undefined,{numeric:true})))),
          full&&api<{id:string;title:string}[]>('/api/conversations').then(setHistory),
        ])
      }catch(e){setError((e as Error).message)}
    })()
    refreshing.current=pending
    await pending
    if(refreshing.current===pending)refreshing.current=null
  },[])
  useEffect(()=>{void refresh()},[refresh])
  useEffect(()=>{const shortcut=(e:KeyboardEvent)=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();if(!source&&!confirmArchive)setCommandOpen(v=>!v)}};window.addEventListener('keydown',shortcut);return()=>window.removeEventListener('keydown',shortcut)},[source,confirmArchive])
  useEffect(()=>{document.title=currentTitle(page)+' · NLP LAB'},[page])
  const processing=docs.some(doc=>doc.status==='parsing'||doc.index.status==='indexing')
  useEffect(()=>startVisiblePolling(()=>refresh(processing),processing?4000:30000),[refresh,processing])
  useEffect(()=>{if(page==='library')void refresh()},[page,refresh])
  useEffect(()=>{const change=()=>{const id=window.location.hash.slice(1);if(navigation.some(n=>n.id===id))setPage(id)};window.addEventListener('hashchange',change);return()=>window.removeEventListener('hashchange',change)},[])
  useEffect(()=>{
    if(window.location.hash!=='#'+page)window.history.replaceState(null,'','#'+page)
  },[page])
  useEffect(()=>{
    if(page!=='chat'||!messages.length||!followResponse.current)return
    const frame=requestAnimationFrame(()=>{const pane=scroll.current;if(pane)pane.scrollTo({top:pane.scrollHeight,behavior:'auto'})})
    return()=>cancelAnimationFrame(frame)
  },[messages,busy,page])
  useEffect(()=>{window.scrollTo({top:0,behavior:'auto'})},[page])
  useEffect(()=>{document.body.style.overflow=confirmArchive?'hidden':'';return()=>{document.body.style.overflow=''}},[confirmArchive])
  useEffect(()=>()=>abort.current?.abort(),[])
  useEffect(()=>{if(models&&!models.services?.course_answer?.published&&retrieval==='course')setRetrieval('lightrag')},[models,retrieval])
  const defaultRetrieval:Retrieval=models?.services?.course_answer?.published?'course':'lightrag'
  const serviceReady=!!models&&(retrieval==='source'?models.services?.source.available!==false:retrieval==='semantic'?models.semantic_search_available:retrieval==='course'?models.services?.course_answer?.available===true:models.graph_query_available===true)
  const openSource=useCallback((value:Source)=>setSource(value),[])
  async function openDocument(doc:{id:string;name:string}){try{const p=await api<{page:number;title:string;text:string}[]>('/api/documents/'+doc.id+'/pages');if(p.length)openSource({document_id:doc.id,page_start:p[0].page,page_end:p[0].page,name:doc.name,title:p[0].title,text:p[0].text,url:`/api/documents/${doc.id}/file#page=${p[0].page}`});else setError('此课件暂无可浏览的页面，请先完成解析。')}catch(e){setError((e as Error).message)}}
  async function selectHistory(id:string){if(busy)return false;try{const m=await api<Message[]>('/api/conversations/'+id);const last=m.slice().reverse().find(x=>x.metadata?.scope)?.metadata?.scope;setDocumentIds(last?.document_ids||last?.parts?.[0]?.document_ids||[]);setGraphOrigin(undefined);setMessages(m);setConversation(id);setPage('chat');return true}catch(e){setError((e as Error).message);return false}}
  async function send(text=question){if(!text.trim()||busy||!serviceReady||(pendingRun&&(retrieval==='course'||retrieval==='lightrag')))return;followResponse.current=true;setQuestion('');setError('');setProgress('正在连接问答服务');setBusy(true);setMessages(m=>[...m,{role:'user',content:text},{role:'assistant',content:''}]);abort.current=new AbortController()
    const body={document_ids:retrieval==='course'?documentIds:[],request_id:retrieval==='course'||(retrieval==='lightrag'&&models?.course_demo?.enabled)?crypto.randomUUID().replaceAll('-',''):undefined,question:text,mode,conversation_id:conversation,retrieval,course_method:courseMethod,answer_policy:retrieval==='lightrag'&&checkedAnswer?'evidence_checked':'standard',search_only:retrieval==='source'}
    try{if(body.request_id){saveCourseRequest(localStorage,{...body,request_id:body.request_id});setPendingRun(body.request_id)}
      const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:abort.current.signal});if(!response.ok){const value=await response.json();if(response.status>=400&&response.status<500){clearCourseRequest(localStorage);setPendingRun('');setQuestion(q=>q||text)}throw new ApiError(typeof value.detail==='string'?value.detail:'请求参数不正确',response.status)}
      const reader=response.body!.getReader(),decoder=new TextDecoder();let buffer='';
      while(true){const {done,value}=await reader.read();buffer+=decoder.decode(value,{stream:!done});let pos;while((pos=buffer.indexOf('\n\n'))!==-1){const block=buffer.slice(0,pos);buffer=buffer.slice(pos+2);const type=block.match(/^event: (.*)/m)?.[1],data=JSON.parse(block.match(/^data: (.*)/m)?.[1]||'{}');
        if(type==='start')setConversation(data.conversation_id)
        if(type==='start'&&data.request_id)setPendingRun(data.request_id)
        if(type==='done'&&data.request_id){setPendingRun('');clearCourseRequest(localStorage)}
        if(type==='pending')setError(data.message)
        if(type==='status')setProgress(data.message)
        if(type==='error'){if(data.request_id){clearCourseRequest(localStorage);setPendingRun('');setQuestion(q=>q||text)}throw new Error(data.message)}
        if(type==='token')setMessages(m=>m.map((x,i)=>i===m.length-1?{...x,content:x.content+data.text}:x))
        if(type==='evidence'||type==='done')setMessages(m=>m.map((x,i)=>i===m.length-1?{...x,metadata:data}:x))
      }if(done)break}
      void refresh()
    }catch(e){setError((e as Error).name==='AbortError'?'已停止等待，请求记录已保留。稍后点击恢复回答。':(e as Error).message)}finally{setBusy(false)}
  }
  async function recoverAnswer(){if(busy)return;const pending=readCourseRequest(localStorage);const clear=()=>{setPendingRun('');clearCourseRequest(localStorage)};try{const run=await api<{state:string;conversation_id:string;error?:string}>('/api/chat-runs/'+pendingRun);if(run.state==='completed'){if(await selectHistory(run.conversation_id)){clear();setError('')}}else if(run.state==='failed'||run.state==='interrupted'){setError(run.error||'任务未完成，请重新提问');setQuestion(q=>q||pending?.question||'');clear()}else setError('后台仍在处理，已保留请求；请稍后恢复。')}catch(e){if(e instanceof ApiError&&e.status===404){setQuestion(q=>q||pending?.question||'');clear();setError('原请求记录不存在，已恢复问题，可以重新发送。')}else setError((e as Error).message)}}
  async function upload(files:FileList|null){if(!files?.length)return;setAction('upload');try{for(const file of Array.from(files)){const body=new FormData();body.append('file',file);const result=await api<{duplicate:boolean}>('/api/documents/upload',{method:'POST',body});if(result.duplicate)setError('该文件已在知识库中，已保留现有来源。')}await refresh()}catch(e){setError((e as Error).message)}finally{setAction('')}}
  async function documentAction(doc:Doc,verb:string){setAction(doc.id);setError('');try{await post(`/api/documents/${doc.id}/${verb}`);await refresh()}catch(e){setError((e as Error).message)}finally{setAction('');setConfirmArchive(undefined)}}
  async function copy(text:string,i:number){try{await navigator.clipboard.writeText(text);setCopied(i);setTimeout(()=>setCopied(undefined),1500)}catch{setError('浏览器未允许访问剪贴板')}}
  function navigate(id:string){
    if(window.location.hash!=='#'+id)window.location.hash=id
    setPage(id)
    setError('')
  }
  const status=!models?'loading':models.services?.course_answer?.available?'ready':'limited'
  return <div className="app">
    <WorkspaceNav page={page} onSearch={()=>setCommandOpen(true)} status={status}/>
    <main>
      {error&&<div className="error-toast" role="alert">{error}<button aria-label="关闭通知" onClick={()=>setError('')}><X size={16}/></button></div>}
      <PageBoundary><Suspense fallback={<div className="page-loading" role="status"><LoaderCircle className="spin" size={22}/><span>正在打开页面…</span></div>}>
      {page==='home'&&<WorkbenchHome stats={stats} models={models} docs={docs} history={history} onNavigate={navigate} onDocument={d=>void openDocument(d)} onHistory={id=>void selectHistory(id)}/>}
      {page==='learning'&&<LearningHistory onHistory={id=>void selectHistory(id)} onSource={openSource}/>}
      {page==='chat'&&pendingRun&&!busy&&<div className="request-recovery" role="status">有已保存的后台请求<button onClick={()=>void recoverAnswer()}>恢复回答</button></div>}
      {page==='baseline'&&<ReleaseReview onSource={openSource}/>}
      {page==='review'&&<ReleaseReview view="questions" onSource={openSource}/>}
      {page==='grading'&&<ReleaseReview view="answers" onSource={openSource}/>}
      {page==='quality'&&<ReleaseReview view="archive" onSource={openSource}/>}
      {page==='chat'&&<section className={'chat-page '+(messages.length?'has-messages':'')}>
        <div className="chat-tools">
          <h2>课程问答</h2>
          <div className="chat-tools-actions">
            {retrieval==='course'&&<NavigationDisclosure label={documentIds.length?'已选 '+documentIds.length+' 份课件':'全部课件'}>{()=> <div className="scope-picker"><button disabled={busy} onClick={()=>setDocumentIds([])}>使用全部课件</button>{docs.filter(d=>d.semantic_pages?.length).map(d=><label key={d.id}><input disabled={busy} type="checkbox" checked={documentIds.includes(d.id)} onChange={e=>setDocumentIds(ids=>e.target.checked?[...ids,d.id]:ids.filter(v=>v!==d.id))}/>{d.name}</label>)}</div>}</NavigationDisclosure>}
            <NavigationDisclosure label="最近对话" icon={<History size={16}/>}>
              {close=><div className="recent-chat-list">
                {history.slice(0,5).map(item=><button key={item.id} disabled={busy} title={item.title}
                  onClick={()=>{close();void selectHistory(item.id)}}>{item.title}</button>)}
                {!history.length&&<p>暂无对话</p>}
                <a href="#learning" onClick={close}>查看全部学习记录 <ArrowUpRight size={14}/></a>
              </div>}
            </NavigationDisclosure>
            <button className="text-button" disabled={busy} onClick={()=>{setMessages([]);setConversation(undefined);setDocumentIds([]);setGraphOrigin(undefined);setRetrieval(defaultRetrieval)}}>
              <Plus size={16}/>新对话
            </button>
          </div>
        </div>
        {!messages.length&&<div className="welcome"><h1>今天想学点什么？</h1></div>}
        {!!messages.length&&<div className="messages" ref={scroll} onScroll={event=>{const pane=event.currentTarget;followResponse.current=pane.scrollHeight-pane.scrollTop-pane.clientHeight<100}}>{messages.map((m,i)=><article key={i} id={'answer-'+i} ref={el=>{if(el&&returnAnswer.current===i){returnAnswer.current=null;el.focus({preventScroll:true});el.scrollIntoView({block:'center'})}}} tabIndex={-1} className={'message '+m.role}><div className="message-avatar">{m.role==='user'?'我':<Sparkles size={18}/>}</div><div className="message-body"><div className="message-heading">{m.role==='user'?'你':m.metadata?.mode==='source_search'?'原文检索结果':m.metadata?.mode==='semantic_search'?'语义检索结果':'课程回答'}{m.metadata?.mode&&<small>{m.metadata.mode==='source_search'?'课件原文':m.metadata.mode==='semantic_search'?'BGE-M3 语义检索':m.metadata.mode==='course_text'?(m.metadata.scope?.document_ids?.length?'指定课件':'全课文本'):m.metadata.mode.toUpperCase()}</small>}</div><ScopeInfo scope={m.metadata?.scope}/><AnswerDiagnostics metadata={m.metadata}/><div className="markdown">{m.role==='user'||m.metadata?.mode==='source_search'||m.metadata?.mode==='semantic_search'?<p className="message-text">{m.content}</p>:m.content&&<Suspense fallback={<p className="message-text">{m.content.replace(/\[SOURCE[^\]]+\]/g,'[课件来源]')}</p>}><Markdown text={m.content} sources={m.metadata?.citations} onSource={openSource}/></Suspense>}{!m.content&&busy&&i===messages.length-1&&<AnswerProgress message={progress}/>}</div>{!!m.metadata?.citations?.length&&<details className="answer-citations" open={m.metadata.mode==='source_search'||m.metadata.mode==='semantic_search'}><summary>查看课件依据（{m.metadata.citations.length} 处）</summary><div className="citations">{m.metadata.citations.map((c,j)=><button key={j} className="citation" onClick={()=>openSource(c)}><span className="citation-number">{j+1}</span><div><strong>{c.name.replace(/\.pdf$/i,'')}</strong><small className="citation-page">PDF 第 {c.page_start||c.page} 页</small><small>{c.title}</small><p>{(c.excerpt||c.text).replace(/^\[SOURCE[^\]]+\]\n/,'').slice(0,130)}</p>{c.matched_terms&&<span className="lexical-score" title="先按主题词覆盖，再按 BM25 和有限标题加分排序。BM25 数值越小越靠前。">命中 {c.matched_terms.join(' · ')} · BM25 {c.score?.toFixed(4)}</span>}{m.metadata?.mode==='semantic_search'&&typeof c.score==='number'&&<span className="semantic-score" title="余弦相似度，不是概率或正确率">cos {c.score.toFixed(4)}</span>}<span className="citation-open-label">打开原页 <ArrowUpRight size={14}/></span></div></button>)}</div></details>}{m.role==='assistant'&&m.content&&!!m.metadata?.citations?.length&&<><AnswerGraph question={messages[i-1]?.content||''} answer={m.content} onSelect={concept=>{setGraphOrigin({concept,index:i});navigate('graph')}}/><PracticeAction question={messages[i-1]?.content||''} sources={m.metadata.citations}/></>}<button className="copy-button" aria-label="复制内容" onClick={()=>copy(m.content,i)}>{copied===i?<Check size={14}/>:<Copy size={14}/>}复制</button></div></article>)}</div>}
        <div className="composer-wrap"><ModelStatus models={models} retrieval={retrieval}/><div className="composer"><textarea ref={questionInput} aria-label="输入课程问题" placeholder={retrieval==='source'?'搜索课件中的概念、方法或关键词…':retrieval==='semantic'?'用自然语言搜索课程概念，支持中英文表达…':'输入课程问题，生成带来源的解释…'} value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();send()}}}/><div className="composer-bottom"><RetrievalControls value={retrieval} onChange={setRetrieval} models={models} mode={mode} onMode={setMode} courseMethod={courseMethod} onCourseMethod={setCourseMethod} checked={checkedAnswer} onChecked={setCheckedAnswer}/>{busy&&pendingRun?<button className="text-button" onClick={()=>abort.current?.abort()}>停止等待</button>:<button className="send-button" aria-label="发送问题" disabled={busy||!question.trim()||!serviceReady||!!(pendingRun&&(retrieval==='course'||retrieval==='lightrag'))} onClick={()=>send()}>{busy?<LoaderCircle className="spin" size={19}/>:<ArrowUp size={21}/>}</button>}</div></div><div className="composer-caption"><span><FileText size={12}/>{(retrieval==='lightrag'||retrieval==='course')?'根据课件生成回答，点击引用可核对原页':retrieval==='source'?'当前只查课件片段，切换智能问答可获得解释':'当前按语义查找片段，切换智能问答可获得解释'}</span><span>Enter 发送 · Shift + Enter 换行</span></div></div>
        {!messages.length&&<div className="suggestions">{[{label:'理解概念',q:'什么是隐马尔可夫模型？',icon:BookOpen},{label:'比较方法',q:'RNN 和 LSTM 有什么区别？',icon:Layers3},{label:'连接知识',q:'注意力机制与 Transformer 有什么关系？',icon:GitBranch}].map(item=><button key={item.label} onClick={()=>{setQuestion(item.q);questionInput.current?.focus()}}><item.icon size={18}/><span>{item.q}</span></button>)}</div>}
      </section>}
      {page==='library'&&<LibraryWorkspace docs={docs} stats={stats} models={models} action={action} onUpload={upload} onOpen={d=>void openDocument(d)} onAction={(d,verb)=>void documentAction(d,verb)} onArchive={setConfirmArchive}/>}
      {(graphVisited||page==='graph')&&<section hidden={page!=='graph'} style={page==='graph'?undefined:{display:'none'}} className="content-page graph-page"><GraphWorkspace key={graphOrigin?.concept||'all'} active={page==='graph'} initialConcept={graphOrigin?.concept} onReturn={graphOrigin?()=>{followResponse.current=false;navigate('chat');returnAnswer.current=graphOrigin.index}:undefined} semantic={models?.services?.semantic?.index??models?.index} courseDemo={models?.course_demo?.enabled} chapterAvailable={!!models?.chapter_graph} onSource={openSource} onQuestion={q=>{setPage('chat');setRetrieval('course');setQuestion(q)}}/></section>}
      {page==='research'&&(models?<ResearchWorkspace onSource={openSource} onSemanticQuestion={q=>{setRetrieval('semantic');setQuestion(q);navigate('chat')}} courseDemo={models.course_demo?.enabled}/>:<div className="page-loading" role="status">正在读取研究工作区…</div>)}
      </Suspense></PageBoundary>
    </main>
    <CommandPalette open={commandOpen} onClose={()=>setCommandOpen(false)} onNavigate={navigate} docs={docs} onDocument={id=>{const d=docs.find(d=>d.id===id);if(d)void openDocument(d)}}/>
    <SourceViewer source={source} onClose={()=>setSource(undefined)} pageCount={docs.find(doc=>doc.id===source?.document_id)?.page_count}/>
    {confirmArchive&&<ArchiveConfirmation document={confirmArchive} busy={!!action} onCancel={()=>setConfirmArchive(undefined)} onConfirm={()=>void documentAction(confirmArchive,'archive')}/>}
  </div>
}
function ArchiveConfirmation({document:doc,busy,onCancel,onConfirm}:{document:Doc;busy:boolean;onCancel:()=>void;onConfirm:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null)
  useEffect(()=>{const trigger=document.activeElement instanceof HTMLElement?document.activeElement:null;const element=dialog.current;element?.showModal();return()=>{element?.close();if(trigger?.isConnected)trigger.focus({preventScroll:true})}},[])
  return <dialog ref={dialog} className="confirm-modal archive-dialog" aria-labelledby="archive-heading" onCancel={e=>{e.preventDefault();if(!busy)onCancel()}} onClick={e=>{if(e.target===dialog.current&&!busy)onCancel()}}><span className="archive-dialog-icon"><Archive size={24}/></span><span className="eyebrow">COURSE LIBRARY</span><h2 id="archive-heading">移出这份课件？</h2><p className="archive-document-name">{doc.name}</p><p>原始文件会保留。当前索引将移除此文档，其他索引版本需要同步后使用。</p><div><button autoFocus disabled={busy} className="secondary-link" onClick={onCancel}>取消</button><button className="primary" disabled={busy} onClick={onConfirm}>{busy?'正在移出…':'移出知识库'}</button></div></dialog>
}
function currentTitle(page:string){return navigation.find(n=>n.id===page)?.label||'研究工作台'}
createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>)
