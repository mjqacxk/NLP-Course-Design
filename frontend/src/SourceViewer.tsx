import {lazy, Suspense, useEffect, useRef, useState} from 'react'
import {ChevronLeft, ChevronRight, ExternalLink, Minus, Plus, ScanLine, X} from 'lucide-react'

export type CourseSource = {
  document_id:string; page_start:number; page_end:number; name:string; title:string; text:string; url:string
  printed_slide?:number; page?:number; excerpt?:string|null;ocr_sha256?:string;document_sha256?:string
  citation_id?:string; excerpt_kind?:string
}

type Page = {page:number; title:string; printed?:number}
type Focus={state:string;span?:{text:string};regions:{x:number;y:number;width:number;height:number}[];error?:string}
const MarkdownNote=lazy(()=>import('./MarkdownContent'))

export function SourceViewer({source,onClose,pageCount}:{source?:CourseSource;onClose:()=>void;pageCount?:number}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [page,setPage] = useState(1)
  const [pages,setPages] = useState<Page[]>([])
  const [tab,setTab] = useState('image')
  const [zoom,setZoom] = useState(0)
  const [naturalWidth,setNaturalWidth] = useState(0)
  const [imageError,setImageError] = useState(false)
  const [imageLoading,setImageLoading] = useState(true)
  const [focus,setFocus]=useState<Focus>()
  const [saved,setSaved]=useState('')
  const [visualNote,setVisualNote]=useState<{available:boolean;text?:string}>()
  useEffect(()=>{setVisualNote(undefined);if(!source)return;const c=new AbortController();fetch(`/api/documents/${source.document_id}/pages/${page}/visual-note`,{signal:c.signal}).then(r=>r.ok?r.json():{available:false}).then(r=>{if(!c.signal.aborted)setVisualNote(r)}).catch(()=>{});return()=>c.abort()},[source?.document_id,page])

  useEffect(()=>{
    if (!source) return
    setPage(source.page_start || source.page || 1)
    setTab(source.name.toLowerCase().endsWith('.pdf')?'image':'text')
    setZoom(0)
    setImageError(false)
    setImageLoading(true)
    setSaved('')
  },[source])

  useEffect(()=>{
    setPages([])
    if (!source) return
    let cancelled=false
    fetch(`/api/documents/${source.document_id}/page-directory`,{cache:'no-store'})
      .then(async response=>{
        if (!response.ok) throw new Error('无法读取页码目录')
        return response.json()
      }).then((rows:Page[])=>{
        if (!cancelled) setPages(rows)
      }).catch(()=>{})
    return()=>{cancelled=true}
  },[source?.document_id])

  useEffect(()=>{
    setFocus(undefined)
    if(!source?.excerpt||page!==source.page_start)return
    const controller=new AbortController()
    const params=new URLSearchParams({quote:source.excerpt})
    if(source.ocr_sha256)params.set('ocr_sha256',source.ocr_sha256)
    if(source.document_sha256)params.set('document_sha256',source.document_sha256)
    fetch(`/api/documents/${source.document_id}/pages/${page}/focus?${params}`,{signal:controller.signal})
      .then(async response=>{const result=await response.json();if(!response.ok)throw new Error(result.detail||'出处定位失败');return result as Focus})
      .then(result=>{if(!controller.signal.aborted)setFocus(result)})
      .catch(cause=>{if(!controller.signal.aborted)setFocus({state:'failed',regions:[],error:(cause as Error).message})})
    return()=>controller.abort()
  },[source?.document_id,source?.excerpt,source?.ocr_sha256,source?.document_sha256,page])

  useEffect(()=>{
    if (!source || !dialog.current) return
    const element=dialog.current
    const trigger=document.activeElement instanceof HTMLElement?document.activeElement:null
    const previousOverflow=document.body.style.overflow
    document.body.style.overflow='hidden'
    element.showModal()
    return()=>{
      element.close()
      document.body.style.overflow=previousOverflow
      if (trigger?.isConnected) trigger.focus({preventScroll:true})
    }
  },[!!source])

  if (!source) return null
  const printed=pages.find(row=>row.page===page)?.printed ?? (page===source.page_start?source.printed_slide:undefined)
  const maxPage=pageCount || pages.length || source.page_end
  function changePage(value:number) {setPage(value);setImageError(false);setImageLoading(true);setSaved('');setZoom(0)}
  async function savePage(){try{const response=await fetch('/api/learning/bookmarks',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({document_id:source!.document_id,page_start:page,document_sha256:source!.document_sha256,ocr_sha256:page===source!.page_start?source!.ocr_sha256:undefined,excerpt:page===source!.page_start?source!.excerpt:undefined})});const value=await response.json();if(!response.ok)throw new Error(value.detail||'收藏失败');setSaved('已收藏，可在学习记录中打开')}catch(e){setSaved((e as Error).message)}}
  return <dialog ref={dialog} className="source-viewer" aria-label="课件来源"
    onCancel={event=>{event.preventDefault();onClose()}}
    onClick={event=>{if(event.target===event.currentTarget)onClose()}}>
    <header><div><span className="eyebrow">COURSE EVIDENCE</span><h2>{source.name}</h2>
      <p>PDF 物理第 {page} 页{printed&&printed!==page?' · 幻灯片 '+printed:''}</p></div>
      <button className="icon-button" autoFocus aria-label="关闭来源" onClick={onClose}><X size={21}/></button>
    </header>
    <div className="source-viewer-toolbar">
      <div className="segmented-control" aria-label="来源内容">
        <button aria-pressed={tab==='image'} disabled={!source.name.toLowerCase().endsWith('.pdf')} onClick={()=>setTab('image')}>课件原页</button>
        <button aria-pressed={tab==='text'} onClick={()=>setTab('text')}>引用片段</button>
      </div>
      <div className="source-pagination"><button className="icon-button" aria-label="上一页" disabled={page<=1} onClick={()=>changePage(page-1)}><ChevronLeft size={18}/></button>
        <select aria-label="课件页码与页内标题" value={page} onChange={e=>changePage(Number(e.target.value))}>
          {pages.length?pages.map(row=><option key={row.page} value={row.page}>PDF {row.page}{row.printed&&row.printed!==row.page?' / 幻灯片 '+row.printed:''} · {row.title}</option>):<option value={page}>PDF {page}</option>}
        </select>
        <button className="icon-button" aria-label="下一页" disabled={page>=maxPage} onClick={()=>changePage(page+1)}><ChevronRight size={18}/></button>
      </div>
      <a href={`/api/documents/${source.document_id}/file#page=${page}`} target="_blank" rel="noreferrer">原始 PDF<ExternalLink size={15}/></a>
      <button className="secondary-link" onClick={()=>void savePage()}>收藏此页</button>
    </div>
    {saved&&<p role="status">{saved}</p>}
    {visualNote?.available&&<details className="visual-note"><summary>原图核对补充 · 独立于 OCR</summary><Suspense fallback={<p>正在载入原图说明…</p>}><MarkdownNote text={visualNote.text||''}/></Suspense></details>}
    {tab==='image'?<>
      <div className="source-zoom"><button onClick={()=>setZoom(0)}><ScanLine size={15}/>适应宽度</button>
        <button onClick={()=>setZoom(1)}>100%</button>
        <button aria-label="缩小原页" onClick={()=>setZoom(value=>Math.max(.5,(value||1)-.25))}><Minus size={16}/></button>
        <button aria-label="放大原页" onClick={()=>setZoom(value=>Math.min(2,(value||1)+.25))}><Plus size={16}/></button>
        <span>{zoom===0?'适应宽度':Math.round(zoom*100)+'%'}</span>
      </div>
      {source.excerpt&&page===source.page_start&&<p className="source-focus-status" role="status">{focus?.error||(!focus?'正在定位原文…':focus.state==='matched'?'已标出原文所在 OCR 行':focus.state==='no_ocr_geometry'?'已找到片段，原页未提供定位框':'未能唯一定位，可查看整页和引用片段。')}</p>}
      <div className="source-image-scroll">{imageLoading&&!imageError&&<p role="status">正在载入课件原页…</p>}{imageError?<p role="alert">原页预览暂不可用，可打开原始 PDF 核对。</p>:<div className="source-image-layer" style={{width:zoom===0?'100%':naturalWidth?naturalWidth*zoom:'100%'}}><img
        key={source.document_id+':'+page} src={`/api/documents/${source.document_id}/pages/${page}/image`}
        alt={`${source.name} PDF物理第${page}页`} style={{width:'100%'}}
        onLoad={event=>{setNaturalWidth(event.currentTarget.naturalWidth);setImageLoading(false)}} onError={()=>{setImageError(true);setImageLoading(false)}}/>
        {focus?.state==='matched'&&<svg className="source-focus-overlay" viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="原文行定位">{focus.regions.map((region,i)=><rect key={i} x={region.x} y={region.y} width={region.width} height={region.height}/>)}</svg>}
      </div>}</div>
    </>:<div className="source-quote"><p>引用片段对应 PDF {source.page_start}{source.page_end!==source.page_start?'–'+source.page_end:''} 页。</p>
      {source.excerpt_kind==='answer_selected_span'&&source.excerpt&&<><blockquote>{source.excerpt}</blockquote><p>本页完整 OCR 文本</p></>}
      <pre>{source.text}</pre></div>}
  </dialog>
}
