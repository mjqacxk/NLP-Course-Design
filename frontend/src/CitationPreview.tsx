import {useEffect,useId,useRef,useState} from 'react'
import type {CourseSource} from './SourceViewer'
import type {ReactNode} from 'react'

export function CitationPreview({source,children,onSource}:{source:CourseSource;children:ReactNode;onSource:(source:CourseSource)=>void}){
  const [open,setOpen]=useState(false)
  const host=useRef<HTMLSpanElement>(null), trigger=useRef<HTMLButtonElement>(null)
  const id=useId()
  function show(){
    document.dispatchEvent(new CustomEvent('course-citation-open',{detail:id}))
    setOpen(true)
  }
  useEffect(()=>{
    if(!open)return
    function outside(e:PointerEvent){if(!host.current?.contains(e.target as Node))setOpen(false)}
    const switchPreview=(e:Event)=>{if((e as CustomEvent).detail!==id)setOpen(false)}
    document.addEventListener('course-citation-open',switchPreview)
    document.addEventListener('pointerdown',outside)
    return()=>{document.removeEventListener('pointerdown',outside);document.removeEventListener('course-citation-open',switchPreview)}
  },[open,id])
  return <span className="source-preview" ref={host} onPointerEnter={e=>{if(e.pointerType==='mouse'&&!document.querySelector('.source-preview:focus-within'))show()}} onPointerLeave={e=>{if(e.pointerType==='mouse'&&!host.current?.contains(document.activeElement))setOpen(false)}} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))setOpen(false)}} onKeyDown={e=>{if(e.key==='Escape'){trigger.current?.focus();setOpen(false)}}}>
    <button className="inline-source" ref={trigger} aria-expanded={open} aria-controls={id} onClick={show} onFocus={show}>{children}</button>
    {open&&<span className="citation-pop" id={id}><strong>{source.name} · 第 {source.page_start} 页</strong><span>{source.excerpt||source.text}</span><button onClick={()=>{trigger.current?.focus();onSource(source)}}>打开课件原页 ↗</button></span>}
  </span>
}
