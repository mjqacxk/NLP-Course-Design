import {CitationPreview} from './CitationPreview'
import {memo} from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import type {CourseSource as Source} from './SourceViewer'
import {linkCourseCitations, resolveCitation} from './citationLinks'

export default memo(function MarkdownContent({text,sources,onSource}:{text:string;sources?:Source[];onSource?:(s:Source)=>void}){
  const rendered=linkCourseCitations(text,sources).replace(/^(-\s+\[\d+\]\s+)([0-9a-f]{24,64})\s*$/gm,(original,prefix,id)=>{
    const source=sources?.find(s=>s.document_id===id)
    return source?prefix+source.name:original
  })
  return <ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{
    a:({href,children})=>{
      const source=resolveCitation(href,sources)
      return source&&onSource?<CitationPreview source={source} onSource={onSource}>{children}</CitationPreview>:<a href={source?.url??href} target="_blank" rel="noreferrer">{children}</a>
    }
  }}>{rendered}</ReactMarkdown>
})
