import type {CourseSource} from './SourceViewer'

export function citationHref(source:CourseSource) {
  return source.url + (source.citation_id ? '&span=' + source.citation_id : '')
}

export function resolveCitation(href:string|undefined, sources:CourseSource[] = []) {
  return sources.find(source => citationHref(source) === href) || sources.find(source => source.url === href)
}

export function linkCourseCitations(text:string, sources:CourseSource[] = []) {
  return text.replace(
    /\[SOURCE\s+document=([^\s\]]+)\s+pages=(\d+)-(\d+)(?:\s+span=([a-f\d]{24}))?[^\]]*\]/g,
    (original, id, start, end, span) => {
      const source = sources.find(source =>
        source.document_id === id && source.page_start === Number(start) &&
        source.page_end === Number(end) && (!span || source.citation_id === span))
      if (!source) return original
      const href = span ? citationHref(source) : source.url
      return `[PDF 第 ${start} 页](${href})`
    },
  )
}
