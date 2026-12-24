export type ReviewFilters = {
  queue: string
  category: string
  content: string
  evidence: string
}

export function matchesReview(
  row: {category: string; recommended: boolean; review_status: string; research?: {content_type: string; evidence_types: string[]} | null},
  filter: ReviewFilters,
) {
  const answerable = row.category !== 'unanswerable'
  const inQueue = {
    recommended: row.recommended,
    pending: answerable && row.review_status === 'pending',
    answerable,
    reserve: answerable && !row.recommended,
    refusal: !answerable,
    approved: row.review_status === 'approved',
  }[filter.queue]
  return !!inQueue
    && (!filter.category || row.category === filter.category)
    && (!filter.content || row.research?.content_type === filter.content)
    && (!filter.evidence || !!row.research?.evidence_types.includes(filter.evidence))
}

export function selectReview<T extends {id: string}>(rows: T[], selectedId?: string) {
  return rows.find(row => row.id === selectedId) ?? rows[0]
}

export function sourceId(source: {document_id: string; page: number}) {
  return `${source.document_id}:${source.page}`
}

export function reconcileDraft<T extends {revision: number; material_version: string}>(
  sent: T, current: T | undefined, saved: T,
) {
  if (current === sent) return undefined
  if (current && current.revision === sent.revision && current.material_version === sent.material_version) {
    return {...current, revision: saved.revision}
  }
  return current
}
