import test from 'node:test'
import assert from 'node:assert/strict'
import {matchesReview, reconcileDraft, selectReview, sourceId} from '../src/reviewState.ts'

const first = {id:'q1', category:'definition', recommended:true, review_status:'pending', research:{content_type:'definition',evidence_types:['single']}}
const second = {id:'q2', category:'comparison', recommended:true, review_status:'pending', research:{content_type:'comparison',evidence_types:['integration']}}
const filters = {queue:'recommended',category:'',content:'',evidence:''}

test('an empty filter has no actionable selection, and a mismatching selection moves to an eligible ID', () => {
  const all = [first,second]
  const empty = all.filter(row => matchesReview(row,{...filters,evidence:'multi_hop'}))
  assert.equal(selectReview(empty,'q1'),undefined)
  const next = all.filter(row => matchesReview(row,{...filters,content:'comparison'}))
  assert.equal(selectReview(next,'q1').id,'q2')
  assert.equal(selectReview(all,'q2').id,'q2')
})

test('a late save clears only its sent revision and retains later edits for that question', () => {
  const sent = {...first, revision:2, material_version:'v1', notes:'first edit'}
  const newer = {...sent, notes:'typed while saving'}
  assert.equal(reconcileDraft(sent,sent,{...sent,revision:3}),undefined)
  assert.deepEqual(reconcileDraft(sent,newer,{...sent,revision:3}),{...newer,revision:3})
  assert.equal(reconcileDraft(sent,undefined,{...sent,revision:3}),undefined)
  const conflicting = {...newer, material_version:'v2'}
  assert.equal(reconcileDraft(sent,conflicting,{...sent,revision:3}),conflicting)
  assert.notEqual(sourceId({document_id:'lecture-a',page:18}),sourceId({document_id:'lecture-b',page:18}))
})
