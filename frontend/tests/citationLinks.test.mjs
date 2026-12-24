import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {transpileModule} from 'typescript'

const source = readFileSync(new URL('../src/citationLinks.ts', import.meta.url), 'utf8')
const compiled = transpileModule(source, {compilerOptions:{target:9,module:99}}).outputText
const {linkCourseCitations, resolveCitation} = await import('data:text/javascript;base64,' + Buffer.from(compiled).toString('base64'))

test('two citations on one PDF page open their respective original excerpts', () => {
  const page = {document_id:'doc',page_start:8,page_end:8,url:'/api/documents/doc/file#page=8'}
  const first = {...page,citation_id:'a'.repeat(24),excerpt:'first passage'}
  const second = {...page,citation_id:'b'.repeat(24),excerpt:'second passage'}
  const text = `One [SOURCE document=doc pages=8-8 span=${first.citation_id}] Two [SOURCE document=doc pages=8-8 span=${second.citation_id}]`
  const markdown = linkCourseCitations(text,[first,second])
  assert.ok(markdown.includes('&span='+second.citation_id))
  const hrefs = [...markdown.matchAll(/\]\(([^)]+)\)/g)].map(match=>match[1])
  assert.equal(resolveCitation(hrefs[0],[first,second]),first)
  assert.equal(resolveCitation(hrefs[1],[first,second]),second)
})

test('historical page references stay usable and an unknown span never borrows another excerpt', () => {
  const source = {document_id:'doc',page_start:8,page_end:8,url:'/api/documents/doc/file#page=8'}
  assert.equal(linkCourseCitations('[SOURCE document=doc pages=8-8]',[source]),'[PDF 第 8 页]('+source.url+')')
  const unknown = '[SOURCE document=doc pages=8-8 span='+'f'.repeat(24)+']'
  assert.equal(linkCourseCitations(unknown,[source]),unknown)
})
