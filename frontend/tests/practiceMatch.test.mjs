import test from 'node:test'
import assert from 'node:assert/strict'
import {practiceIndex} from '../src/practiceMatch.ts'

const page=(document_id,page_start)=>({document_id,page_start})
const question=(id,text,source)=>({id,question:text,answer:'参考答案',sources:{P1:source}})
const bank=[question('gate','长短时记忆网络的输出门怎样控制信息流？',page('a',3)),
  question('term','课程中的术语是什么？',page('a',3)),
  question('other','输出门控制什么？',page('b',3))]
test('中文改写和稀有词能区分同页练习',()=>{
  assert.equal(practiceIndex(bank)('记忆网络靠输出门怎样控制信息？',[page('a',3)])?.id,'gate')
})
test('没有来源交集时不会推荐无关章节',()=>{
  assert.equal(practiceIndex(bank)('输出门控制什么？',[page('c',3)]),undefined)
})
test('重做与用户问题完全相同的题不会被推荐',()=>{
  const only=[bank[0]]
  assert.equal(practiceIndex(only)(only[0].question,[page('a',3)]),undefined)
})
