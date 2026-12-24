import test from 'node:test'
import assert from 'node:assert/strict'
import {saveCourseRequest,readCourseRequest,clearCourseRequest,createResponseGuard} from '../src/requestState.ts'

const storage=()=>{const data=new Map();return {getItem:k=>data.get(k)||null,setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k)}}
test('a request is recoverable before any server event and clearing removes the draft and ID',()=>{
 const s=storage(),request={request_id:'a'.repeat(32),question:'original question',retrieval:'course'}
 saveCourseRequest(s,request)
 assert.deepEqual(readCourseRequest(s),request)
 clearCourseRequest(s)
 assert.equal(readCourseRequest(s),undefined)
})
test('legacy pending IDs remain recoverable and malformed drafts do not break startup',()=>{
 const s=storage();s.setItem('course-pending-request','{');s.setItem('course-pending-run','b'.repeat(32))
 assert.equal(readCourseRequest(s).request_id,'b'.repeat(32))
})
test('an edited input or newer request cannot be overwritten by a late response',async()=>{
 const guard=createResponseGuard(),old=guard.next();let displayed
 let resolve;const late=new Promise(r=>{resolve=r}).then(value=>{if(guard.current(old))displayed=value})
 guard.invalidate();const current=guard.next();assert.equal(guard.current(current),true)
 resolve('old result');await late;assert.equal(displayed,undefined)
})
