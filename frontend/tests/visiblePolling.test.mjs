import test from 'node:test'
import assert from 'node:assert/strict'
import {startVisiblePolling} from '../src/visiblePolling.ts'

function fixture(){
  const visibility=new EventTarget()
  visibility.hidden=false
  const timers=new Map()
  let serial=0
  return {visibility,timers,
    schedule:(callback)=>{timers.set(++serial,callback);return serial},
    cancel:id=>timers.delete(id),
    fire(){const [id,callback]=timers.entries().next().value;timers.delete(id);callback()},
    visible(value){visibility.hidden=!value;visibility.dispatchEvent(new Event('visibilitychange'))},
  }
}
const flush=async()=>{await Promise.resolve();await Promise.resolve()}

test('hidden tabs stop polling and visibility restoration refreshes immediately',async()=>{
  const env=fixture();let calls=0
  const stop=startVisiblePolling(async()=>{calls++},30000,env)
  assert.equal(env.timers.size,1)
  env.visible(false);assert.equal(env.timers.size,0)
  env.visible(true);assert.equal(calls,1)
  await flush();assert.equal(env.timers.size,1)
  stop();assert.equal(env.timers.size,0)
  env.visible(false);env.visible(true);assert.equal(calls,1)
})

test('slow status requests never overlap, including after a tab switch',async()=>{
  const env=fixture();let finish,calls=0
  const stop=startVisiblePolling(()=>{calls++;return new Promise(resolve=>{finish=resolve})},30000,env)
  env.fire();assert.equal(calls,1);assert.equal(env.timers.size,0)
  env.visible(false);env.visible(true)
  assert.equal(calls,1)
  finish();await flush();assert.equal(env.timers.size,1)
  stop()
})

test('stopping during an active request prevents a new timer',async()=>{
  const env=fixture();let finish
  const stop=startVisiblePolling(()=>new Promise(resolve=>{finish=resolve}),30000,env)
  env.fire();stop();finish();await flush()
  assert.equal(env.timers.size,0)
})
