import {useEffect,useRef,useState} from 'react'
import type {CourseSource} from './SourceViewer'
import {createResponseGuard} from './requestState'
import {Calculator, RotateCw, Workflow} from 'lucide-react'

type Kind='bpe_huffman'|'char_onehot'|'bpe_bigram'
type Rule={label:string;text:string;source:CourseSource}
type Result={final:string;intermediate:Record<string,string|number>|null;sources:Record<string,Rule>;chain:string[];model_requests:number}
const examples:Record<Kind,Record<string,unknown>>={
 bpe_huffman:{pairs:{ab:3,bc:8,cd:5},weights:[7,10]},
 char_onehot:{sequence:'axpz',segment:'axp',vocabulary:'xpza'},
 bpe_bigram:{pairs:{ab:2,bc:9},prefix:'abc'},
}
export function CourseRuleLab({onSource}:{onSource:(s:CourseSource)=>void}){
 const [kind,setKind]=useState<Kind>('bpe_huffman'),[input,setInput]=useState(JSON.stringify(examples.bpe_huffman,null,2))
 const [rules,setRules]=useState<Record<string,Rule>>(),[result,setResult]=useState<Result>(),[error,setError]=useState(''),[busy,setBusy]=useState(false)
 const [availability,setAvailability]=useState<Partial<Record<Kind,{available:boolean;reason?:string}>>>({})
 const guard=useRef(createResponseGuard()),request=useRef<AbortController|null>(null)
 useEffect(()=>{const controller=new AbortController();fetch('/api/course-rules',{signal:controller.signal}).then(async r=>{if(!r.ok)throw new Error();return r.json()}).then(r=>{setAvailability(r.availability||{});if(r.available)setRules(r.rules);else setError(r.reason)}).catch(e=>{if(e.name!=='AbortError')setError('课程规则读取失败。')});return()=>{controller.abort();guard.current.invalidate();request.current?.abort()}},[])
 function invalidate(){guard.current.invalidate();request.current?.abort();setBusy(false);setResult(undefined);setError('')}
 function select(value:Kind){invalidate();setKind(value);setInput(JSON.stringify(examples[value],null,2))}
 async function calculate(){const revision=guard.current.next();const controller=new AbortController();request.current=controller;setBusy(true);setResult(undefined);setError('');try{const payload=JSON.parse(input);const r=await fetch('/api/course-rules/compute',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...payload,kind}),signal:controller.signal});const value=await r.json();if(!r.ok)throw new Error(typeof value.detail==='string'?value.detail:'检查输入字段和数据格式。');if(guard.current.current(revision))setResult(value)}catch(e){if(guard.current.current(revision)&&(e as Error).name!=='AbortError')setError((e as Error).message)}finally{if(guard.current.current(revision))setBusy(false)}}
 return <section className="panel rule-lab"><div className="rule-lab-top"><span><Workflow size={23}/></span><div><span className="eyebrow">TWO SOURCES · ONE REASONING CHAIN</span><h2>双来源规则实验室</h2><p>串联两条课件规则，在可修改的输入中观察中间量与结果。</p></div></div><div className="rule-lab-form"><div>
 <label>选择练习类型<select aria-label="规则练习类型" value={kind} onChange={e=>select(e.target.value as Kind)}><option value="bpe_huffman">BPE 选对 → 哈夫曼合并</option><option value="char_onehot">下一字符 → 独热标签</option><option value="bpe_bigram">BPE 合并 → 二元历史</option></select></label>
 <p>{kind==='bpe_huffman'?'pairs 填字符对频次，weights 填其他树的权重。最高频次与其他权重组成森林后，合并最小的两棵树。':kind==='char_onehot'?'sequence 填训练串，segment 填其中的输入片段，vocabulary 按指定字符顺序填写。标签为片段后的一个字符。':'prefix 填字符前缀，pairs 填相邻字符对频次。只合并一轮，再取最后一个 token 作为二元模型历史。'}</p>
 </div><div className="rule-lab-input"><span>输入数据 · JSON<button onClick={()=>select(kind)}><RotateCw size={12}/>恢复示例</button></span><textarea rows={8} aria-label="规则练习输入数据" value={input} onChange={e=>{invalidate();setInput(e.target.value)}}/></div></div>
 {availability[kind]?.available===false&&<p role="status">{availability[kind]?.reason}</p>}
 <div className="rule-lab-run"><button className="primary" disabled={busy||!rules||availability[kind]?.available===false} onClick={()=>void calculate()}><Calculator size={16}/>{busy?'正在计算…':'计算并核对来源'}</button><span>确定性规则计算 · 保留完整来源链</span></div>
 {error&&<p role="alert">{error}</p>}{result&&<div className="rule-result"><span className="eyebrow">COMPUTATION RESULT</span><h3>计算结果</h3><output>{result.final}</output><p>中间量 <code>{JSON.stringify(result.intermediate)}</code></p><p>本次模型请求 {result.model_requests}</p>{result.chain.map(key=><details key={key} open><summary>{result.sources[key].label}</summary><blockquote style={{whiteSpace:'pre-wrap'}}>{result.sources[key].text}</blockquote><button className="secondary-link" onClick={()=>onSource({...result.sources[key].source,excerpt:result.sources[key].text})}>查看课件原页 · PDF {result.sources[key].source.page_start}</button></details>)}</div>}
 </section>
}
