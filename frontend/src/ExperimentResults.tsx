import {useState} from 'react'

type Run = {id:string;summary:Record<string,Record<string,number|null>>}
const metrics = [{id:'token_f1',label:'词面 F1'},{id:'recall_at_k',label:'页召回率'},{id:'elapsed_s',label:'延迟 / 秒'},{id:'input_tokens',label:'输入 Token'}]
export function ExperimentResults({runs}:{runs:unknown[]}) {
  const observed=runs.filter((r):r is Run=>!!r&&typeof r==='object'&&'summary' in r)
  const [selected,setSelected]=useState(''),[metric,setMetric]=useState('token_f1')
  const run=observed.find(r=>r.id===selected)||observed[0]
  if(!run)return null
  const rows=Object.entries(run.summary)
  const values=rows.map(([,r])=>r[metric]).filter((v):v is number=>v!==null&&v!==undefined)
  const maximum=metric==='token_f1'||metric==='recall_at_k'?1:Math.max(...values,1)*1.1
  return <div className="experiment-chart"><select aria-label="选择实验运行" value={run.id} onChange={e=>setSelected(e.target.value)}>{observed.map(r=><option key={r.id}>{r.id}</option>)}</select><div className="metric-tabs">{metrics.map(m=><button key={m.id} className={metric===m.id?'selected':''} onClick={()=>setMetric(m.id)}>{m.label}</button>)}</div>{rows.map(([mode,row])=><div className="metric-row" key={mode}><strong>{mode.toUpperCase()}</strong><div>{row[metric]!=null&&<span style={{width:`${Math.max(0,row[metric]!/maximum*100)}%`}}/>}</div><span>{row[metric]==null?'未测量':row[metric]!.toFixed(metric.includes('tokens')?0:3)}</span></div>)}<p>仅展示实际记录的成功查询均值。词面重叠不等于语义准确率；有效样本数与失败记录见实验报告。</p></div>
}
