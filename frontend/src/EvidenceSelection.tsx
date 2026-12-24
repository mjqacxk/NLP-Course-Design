import {useEffect, useState} from 'react'

type Study = {state:string;protocol_id?:string;model_requests:number;course_gold_modified:boolean;
  study:{development?:{n:number};external_validation?:{n:number;methods:Record<string,{joint_supporting_paragraph_hit_at_2:number;supporting_paragraph_recall_at_2:number}>};
    primary_comparison?:{mean_difference:number;cluster_ci95:number[]|null;wins:number;ties:number;losses:number;clusters:number};
    component_improvement_supported?:boolean;lightrag_end_to_end_improvement_confirmed?:boolean};
  course_replay:{summary:Record<string,{n:number;mean_draft_page_coverage:number}>};
  cases:{id:string;question:string;delta:number;type:string}[];
  selected:{raw:{question:string;gold_documents:string[];supporting_facts:[string,number][];rankings:Record<string,string[]>};documents:{id:string;title:string;text:string;sentences:string[]}[]}|null}
const names:Record<string,string>={bm25:'BM25',title_bm25:'标题加权 BM25',exact_title:'精确标题对照',facet_only:'仅实体覆盖消融',facet_bridge:'实体覆盖 + 一跳来源',official_graph:'原图谱',dense_quota_control:'稠密补位对照',alias_provenance:'同义来源补齐'}

export function EvidenceSelection() {
  const [value,setValue]=useState<Study>()
  const [error,setError]=useState('')
  const [selected,setSelected]=useState('')
  const [busy,setBusy]=useState(false)
  async function load(id='') {
    setBusy(true);setError('')
    try {
      const response=await fetch('/api/research/evidence-selection'+(id?'?question_id='+encodeURIComponent(id):''),{cache:'no-store'})
      if(!response.ok)throw new Error('外部证据实验读取失败（HTTP '+response.status+'）')
      setValue(await response.json())
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false)}
  }
  useEffect(()=>{void load()},[])
  return <article className="panel research-diagnostics">
    <h2>来源选择器：外部人工标注验证</h2>
    {error&&<p className="quality-error" role="alert">{error}</p>}
    {!value&&!error&&<p role="status">正在读取实验记录…</p>}
    {value&&<>
      <p>{value.state==='complete'?'已完成':value.state==='prepared'?'协议已冻结，待完成验证':'尚未准备'} · 本实验模型调用 {value.model_requests} 次</p>
      <p>HotpotQA 提供候选段落及人工支持事实。此处评价段落选择；课程 Gold 和完整 LightRAG 问答效果另行验证。</p>
      {value.study.external_validation&&<>
        <p>开发 {value.study.development?.n??0} 题 · 外部验证 {value.study.external_validation.n} 题</p>
        <div className="table-scroll"><table><thead><tr><th>方法</th><th>两段均命中</th><th>支持段落覆盖</th></tr></thead>
          <tbody>{Object.entries(value.study.external_validation.methods).map(([method,row])=><tr key={method}>
            <td>{names[method]||method}</td><td>{(100*row.joint_supporting_paragraph_hit_at_2).toFixed(1)}%</td>
            <td>{(100*row.supporting_paragraph_recall_at_2).toFixed(1)}%</td></tr>)}</tbody></table></div>
        {value.study.primary_comparison&&<p>相对精确标题对照：{(100*value.study.primary_comparison.mean_difference).toFixed(2)} 个百分点；
          {value.study.primary_comparison.cluster_ci95&&`95% 区间 [${value.study.primary_comparison.cluster_ci95.map(n=>(100*n).toFixed(2)).join(', ')}]；`}
          {value.study.primary_comparison.wins} 胜 / {value.study.primary_comparison.ties} 平 / {value.study.primary_comparison.losses} 负。</p>}
        <p>{value.study.component_improvement_supported?'该任务上的组件收益得到支持，完整课程问答迁移仍待验证。':'尚未确认该任务上的组件收益。'}</p>
        <label>查看全部胜负案例 <select value={selected} disabled={busy} onChange={event=>{setSelected(event.target.value);void load(event.target.value)}}>
          <option value="">选择案例</option>{value.cases.map(row=><option key={row.id} value={row.id}>{row.delta>0?'胜':'负'} · {row.question}</option>)}</select></label>
        {value.selected&&<details open><summary>{value.selected.raw.question}</summary>
          <p>人工支持段落：{value.selected.raw.gold_documents.join('；')}</p>
          <ul>{value.selected.raw.supporting_facts.map(([title,index])=><li key={title+'-'+index}>{title} · 句 {index+1}：{value.selected?.documents.find(doc=>doc.id===title)?.sentences[index]??'原句待读取'}</li>)}</ul>
          {Object.entries(value.selected.raw.rankings).map(([method,titles])=><p key={method}>{names[method]||method}：{titles.join('；')}</p>)}
          {value.selected.documents.map(doc=><details key={doc.id}><summary>{doc.title}</summary><p>{doc.text}</p></details>)}
        </details>}
      </>}
      <details><summary>课程旧结果的事后重放</summary>{Object.entries(value.course_replay.summary).map(([method,row])=><p key={method}>{names[method]||method}：{(100*row.mean_draft_page_coverage).toFixed(2)}%（{row.n} 道开发题）</p>)}
        <p>未生成新答案、未修改生产图谱；同义来源补齐仍须与简单稠密补位对照比较。</p></details>
      <button className="text-button" disabled={busy} onClick={()=>void load(selected)}>刷新实验记录</button>
    </>}
  </article>
}
