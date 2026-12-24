import {useState} from 'react'
import stats from '../../research/course_split_confirmation/summary.json'
import reader from '../../research/course_split_confirmation/answer_summary.json'
import protocol from '../../research/course_split_confirmation/protocol.json'
import results from '../../research/course_split_confirmation/retrieval.json'

const names={joint_dense:'整题向量检索',split_dense:'拆问向量检索',joint_fusion:'整题词项与向量融合',split_fusion:'拆问词项与向量融合',split_graph_fusion:'拆问融合并加入图谱'}
type Method=keyof typeof names

export function SplitRetrievalStudy({onSemanticQuestion}:{onSemanticQuestion:(question:string)=>void}){
  const [filter,setFilter]=useState('all')
  const rows=results.filter(r=>{const change=Number(r.hits.split_dense===2)-Number(r.hits.joint_dense===2);return filter==='all'||String(change)===filter})
  return <details className="panel"><summary>跨讲拆问实验 · 四页内找齐两处依据</summary>
    <p>从课程题库选出 140 个不同来源页，每页只用一次，排除上一轮 36 题涉及的指定页。把不同讲次的两个问题配成 70 题。所有方法从同一索引返回四页；拆问需要编码两段查询，整题只需编码一段。</p>
    <table><thead><tr><th>检索方法</th><th>两页都找齐 / 70</th><th>命中指定页 / 140</th></tr></thead><tbody>{(Object.keys(names) as Method[]).map(k=><tr key={k}><td>{names[k]}</td><td>{stats.both[k]}</td><td>{stats.individual[k]}</td></tr>)}</tbody></table>
    <p>预设主对照中，拆问向量检索有 {stats.wins} 题改善、{stats.losses} 题退步、{stats.ties} 题持平。配对双侧精确符号检验 p = {stats.sign_p.toPrecision(3)}。实验适用范围为题库构造、明确列出两个子问题的跨讲查询。</p>
    <h3>答案与引用</h3><p>检索前固定抽取 12 题。两组均用本地 Qwen3-4B，同一回答提示、每页最多 480 token、输出上限 240 token。单一 AI 评阅者在隐藏方法名后评价子答案，再按指定页自动核对引用。</p>
    <table><thead><tr><th>方法</th><th>正确子项 / 24</th><th>整题答对 / 12</th><th>答对且逐项引对 / 12</th></tr></thead><tbody>{(['joint_dense','split_dense'] as const).map(k=><tr key={k}><td>{names[k]}</td><td>{reader[k].correct_fields}</td><td>{reader[k].both_correct}</td><td>{reader[k].both_correct_and_cited}</td></tr>)}</tbody></table>
    <details><summary>逐题核对检索页码</summary><label>筛选结果 <select value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">全部</option><option value="1">改善</option><option value="-1">退步</option><option value="0">持平</option></select></label>{rows.map(r=>{
      const parts=protocol.cases.find(q=>q.id===r.id)!.parts
      const pages=(keys:string[])=>keys.map(k=>{const [chapter,page]=k.split(',');return '第'+chapter+'讲 p.'+page}).join('、')
      return <details key={r.id}><summary>{r.id}. {parts[0].question} {parts[1].question}</summary><p>指定依据：{pages(parts.map(p=>p.page))}</p><p>整题：{pages(r.arms.joint_dense)}</p><p>拆问：{pages(r.arms.split_dense)}</p><button className="secondary-link" onClick={()=>onSemanticQuestion(parts.map((part,i)=>'（'+(i+1)+'）'+part.question).join('\n'))}>在课程问答中复查</button></details>
    })}</details>
  </details>
}
