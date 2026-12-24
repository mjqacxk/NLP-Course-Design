import {useEffect,useState} from 'react'
import {startVisiblePolling} from './visiblePolling'

type Experiment={state:string;version?:string;spot_review?:{cases:number;answers:number;conclusion:string};result?:{questions:number;reviewed?:number;verdicts?:Record<string,number>;literal_failure_ids?:string[];completed?:Record<string,number>;totals?:Record<string,Record<string,number>>;summary?:Record<string,Record<string,number>>}}
type State={audit:Experiment;packing:Experiment;reader:Experiment}
type FollowupStudy={version:string;verified?:boolean;n?:number;summary:Record<string,Record<string,number>|number>;rules?:Record<string,Record<string,number>>}
type Followup=Record<string,FollowupStudy>
const names:Record<string,string>={naive:'普通文本检索',hybrid:'图谱优先打包',original_first:'原文优先＋图谱',original_only:'仅保留原文',reserved_2000:'原文 2000＋图谱',bge:'纯 BGE',production:'实际课程问答',facet_current:'当前检索＋分项回答',facet_split:'拆分检索＋分项回答'}
const status=(x?:Experiment)=>!x?'正在读取':({invalid:'记录不一致，请查看校验明细',pending:'无归档结果',running:'执行中',finished:'已完成记录校验'}[x?.state||'pending'])

function ReaderComparison({study}:{study:FollowupStudy}) {
  const whole = study.summary.whole
  const split = study.summary.facet_split_pages
  if (typeof whole !== 'object' || typeof split !== 'object' || !whole.n || !split.n) return null

  const methods = [
    {name:'整问', row:whole, style:'baseline'},
    {name:'拆分检索＋分项', row:split, style:'split'},
  ]
  return <section className="reader-comparison" aria-label="同预算读者对照">
    <div className="reader-comparison-header">
      <div><h3>同预算读者对照</h3><p>{whole.n} 道跨课件题 · 最多 4 页证据 · 原文 2800 token · 输出 512 token</p></div>
      <a className="secondary-link" href="/api/research/course-followup" target="_blank" rel="noreferrer">查看实验记录</a>
    </div>
    <div className="reader-comparison-grid">
      {[{key:'all_packed',label:'参考页完整进入上下文'},{key:'all_cited',label:'回答完整引用参考页'}].map(metric=>(
        <section className="reader-comparison-metric" key={metric.key}>
          <h4>{metric.label}</h4>
          {methods.map(method=>{
            const count=method.row[metric.key]??0
            return <div className="reader-comparison-row" key={method.style}>
              <span>{method.name}</span>
              <span className={'reader-comparison-track '+method.style} aria-hidden="true">
                <span style={{width:`${count/method.row.n*100}%`}}/>
              </span>
              <strong>{count}/{method.row.n} 题</strong>
            </div>
          })}
        </section>
      ))}
    </div>
    <p>两项指标分别衡量参考页是否全部进入上下文，以及回答是否引用了全部参考页。拆分检索使用额外的问句检索提示。</p>
  </section>
}

export function BCProgress(){
 const [data,setData]=useState<State>(),[error,setError]=useState('')
 const [followup,setFollowup]=useState<Followup>({})
 useEffect(()=>{const c=new AbortController();fetch('/api/research/course-followup',{signal:c.signal}).then(async r=>{if(!r.ok)throw new Error('后续实验校验记录读取失败');setFollowup(await r.json())}).catch(e=>{if(e.name!=='AbortError')setError(e.message)});return()=>c.abort()},[])
 useEffect(()=>{const refresh=async()=>{try{const r=await fetch('/api/research/bc-review');if(!r.ok)throw new Error('审核记录读取失败');setData(await r.json());setError('')}catch(e){setError((e as Error).message)}};void refresh();return startVisiblePolling(refresh,15000)},[])
 return <section className="content-page bc-progress"><div className="panel"><h2>B＋C 联合审核</h2>
 <p>从 LightRAG 复现定位证据打包问题，再用课程问答检验改进是否有效。以下记录均来自实际本地执行。</p>
 {error&&<p role="alert">{error}</p>}
 {followup.course_reader_fair&&<ReaderComparison study={followup.course_reader_fair}/>}
 <h3>120 道课程题自主复核 · {status(data?.audit)}</h3>
 <p>自主 Silver：原文逐字核对、本地模型语义初审和公式原图复核。题目已用于开发，不能充当新的独立确认集或人工 Gold。</p>
 {data?.audit.result&&<p>语义初审 {data.audit.result.reviewed}/{data.audit.result.questions} · 原文核对异常 {data.audit.result.literal_failure_ids?.length??'—'} · {Object.entries(data.audit.result.verdicts||{}).map(([k,v])=>`${k}: ${v}`).join(' · ')}</p>}
 <h3>80 题证据打包消融 · {status(data?.packing)}</h3>
 <p>共用冻结检索结果、生成模型和 3000 token 上下文上限。旧题上的事后机制诊断；“词项＋引用”是代理指标，不等同于语义正确率。</p>
 <div className="quality-table-wrap"><table><thead><tr><th>方法</th><th>完成／总题数</th><th>词项命中</th><th>词项＋引用</th><th>参考证据入上下文</th></tr></thead><tbody>{Object.entries(data?.packing.result?.totals||{}).map(([key,r])=><tr key={key}><td>{names[key]||key}</td><td>{data?.packing.result?.completed?.[key]}/{data?.packing.result?.questions}</td><td>{r.answer_match}</td><td>{r.grounded_answer}</td><td>{r.gold_in_context}</td></tr>)}</tbody></table></div>
 <h3>27 道跨课件题：真实服务与分项回答 · {status(data?.reader)}</h3>
 <p>统一最多 4 页证据、2800 token 证据预算及 1024 token 输出上限。“得分点齐全”为同模型初审，须结合原文判断。本轮候选已结项，保留为实验对照。</p>
 {data?.reader.spot_review&&<p>助手另查 {data.reader.spot_review.cases} 题、{data.reader.spot_review.answers} 份答案：{data.reader.spot_review.conclusion}</p>}
 <div className="quality-table-wrap"><table><thead><tr><th>方法</th><th>完成／总题数</th><th>证据齐全</th><th>引用齐全</th><th>得分点齐全</th><th>缺失评判</th></tr></thead><tbody>{Object.entries(data?.reader.result?.summary||{}).map(([key,r])=><tr key={key}><td>{names[key]||key}</td><td>{data?.reader.result?.completed?.[key]}/{data?.reader.result?.questions}</td><td>{r.all_packed}</td><td>{r.all_cited}</td><td>{r.all_points_by_judge}</td><td>{r.grade_missing}</td></tr>)}</tbody></table></div>
 <p><a className="secondary-link" href="/api/research/bc-review" target="_blank" rel="noreferrer">查看汇总与校验 JSON</a></p>
 {followup.course_reader_fair&&<><h3>同预算读者对照 · 27 题</h3><p>所有方法最多 4 页、2800 token 原文和 512 token 输出。同页分项与整问输入完全相同。拆分检索另加问句检索提示。</p><div className="quality-table-wrap"><table><thead><tr><th>方法</th><th>题数</th><th>参考页入上下文</th><th>参考页全引用</th><th>失败</th></tr></thead><tbody>{Object.entries(followup.course_reader_fair.summary).map(([key,r])=>typeof r==='object'&&<tr key={key}><td>{{whole:'整问',facet_same_pages:'同页分项',facet_split_pages:'拆分检索＋分项'}[key]||key}</td><td>{r.n}</td><td>{r.all_packed||0}</td><td>{r.all_cited||0}</td><td>{r.error||0}</td></tr>)}</tbody></table></div></>}
 {followup.course_line_reader&&<><h3>原文行号绑定与支持性复核</h3><p>沿用相同拆分证据页，每项按行号取原文，再由独立提示核对陈述。复核使用同一模型权重。</p><p>已绑定 {String(followup.course_line_reader.summary.bound_parts)} 项 · 复核放行 {String(followup.course_line_reader.summary.approved_parts)} 项 · 两处参考页全引用 {String(followup.course_line_reader.summary.line_checked_all_cited||0)}/27</p></>}
 {followup.course_bridge_validation&&<><h3>六道串联规则与删证据实验</h3><p>固定原文下，串联 BPE、哈夫曼、字符监督、独热码和二元历史规则。完整、删第一条、删第二条和全空分别运行。六题共享三种模板。</p><div className="quality-table-wrap"><table><thead><tr><th>条件</th><th>模型原始作答</th><th>模型原始答对</th><th>规则组件答对</th><th>规则组件保留缺口</th></tr></thead><tbody>{Object.entries(followup.course_bridge_validation.summary).map(([key,r])=>typeof r==='object'&&<tr key={key}><td>{{both:'完整原文',only_first:'仅第一条',only_second:'仅第二条',none:'无原文'}[key]||key}</td><td>{r.raw_attempt||0}/6</td><td>{r.raw_correct||0}/6</td><td>{followup.course_bridge_validation.rules?`${followup.course_bridge_validation.rules[key]?.correct||0}/6`:'—'}</td><td>{followup.course_bridge_validation.rules?`${followup.course_bridge_validation.rules[key]?.withheld||0}/6`:'—'}</td></tr>)}</tbody></table></div><p>规则组件使用显式输入字段，题库页面可修改数值、字符和词表试算。</p></>}
 {followup.paper_equal_supplement&&<><h3>相同长度的原文与图谱补充</h3><p>{followup.paper_equal_supplement.n} 道旧题，共用首段原文。两组补充正文均为 192 个本地模型 token，包装字段另计。</p><table><thead><tr><th>补充方式</th><th>短语命中</th><th>短语＋原文引用</th></tr></thead><tbody>{Object.entries(followup.paper_equal_supplement.summary).map(([key,r])=>typeof r==='object'&&<tr key={key}><td>{key==='text_supplement'?'原文':'图谱描述'}</td><td>{r.answer_match}</td><td>{r.grounded_answer}</td></tr>)}</tbody></table></>}
 {Object.keys(followup).length>0&&<p>{Object.values(followup).every(r=>r.verified)?'已对照冻结请求、原始响应与评分规则完成复算。':'部分版本尚无完整复算记录。'} <a className="secondary-link" href="/api/research/course-followup" target="_blank" rel="noreferrer">后续实验结果 JSON</a></p>}
 </div></section>
}
