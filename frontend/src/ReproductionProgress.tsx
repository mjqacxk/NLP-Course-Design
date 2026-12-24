import {useEffect, useRef, useState} from 'react'

type State={milestones:{id:string;title:string;status:string}[];
  alignment:{conditions?:{item:string;state:string;local:string}[]};
  preflight:{id?:string;graph_documents_indexed?:number;documents_planned?:number;graph_entities?:number|null;graph_relations?:number|null;
    query_records?:number;dense?:{documents?:number};usage?:{requests:number;states:Record<string,number>}};
  graphrag:{state?:string;entities?:number;relations?:number;communities?:number};rq:{state?:string};
  pipeline:{state?:string;current_stage?:string;error?:string};query_profile:{with_original_chunks?:number};
  audit:{valid_format_and_citation_identity?:number;answer_tasks?:number};representative:{complete?:boolean;selected_chunks?:number};
  local_validation:{local_execution_ready?:boolean;recovery_extra_requests?:number};
  public_indexes:{domain:string;kind:string;indexed_chunks:number;selected_chunks:number;state:string}[];
  validation_cohort:{n?:number;shared_documents?:number};validation_study:{graph_documents?:number;dense_documents?:number;outcomes?:number;answer_tasks_planned?:number};
  scheduler:{state?:string;current_stage?:string;error?:string};
  paper_questions:{questions?:number;planned?:number;domains?:Record<string,{document_summaries:number;questions:number}>};
  paper_study?:{planned_tasks?:number;finished_tasks?:number;failed_tasks?:number;complete?:boolean};
  paper_dispatch?:{ready_domains?:Record<string,boolean>};
  external_benchmark?:{resource_manifest_sha256?:string;external_cohort_selected?:boolean};
  secondary_model?:{upstream?:string;downloaded?:boolean;runtime_verified?:boolean};
  independent_confirmation?:{analysis_preregistered?:boolean;final_candidate_frozen?:boolean;planned_primary_questions?:number;
    execution_preparation?:{offline_validated?:boolean};
    studies?:{source:string;primary_outcomes:number;primary_planned:number;secondary_outcomes:number;secondary_planned:number}[]};
  course_transfer?:{source_id?:string;candidate_pages:number;textual_pages:number;drafting_pages:number;original_previews:number;
    reserved_refusal_pages:number;drafts_recorded:number;critics_recorded:number;answerable_silver_frozen:number;answerable_target:number;
    refusals_frozen:number;refusal_target:number;answers_recorded:number;answers_planned:number;grades_recorded:number;grades_planned:number;
    analysis_recorded:boolean;revision_required:boolean;state:string};
  graphrag_public_indexes:{domain:string;extracted_chunks:number;source_chunks:number;community_reports:number;complete:boolean}[];
  development_analysis:{complete?:boolean;primary_comparisons?:{simple_title?:{mean_difference:number;ci97_5:number[]}};
    citation_support_noninferiority?:{pairs?:{simple_title?:{mean_difference:number}}}}}

export function ReproductionProgress(){
  const [data,setData]=useState<State>()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [checkedAt,setCheckedAt]=useState('')
  const inFlight=useRef(false)
  async function refresh(){
    if(inFlight.current)return
    inFlight.current=true
    setBusy(true);setError('')
    try{
      const response=await fetch('/api/research/completion',{cache:'no-store'})
      if(!response.ok)throw new Error('复现进度读取失败（HTTP '+response.status+'）')
      setData(await response.json())
      setCheckedAt(new Date().toLocaleTimeString('zh-CN'))
    }catch(cause){setError((cause as Error).message)}finally{setBusy(false);inFlight.current=false}
  }
  useEffect(()=>{void refresh();const timer=window.setInterval(()=>{if(document.visibilityState==='visible')void refresh()},20000);return()=>window.clearInterval(timer)},[])
  return <article className="panel research-diagnostics" id="reproduction-progress">
    <h2>论文复现与改进：执行进度</h2>
    <p>小语料预演、完整语料实验、算法确认和课程迁移分别验收。任务进度与最终效果分别展示。</p>
    <button className="text-button" disabled={busy} onClick={()=>void refresh()}>刷新复现进度</button>
    {checkedAt&&<span className="muted"> 最近读取 {checkedAt} · 页面可见时每20秒更新</span>}
    {error&&<p role="alert" className="quality-error">{error}</p>}
    {!data&&!error&&<p role="status">正在读取冻结配置与本地记录…</p>}
    {data&&<>
      <p role="status">本地向量文档 {data.preflight.dense?.documents??0}/200 · 共享图谱文档 {data.preflight.graph_documents_indexed??0}/{data.preflight.documents_planned??200} · 实体 {data.preflight.graph_entities??'待生成'} / 关系 {data.preflight.graph_relations??'待生成'} · 检索记录 {data.preflight.query_records??0}</p>
      <p>小规模预演：{data.pipeline.state==='complete'?'已完成':data.pipeline.current_stage??'等待执行'}。五模式带原文的记录 {data.query_profile.with_original_chunks??0}/25；答案格式与引用编号通过 {data.audit.valid_format_and_citation_identity??0}/{data.audit.answer_tasks??25}；完整长度Chunk预演 {data.representative.complete?'已完成':'待完成'}。</p>
      {data.pipeline.error&&<p role="alert" className="quality-error">{data.pipeline.error}</p>}
      <p>当前预演账本 {data.preflight.usage?.requests??0} 次请求（含已校验复用），云端 0 次。请求成功不代表答案正确；最终效果另做独立检验。</p>
      <p>本地五方法预检：{data.local_validation.local_execution_ready?'已通过真实运行与恢复检查':'执行中'}。新验证题 {data.validation_cohort.n??0} 道，共享原文 {data.validation_cohort.shared_documents??0} 段；图谱已建 {data.validation_study.graph_documents??0} 段，向量已建 {data.validation_study.dense_documents??0} 段，回答 {data.validation_study.outcomes??0}/{data.validation_study.answer_tasks_planned??1800}。最终主测试尚未完成。</p>
      {data.public_indexes.length>0&&<details><summary>四域共享索引实际进度</summary>{data.public_indexes.map(row=><p key={row.domain+row.kind}>{row.domain} · {row.kind} · {row.indexed_chunks}/{row.selected_chunks} Chunk · {row.state==='complete'?'已完整构建':row.state==='failed'?'执行失败，记录保留':'构建中'}</p>)}</details>}
      <p>再生成综合题 {data.paper_questions?.questions??0}/{data.paper_questions?.planned??500}；文档主题摘要 {Object.values(data.paper_questions?.domains??{}).reduce((n,row)=>n+row.document_summaries,0)}/177。它们与原论文原题、人工事实金标准分别记录。</p>
      <p>正式复现任务 {data.paper_study?.finished_tasks??0}/{data.paper_study?.planned_tasks??17500}，其中失败 {data.paper_study?.failed_tasks??0} 项。任务包含答案、双顺序评判和单列受控比较，并非模型调用次数；{data.paper_study?.complete?'全部任务已记录，结果另行核验':'完整实验尚未完成'}。</p>
      {data.paper_dispatch?.ready_domains&&<details><summary>正式实验的领域准备状态</summary>{Object.entries(data.paper_dispatch.ready_domains).map(([domain,ready])=><p key={domain}>{domain} · {ready?'题集和三类完整共享索引已就绪':'等待完整题集及 LightRAG、纯文本和 GraphRAG 索引'}</p>)}</details>}
      <p>外部验证资源：2WikiMultiHopQA {data.external_benchmark?.resource_manifest_sha256?'官方数据、别名和评测脚本已取得':'待取得'}，{data.external_benchmark?.external_cohort_selected?'题集已选定':'尚未选定外部题集'}。第二模型 {data.secondary_model?.upstream??'待选择'}：{data.secondary_model?.downloaded?'权重已取得':'待下载'}，{data.secondary_model?.runtime_verified?'运行预检已通过':'运行预检待完成'}。</p>
      <p>独立确认：{data.independent_confirmation?.analysis_preregistered?'统计与选题规则已预注册':'统计规则待冻结'}；{data.independent_confirmation?.final_candidate_frozen?`最终候选已冻结，主测试计划${data.independent_confirmation.planned_primary_questions}题`:'最终候选尚未冻结，完成200题验证后再确定主测试规模'}。新测试不用于选择算法参数。</p>
      {data.independent_confirmation?.execution_preparation?.offline_validated&&<p>独立实验执行器已通过离线检查：共享语料、九方法、第二阅读器、断点恢复与独立重算已准备。真实实验进度单列，不把执行器检查当作算法有效性结果。</p>}
      {(data.independent_confirmation?.studies??[]).map(row=><p key={row.source}>{row.source} 独立确认 · 主阅读器 {row.primary_outcomes}/{row.primary_planned} · 第二阅读器 {row.secondary_outcomes}/{row.secondary_planned} 份结果已记录，正确率与效果区间另行重算。</p>)}
      {data.course_transfer?.source_id&&<details><summary>中文课程迁移 · {data.course_transfer.answerable_silver_frozen}/{data.course_transfer.answerable_target} 道可答题已冻结</summary>
        <p>从 {data.course_transfer.candidate_pages} 张候选课件页筛出 {data.course_transfer.textual_pages} 张文本检索页，其中 {data.course_transfer.drafting_pages} 张用于出题；已保留 {data.course_transfer.original_previews} 张原页预览。</p>
        <p>自主审核 Silver 题集：可答题 {data.course_transfer.answerable_silver_frozen}/{data.course_transfer.answerable_target}，单列拒答题 {data.course_transfer.refusals_frozen}/{data.course_transfer.refusal_target}。拒答题测试指定页未入库，不计入可答题准确率。</p>
        <p>草稿 {data.course_transfer.drafts_recorded} · 审核记录 {data.course_transfer.critics_recorded} · 问答结果 {data.course_transfer.answers_recorded}/{data.course_transfer.answers_planned} · 评分记录 {data.course_transfer.grades_recorded}/{data.course_transfer.grades_planned}。{data.course_transfer.analysis_recorded?'已重算课程迁移指标。':data.course_transfer.revision_required?'审核结果不足以冻结题集，需修订出题方案。':data.course_transfer.state==='source_materials_ready'||data.course_transfer.state==='waiting_for_validation'||data.course_transfer.state==='waiting_for_selected_candidate'?'完成公开验证并冻结候选后开始出题。':'按冻结方案执行。'}</p>
      </details>}
      {(data.graphrag_public_indexes??[]).length>0&&<details><summary>完整 GraphRAG 基线进度</summary>{data.graphrag_public_indexes.map(row=><p key={row.domain}>{row.domain} · 原文抽取 {row.extracted_chunks}/{row.source_chunks} · 社区报告 {row.community_reports} · {row.complete?'索引已完整验收':'执行中'}</p>)}</details>}
      {data.development_analysis?.complete&&data.development_analysis.primary_comparisons?.simple_title&&<p>20道已暴露开发题：候选相对简单修复的F1差值 {(data.development_analysis.primary_comparisons.simple_title.mean_difference*100).toFixed(2)} 个百分点，97.5%区间 [{data.development_analysis.primary_comparisons.simple_title.ci97_5.map(x=>(x*100).toFixed(2)).join(', ')}]；引用支持F1差值 {((data.development_analysis.citation_support_noninferiority?.pairs?.simple_title?.mean_difference??0)*100).toFixed(2)} 个百分点。尚未确认独立增益或引用非劣。</p>}
      {data.scheduler.state&&<p role="status">本地作业：{data.scheduler.current_stage} · {data.scheduler.state==='interrupted_process_missing'?'执行进程已退出，等待核对账本并恢复':data.scheduler.state}{data.scheduler.error?' · '+data.scheduler.error:''}</p>}
      <details><summary>六个里程碑</summary>{data.milestones.map(row=><p key={row.id}>{row.id} · {row.title} · {row.status==='complete'?'已验收':row.status==='running'?'执行中':'待完整验收'}</p>)}</details>
      <details><summary>原论文条件与本地偏离</summary>{data.alignment.conditions?.map(row=><p key={row.item}><strong>{row.item}</strong> · {row.state}：{row.local}</p>)}</details>
      <p>GraphRAG 小语料预检：{data.graphrag.state??'准备中'}；RQ-RAG 权重预检：{data.rq.state??'准备中'}。完整四域结果单独验收，精确发表版本与原始综合题仍待确认。</p>
    </>}
  </article>
}
