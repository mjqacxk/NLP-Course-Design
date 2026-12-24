import {Network, Search, Sparkles} from 'lucide-react'

export type ModelState = {
  course_demo?:{enabled:boolean;ready:boolean;pages:number;model:string;embedding_model:string},
  chapter_graph?:{id:string;pages:number;nodes:number;edges:number},
  embedding:{provider:string;model:string;configured:boolean;connected:boolean;calls_enabled:boolean;mode:string;dimension:number;checked_at?:string;missing:string[]},
  index:{state:string;pages?:number;chunks?:number},
  llm:{configured:boolean;connected:boolean;connection_check:string;calls_enabled:boolean},
  knowledge_graph:{state:string},
  graph_query_available?:boolean,
  graph_query_reason?:string,
  semantic_search_available:boolean,
  semantic_search_reason?:string,
  observed_at?:string,
  connection_probe?:string,
  services?:{source:{available:boolean;scope:{page_count:number}};semantic?:{available:boolean;index?:{state?:string;pages?:number;chunks?:number;kind?:string}};course_answer?:{available:boolean;published:boolean;reason:string;model?:string;provider?:string;index?:{pages?:number};budget?:{remaining_requests:number;cost_charged_to_cap:number;caps:{cost:number}}};course_graph?:{available:boolean;published:boolean;metrics?:{concepts:number;semantic_relations:number;documents:number;scanned_text_pages:number;cross_chapter_concepts:number}}},
  budget:{limit:number;used:number;remaining:number}
}

export function ServiceReadiness({models}:{models?:ModelState}) {
  if (!models) return <p className="service-readiness" role="status">正在读取服务状态…</p>
  const services=[
    {name:'原文检索',ready:models.services?.source.available===true,detail:'本地课程资料'},
    {name:'语义检索',ready:models.semantic_search_available,detail:models.semantic_search_reason||'BGE-M3 已就绪'},
    {name:'全课问答',ready:models.services?.course_answer?.available===true,detail:models.services?.course_answer?.reason||'根据全课文本生成回答'},
    {name:'图谱问答',ready:models.graph_query_available===true,detail:models.graph_query_reason||'LightRAG 已就绪'},
  ]
  return <div className="service-readiness" aria-label="当前服务可用状态">{services.map(service=><span key={service.name} className={service.ready?'available':'blocked'} title={service.detail}>
    <i/>{service.name} · {service.ready?'可用':'受限'}{!service.ready&&<small>{service.detail}</small>}
  </span>)}</div>
}
export type Retrieval = 'source'|'semantic'|'lightrag'|'course'
const modeInfo:Record<string,string>={naive:'文本向量检索',local:'实体与局部关联',global:'关系与全局主题',hybrid:'融合实体与关系',mix:'图谱与文本融合'}
export function RetrievalControls({value,onChange,models,mode,onMode,courseMethod='fusion',onCourseMethod,checked=false,onChecked}:{value:Retrieval;onChange:(v:Retrieval)=>void;models?:ModelState;mode:string;onMode:(v:string)=>void;courseMethod?:string;onCourseMethod?:(v:string)=>void;checked?:boolean;onChecked?:(v:boolean)=>void}){
  const graphReady=models?.graph_query_available===true
  const courseReady=models?.services?.course_answer?.available===true
  const smart=value==='lightrag'||value==='course'
  const selectSmart=()=>onChange(value==='lightrag'&&graphReady?'lightrag':courseReady?'course':'lightrag')
  return <div className="composer-options" role="group" aria-label="检索方式">
    <button aria-pressed={smart} className={smart?'selected':''} disabled={!graphReady&&!courseReady} title="根据课程证据生成带来源的解释" onClick={selectSmart}><Sparkles size={14}/>智能问答</button>
    <button aria-pressed={value==='source'} className={value==='source'?'selected':''} title="只展示匹配的课件片段，不调用模型生成解释" onClick={()=>onChange('source')}><Search size={14}/>查原文</button>
    <button aria-pressed={value==='semantic'} className={value==='semantic'?'selected':''} disabled={!models?.semantic_search_available} title={models?.semantic_search_available?'按语义查找课件片段，不生成回答':models?.semantic_search_reason||'正在核对语义检索状态'} onClick={()=>onChange('semantic')}><Network size={14}/>语义检索</button>
    {smart&&<details className="query-settings"><summary>问答设置</summary><div>
      {models?.services?.course_answer?.published&&<label>回答范围<select aria-label="回答范围" value={value} onChange={e=>onChange(e.target.value as Retrieval)}><option value="course">全课文本 · {models.services.course_answer.index?.pages??'—'} 页</option><option value="lightrag">LightRAG 图谱 · 40 页</option></select></label>}
      {value==='lightrag'&&<label>检索模式<select aria-label="检索模式" value={mode} onChange={e=>onMode(e.target.value)}>{Object.entries(modeInfo).map(([k,v])=><option key={k} value={k}>{k.toUpperCase()} · {v}</option>)}</select></label>}
      {value==='lightrag'&&models?.course_demo?.enabled&&onCourseMethod&&<label>证据策略<select aria-label="课程问答策略" value={courseMethod} onChange={e=>onCourseMethod(e.target.value)}><option value="lightrag">官方图谱检索</option><option value="fusion">图谱与词项证据融合</option></select></label>}
      {value==='lightrag'&&models?.course_demo?.enabled&&onChecked&&<label className="answer-check-option"><input type="checkbox" checked={checked} onChange={e=>onChecked(e.target.checked)}/><span>逐条证据校验（试用）<small>额外核对原文，耗时较长</small></span></label>}
    </div></details>}
  </div>
}

export function ModelStatus({models,retrieval='lightrag'}:{models?:ModelState;retrieval?:Retrieval}){
  if(!models)return <div className="model-status-strip" role="status">正在连接课程知识库…</div>
  const ready=retrieval==='source'?models.services?.source.available===true:retrieval==='semantic'?models.semantic_search_available:retrieval==='course'?models.services?.course_answer?.available===true:models.graph_query_available===true
  const label=retrieval==='source'?'原文检索':retrieval==='semantic'?'语义检索':retrieval==='course'?'全课问答':'图谱问答'
  const pages=retrieval==='source'?models.services?.source.scope.page_count
    :retrieval==='semantic'?(models.services?.semantic?.index?models.services.semantic.index.pages:models.index.pages)
    :retrieval==='course'?models.services?.course_answer?.index?.pages:models.course_demo?.enabled?models.course_demo.pages:models.index.pages
  const budget=retrieval==='course'?models.services?.course_answer?.budget:undefined
  return <div className="model-status-strip service-summary" aria-label="模型与索引状态">
    <span><i className={ready?'verified':''}/>{label}{ready?'已就绪':'暂不可用'}{pages!=null&&<span className="service-scope">{pages} 页</span>}</span>
    <details className="service-details"><summary>服务详情</summary><div>
      <strong>课程知识库</strong><dl>
        <dt>原文检索</dt><dd>{models.services?.source.available?'可用':'暂不可用'}</dd>
        <dt>语义检索</dt><dd>{models.semantic_search_available?'可用':models.semantic_search_reason||'暂不可用'}</dd>
        <dt>全课问答</dt><dd>{models.services?.course_answer?.available?'可用':models.services?.course_answer?.reason||'暂不可用'}</dd>
        <dt>图谱问答</dt><dd>{models.graph_query_available?'可用':models.graph_query_reason||'暂不可用'}</dd>
        <dt>问答模型</dt><dd>{retrieval==='course'?(models.services?.course_answer?.provider==='deepseek'?'DeepSeek Flash · 在线生成':models.services?.course_answer?.model||'本地课程阅读器'):models.course_demo?.enabled?models.course_demo.model:models.llm.configured?'已配置':'待配置'}</dd>
        {budget&&<><dt>在线额度</dt><dd>剩余 {budget.remaining_requests} 次 · 已用约 ${budget.cost_charged_to_cap.toFixed(3)} / ${budget.caps.cost.toFixed(2)}</dd></>}
        <dt>向量模型</dt><dd>{models.embedding.model}</dd>
      </dl>
    </div></details>
  </div>
}
