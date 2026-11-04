import {Network, Search, Sparkles} from 'lucide-react'

export type ModelState = {
  embedding:{provider:string;model:string;configured:boolean;connected:boolean;mode:string;dimension:number;checked_at?:string;missing:string[]},
  index:{state:string;pages?:number;chunks?:number},
  llm:{configured:boolean;connected:boolean;connection_check:string;calls_enabled:boolean},
  knowledge_graph:{state:string},
  graph_query_available?:boolean,
  graph_query_reason?:string,
  semantic_search_available:boolean,
  budget:{limit:number;used:number;remaining:number}
}
export type Retrieval = 'source'|'semantic'|'lightrag'
const modeInfo:Record<string,string>={naive:'文本向量检索',local:'实体与局部关联',global:'关系与全局主题',hybrid:'融合实体与关系',mix:'图谱与文本融合'}
export function RetrievalControls({value,onChange,models,mode,onMode}:{value:Retrieval;onChange:(v:Retrieval)=>void;models?:ModelState;mode:string;onMode:(v:string)=>void}){
  const graphReady=models?.graph_query_available===true
  return <div className="composer-options"><button className={value==='source'?'selected':''} onClick={()=>onChange('source')}><Search size={14}/>原文检索</button><button className={value==='semantic'?'selected':''} disabled={!models?.semantic_search_available} title={models?.semantic_search_available?'BGE-M3 真实语义检索':!models?.embedding.configured?'后端 Embedding 配置尚未完成':'尚未建立可用的真实语义索引'} onClick={()=>onChange('semantic')}><Sparkles size={14}/>语义检索</button><button className={value==='lightrag'?'selected':''} disabled={!graphReady} title={!graphReady?(models?.graph_query_reason||'LLM 尚未配置或真实图谱尚未建立'):''} onClick={()=>onChange('lightrag')}><Network size={14}/>LightRAG 问答</button>{value==='lightrag'&&<select aria-label="检索模式" value={mode} onChange={e=>onMode(e.target.value)}>{Object.entries(modeInfo).map(([k,v])=><option key={k} value={k}>{k.toUpperCase()} · {v}</option>)}</select>}</div>
}
export function ModelStatus({models}:{models?:ModelState}){
  if(!models)return null
  return <div className="model-status-strip" aria-label="模型与索引状态"><span title={models.embedding.checked_at?`上次实际验证：${models.embedding.checked_at}`:undefined}><i className={models.embedding.connected?'verified':''}/>Embedding：{models.embedding.connected?'已验证':models.embedding.configured?'已配置·待验证':'未配置'}<strong>{models.embedding.model}</strong></span><span>语义索引：{models.index.state==='ready'?`${models.index.pages} 页 / ${models.index.chunks} 片段`:'未建立'}</span><span>LLM：{models.llm.connected?'已连接':models.llm.configured?'已配置·待验证':'未配置'}</span><span>图谱：{models.knowledge_graph.state==='ready'?'已建立':'未建立'}</span></div>
}
