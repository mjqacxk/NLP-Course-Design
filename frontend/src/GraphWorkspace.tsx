import {useEffect, useLayoutEffect, useMemo, useRef, useState} from 'react'
import {OrbitGraph,type OrbitControls} from './OrbitGraph'
import cytoscape from 'cytoscape'
import {ArrowLeft, ChevronDown, ChevronRight, Download, FileText, GitBranch, History, Layers3, LoaderCircle, Minus, Network, PanelRight, Plus, Search, X} from 'lucide-react'
import {EmptyState, StatusBadge, VersionBadge} from './ui'
import type {CourseSource} from './SourceViewer'
import './courseGraph.css'

type Properties = {description?:string; entity_type?:string; chapter?:number;chapter_ids?:number[];aliases?:string[];mention_pages?:number;relation_type?:string;relation_label?:string;normalization_note?:string}
type Entity = {id:string; labels:string[]; raw_id?:string;kind?:string; properties:Properties; sources:CourseSource[]; review_status?:string; review_note?:string; missing_chunk_ids?:string[]}
type Relation = {source:string; target:string; raw_id:string;kind?:string; properties:Properties; sources:CourseSource[]; review_status?:string; missing_chunk_ids?:string[]}
type Selection = Entity
type Chapter = {chapter:number;title:string;physical_pages:number;text_pages:number;concepts:number;relation_count:number}
type Metrics = {documents:number;physical_pages:number;scanned_text_pages:number;concepts:number;semantic_relations:number;membership_relations:number;pages_with_concepts:number;pages_with_semantic_evidence:number;cross_chapter_concepts:number;semantic_isolates:number}
type GraphData = {index_id:string; snapshot:string; directed:boolean; total_nodes:number; total_edges:number; nodes:Entity[]; edges:Relation[]; message?:string;release_review?:{label:string};course_graph?:{metrics:Metrics;chapter?:number;view:string;chapters:Chapter[];semantic_edges_in_view:number;concepts_in_view:number;structural_edges_in_view:number;truncated:boolean}}
const entityColors:Record<string,string> = {
  course:'#ffe3b0',chapter:'#588fc8',concept:'#e6af61',model:'#8d83bc',artifact:'#ce86c5',
  method:'#b9ce86',algorithm:'#a3cfb9',task:'#e99579',metric:'#d9d47b',person:'#e7b392',
  organization:'#a3a7d3',data:'#84bdd0',content:'#a4b5d9',event:'#df80a9',other:'#a4b9d4',
}
const fallbackNodeColor=entityColors.other
const typeNames:Record<string,string> = {course:'课程',chapter:'章节',concept:'概念',model:'模型',artifact:'系统/组件',method:'方法',algorithm:'算法',task:'任务',metric:'评价指标',person:'人物',organization:'机构',data:'数据',content:'内容',event:'会议/事件',other:'其他'}
const judgments:Record<string,string> = {correct:'人工确认正确',partial:'部分正确',error:'存在错误',uncertain:'证据不足',source_verified:'名称与原文已核对',auto_supported:'原文关联已核对',model_cross_checked:'原文绑定 · 模型交叉核对',agent_reviewed:'原文与关系自主核对',curriculum_structure:'课程组织关系'}

function nodeTint(color:string, white:number, alpha=1) {
  const rgb = color.slice(1).match(/../g)!.map(channel => parseInt(channel,16))
  return `rgba(${rgb.map(value => Math.round(value+(255-value)*white)).join(',')},${alpha})`
}

// A soft core and a wide tinted shell share the same center.
const sphereTextures = new Map<string,string>()
function sphereTexture(color:string) {
  const cached = sphereTextures.get(color)
  if (cached) return cached
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const context = canvas.getContext('2d')
  if (!context) return 'none'
  const shell = context.createRadialGradient(64,64,0,64,64,64)
  shell.addColorStop(0,nodeTint(color,.08,.48))
  shell.addColorStop(.72,nodeTint(color,.13,.39))
  shell.addColorStop(.87,nodeTint(color,.16,.44))
  shell.addColorStop(.95,nodeTint(color,.35,.83))
  shell.addColorStop(.98,nodeTint(color,.39,.87))
  shell.addColorStop(1,nodeTint(color,.25,.28))
  context.fillStyle = shell
  context.beginPath()
  context.arc(64,64,64,0,2*Math.PI)
  context.fill()

  const core = context.createRadialGradient(64,64,0,64,64,39)
  core.addColorStop(0,nodeTint(color,.07,.99))
  core.addColorStop(.66,nodeTint(color,.08,.98))
  core.addColorStop(.78,nodeTint(color,.07,.82))
  core.addColorStop(.9,nodeTint(color,.05,.32))
  core.addColorStop(1,nodeTint(color,.02,0))
  context.fillStyle = core
  context.fillRect(25,25,78,78)
  const texture = canvas.toDataURL()
  sphereTextures.set(color,texture)
  return texture
}

export function GraphWorkspace({semantic,onSource,onQuestion,initialConcept,onReturn,active=true,courseDemo=false,chapterAvailable=false}:{
  active?:boolean; initialConcept?:string; onReturn?:()=>void; semantic?:{state?:string;pages?:number;chunks?:number}; onSource:(source:CourseSource)=>void; onQuestion:(question:string)=>void; courseDemo?:boolean;chapterAvailable?:boolean
}) {
  const [spatial,setSpatial]=useState(true)
  const orbit=useRef<OrbitControls|null>(null)
  const canvas=useRef<HTMLDivElement>(null)
  const cy=useRef<cytoscape.Core|null>(null)
  const serial=useRef(0)
  const pendingGraph=useRef<AbortController | null>(null)
  const [raw,setData]=useState<GraphData>()
  const [edgeType,setEdgeType]=useState('all')
  const [anchor,setAnchor]=useState(initialConcept||'')
  const [neighborsOnly,setNeighborsOnly]=useState(!!initialConcept)
  const data=useMemo(()=>{
    if(!raw||edgeType==='all'&&!(anchor&&neighborsOnly))return raw
    const edges=raw.edges.filter(e=>(edgeType==='all'||e.kind===edgeType)&&
      (!neighborsOnly||!anchor||e.source===anchor||e.target===anchor))
    const visible=new Set(edges.flatMap(e=>[e.source,e.target]))
    if(anchor)visible.add(anchor)
    return {...raw,edges,nodes:raw.nodes.filter(n=>visible.has(n.id))}
  },[raw,edgeType,anchor,neighborsOnly])
  const [profile,setProfile]=useState('full')
  const [chapter,setChapter]=useState('')
  const [view,setView]=useState('overview')
  const [chapterCatalog,setChapterCatalog]=useState<Chapter[]>([])
  const [pathFrom,setPathFrom]=useState('')
  const [pathTo,setPathTo]=useState('')
  const [pathResult,setPathResult]=useState<{nodes:{id:string;label:string}[];edges:{label:string;traversed_reverse:boolean;sources:CourseSource[]}[];message:string}>()
  const [pathError,setPathError]=useState('')
  const [pathBusy,setPathBusy]=useState(false)
  const full=profile==='full'
  const [extraChapters,setExtraChapters]=useState<{key:string;title:string;pages:number}[]>([])
  const readonlyChapter=profile==='chapter'||profile.startsWith('extra-')
  useEffect(()=>{fetch('/api/chapters').then(r=>r.ok?r.json():[]).then(setExtraChapters).catch(()=>{})},[])
  useEffect(()=>{fetch('/api/course-graph/status',{cache:'no-store'}).then(r=>r.ok?r.json():{chapters:[] as Chapter[]}).then(s=>{if(s.chapters)setChapterCatalog(s.chapters)}).catch(()=>{})},[])
  const [query,setQuery]=useState(initialConcept||'')
  const [searched,setSearched]=useState('*')
  const [loading,setLoading]=useState(true)
  const [error,setError]=useState('')
  const [selection,setSelection]=useState<Selection>()
  const [inspector,setInspector]=useState('list')
  const [inspectorExpanded,setInspectorExpanded]=useState(false)
  const [immersive,setImmersive]=useState(()=>new URLSearchParams(window.location.search).get('view')==='graph-screen')
  const workspace=useRef<HTMLElement>(null)
  const fullTarget=useRef<Element|null>(null)
  const [nativeFull,setNativeFull]=useState(false)
  const [fullHint,setFullHint]=useState('')
  function leaveScreen(){
    setImmersive(false)
    setFullHint('')
    if(fullTarget.current && document.fullscreenElement===fullTarget.current)void document.exitFullscreen().catch(()=>{})
    const url=new URL(window.location.href)
    if(url.searchParams.get('view')==='graph-screen'){
      url.searchParams.delete('view')
      window.history.replaceState(null,'',url)
    }
  }
  useEffect(()=>{if(!active&&immersive)leaveScreen()},[active,immersive])
  async function enterScreen(){
    setImmersive(true)
    const target=workspace.current?.closest('.app')
    if(!target?.requestFullscreen||!document.fullscreenEnabled){setFullHint('已铺满当前窗口');return}
    fullTarget.current=target
    try{await target.requestFullscreen()}catch{setFullHint('已铺满当前窗口')}
  }
  useEffect(()=>{
    function sync(){
      if(!fullTarget.current)return
      const active=document.fullscreenElement===fullTarget.current
      setNativeFull(active)
      if(!active){fullTarget.current=null;leaveScreen()}
    }
    document.addEventListener('fullscreenchange',sync)
    return ()=>{
      document.removeEventListener('fullscreenchange',sync)
      if(fullTarget.current && document.fullscreenElement===fullTarget.current)void document.exitFullscreen().catch(()=>{})
    }
  },[])
  const [listFilter,setListFilter]=useState('')
  const [connectedOnly,setConnectedOnly]=useState(false)
  const nodes=useMemo(()=>{const related=new Set(data?.edges.flatMap(e=>[e.source,e.target]));return (data?.nodes||[]).filter(n=>!connectedOnly||related.has(n.id))},[data,connectedOnly])
  const detailHeading=useRef<HTMLHeadingElement>(null)
  const inspectorPanel=useRef<HTMLElement>(null)

  useEffect(()=>{
    if (!immersive) return
    const exitOnEscape=(event:KeyboardEvent)=>{
      if(event.key==='Escape'&&!event.defaultPrevented&&!document.querySelector('dialog[open]'))leaveScreen()
    }
    window.addEventListener('keydown',exitOnEscape)
    return()=>window.removeEventListener('keydown',exitOnEscape)
  },[immersive])

  async function load(label='*',version=profile,chapterValue=chapter,viewValue=view) {
    pendingGraph.current?.abort()
    const controller=new AbortController()
    pendingGraph.current=controller
    const request=++serial.current
    setLoading(true);setError('');setAnchor('');setSelection(undefined);setInspector('list');setInspectorExpanded(false);setListFilter('');setSearched(label);setConnectedOnly(version!=='full'&&label==='*');setData(undefined)
    try {
      const endpoint=version==='full'?'/api/course-graph':version.startsWith('extra-')?'/api/chapters/'+encodeURIComponent(version.slice(6))+'/graph':version==='chapter'?'/api/chapter/graph':version==='expanded'?'/api/expanded/graph':'/api/graph'
      const params=new URLSearchParams({limit:'300',include_noise:'false',label,view:viewValue})
      if(version==='full'&&label!=='*')params.set('include_chapters','true')
      if(version==='full'&&chapterValue)params.set('chapter',chapterValue)
      const response=await fetch(endpoint+'?'+params,{cache:'no-store',signal:controller.signal})
      if (!response.ok) {
        const body=await response.json().catch(()=>null)
        throw new Error(typeof body?.detail==='string'?body.detail:`图谱读取失败（HTTP ${response.status}）`)
      }
      const graph:GraphData=await response.json()
      if (request===serial.current) {setData(graph);const focus=graph.nodes.find(n=>n.id===label);if(focus)selectEntity(focus);if(graph.course_graph)setChapterCatalog(graph.course_graph.chapters)}
    } catch (cause) {
      if (request===serial.current) setError((cause as Error).message)
    } finally {
      if (request===serial.current) setLoading(false)
    }
  }
  useEffect(()=>{
    void load(initialConcept||'*','full','','overview')
    return()=>{serial.current++;pendingGraph.current?.abort()}
  },[])

  function openScope(version:string, chapterValue='', viewValue='overview') {
    setEdgeType('all');setProfile(version)
    setChapter(chapterValue)
    setView(viewValue)
    setQuery('')
    void load('*',version,chapterValue,viewValue)
  }

  function selectEntity(entity:Entity) {setAnchor(entity.id);setSelection({...entity});setInspector('detail');setInspectorExpanded(true)}
  function activateNode(node:Entity) {
    if(node.kind==='chapter')openScope('full',String(node.properties.chapter),'concepts')
    else if(node.kind==='course')openScope('full')
    else selectEntity(node)
  }
  const nameOf=(id:string)=>data?.nodes.find(node=>node.id===id)?.labels[0]||id
  function selectRelation(edge:Relation) {
    setSelection({...edge,id:edge.raw_id,labels:[nameOf(edge.source)+(edge.properties.relation_label?' · '+edge.properties.relation_label+' · ':' ↔ ')+nameOf(edge.target)],kind:'relation'})
    setInspector('detail')
    setInspectorExpanded(true)
  }
  useLayoutEffect(()=>{
    if (inspectorPanel.current) inspectorPanel.current.scrollTop=0
    if (inspector==='detail'&&inspectorExpanded) {
      detailHeading.current?.focus({preventScroll:true})
      if (window.matchMedia('(max-width: 767px)').matches) {
        inspectorPanel.current?.scrollIntoView({block:'nearest'})
      }
    }
  },[selection?.id,inspector,inspectorExpanded])

  useEffect(()=>{
    if (spatial || !canvas.current || !data || !nodes.length) return
    const degrees:Record<string,number>={}
    for (const edge of data.edges) {
      degrees[edge.source]=(degrees[edge.source]||0)+1
      degrees[edge.target]=(degrees[edge.target]||0)+1
    }
    const overviewLabels = new Set(
      [...nodes].sort((a,b)=>(degrees[b.id]??0)-(degrees[a.id]??0)).slice(0,12).map(node=>node.id),
    )
    const nodeColors=new Map(nodes.map(node=>[node.id,entityColors[node.properties.entity_type||'']||fallbackNodeColor]))
    const graph=cytoscape({
      container:canvas.current,
      elements:[
        ...nodes.map(node=>{
          const color=nodeColors.get(node.id)!
          return {
            data:{id:node.id,label:`【${node.labels[0]||node.id}】`,color,
              labelColor:nodeTint(color,.48),texture:sphereTexture(color),
              size:35+Math.min(24,Math.log2(1+(degrees[node.id]||0))*5.5)},
            classes:[
              (overviewLabels.has(node.id)||node.kind==='chapter'||node.kind==='course')&&'overview-label',
              node.kind==='chapter'&&'chapter-node',node.kind==='course'&&'course-node',
            ].filter(Boolean).join(' '),
          }
        }),
        ...data.edges.flatMap((edge,index)=>{
          const color=nodeColors.get(edge.source)
          if (!color||!nodeColors.has(edge.target)) return []
          const directed=data.directed&&edge.kind!=='membership'&&!['contrasts_with','intersects_with'].includes(edge.properties.relation_type||'')
          return [{data:{id:'edge-'+index,source:edge.source,target:edge.target,
            label:edge.properties.relation_label||'',color,arrow:directed?'triangle':'none'},
            classes:edge.kind==='membership'?'membership-edge':'semantic-edge'}]
        }),
      ],
      minZoom:.15,maxZoom:2,
      style:[
        {selector:'node',style:{
          'background-color':'data(color)','background-opacity':.08,
          'background-image':'data(texture)','background-fit':'contain',
          'border-color':'data(color)','border-width':1,'border-opacity':.48,
          'underlay-color':'data(color)','underlay-padding':3,'underlay-opacity':.08,'underlay-shape':'ellipse',
          'label':'data(label)','color':'data(labelColor)','text-opacity':.68,'font-size':14,'font-family':'Inter, Microsoft YaHei, sans-serif',
          'text-valign':'bottom','text-margin-y':6,'width':'data(size)','height':'data(size)',
          'text-outline-color':'#08132e','text-outline-width':1.5,'text-outline-opacity':.85,
          'text-wrap':'ellipsis','text-max-width':'180px',
        }},
        {selector:'node.muted',style:{'opacity':.48}},
        {selector:'node.overview-label, node.neighbor-label',style:{'text-opacity':1}},
        {selector:'node.chapter-node',style:{'width':46,'height':46,'font-weight':600}},
        {selector:'node.course-node',style:{'width':68,'height':68,'font-weight':700}},
        {selector:'edge',style:{'width':1.75,'line-color':'data(color)','line-opacity':.66,'target-arrow-color':'data(color)','target-arrow-shape':'none','arrow-scale':.8,'curve-style':'bezier'}},
        {selector:'edge.semantic-edge',style:{'source-endpoint':'inside-to-node','target-endpoint':'inside-to-node'}},
        {selector:'edge[arrow="triangle"]',style:{'target-arrow-shape':'triangle','target-endpoint':'outside-to-node'}},
        {selector:'edge.membership-edge',style:{'line-style':'dashed','line-color':'#72a7e4','width':.9,'line-opacity':.28}},
        {selector:'edge.semantic-edge:selected',style:{'label':'data(label)','color':'#eef9ff','font-size':12,'text-background-color':'#132b58','text-background-opacity':1,'text-background-padding':'4px','line-color':'#86e8ff','target-arrow-color':'#86e8ff','width':2.4,'line-opacity':.95}},
        {selector:'edge.muted',style:{'opacity':.2}},
        {selector:'node.focused, node.hover-label',style:{'text-opacity':1,'border-color':'data(labelColor)','border-width':2,'border-opacity':.95,'underlay-opacity':.22}},
        {selector:'edge.semantic-edge.neighbor-edge',style:{'width':3,'line-color':'#8cdbff','target-arrow-color':'#8cdbff','line-opacity':1,'label':'data(label)','color':'#e4f5ff','font-size':11,'text-background-color':'#102340','text-background-opacity':.95,'text-background-padding':'2px'}},
        {selector:'node:grabbed',style:{'border-width':3,'border-color':'#c5f3ff','text-opacity':1}},
        {selector:'edge.drag-link',style:{'opacity':1,'line-opacity':1,'line-color':'#a5e6ff','target-arrow-color':'#a5e6ff','width':3}},
        {selector:'edge.membership-edge.neighbor-edge',style:{'width':2,'line-opacity':.9}},
      ],
      layout:{name:'cose',animate:false,padding:32,nodeDimensionsIncludeLabels:false,
        nodeRepulsion:()=>5600,idealEdgeLength:()=>76,componentSpacing:46},
    })
    cy.current=graph
    graph.on('grab','node',event=>event.target.connectedEdges().addClass('drag-link'))
    graph.on('free','node',event=>event.target.connectedEdges().removeClass('drag-link'))
    graph.on('mouseover','node',event=>event.target.addClass('hover-label'))
    graph.on('mouseout','node',event=>event.target.removeClass('hover-label'))
    graph.on('tap',event=>{
      if(event.target===graph){setSelection(undefined);setInspectorExpanded(false);setInspector('list')}
    })
    graph.on('tap','node',event=>{
      const node=data.nodes.find(node=>node.id===event.target.id())
      if (node) activateNode(node)
    })
    graph.on('tap','edge',event=>{
      const edge=data.edges[Number(event.target.id().replace('edge-',''))]
      if (edge) selectRelation(edge)
    })
    let lastWidth=canvas.current.clientWidth
    let lastHeight=canvas.current.clientHeight
    const observer=new ResizeObserver(([entry])=>{
      const width=Math.round(entry.contentRect.width)
      const height=Math.round(entry.contentRect.height)
      if (width===lastWidth&&height===lastHeight) return
      lastWidth=width
      lastHeight=height
      graph.resize()

    })
    observer.observe(canvas.current)
    return()=>{observer.disconnect();graph.destroy();cy.current=null}
  },[data,nodes,spatial])

  useEffect(()=>{
    const graph=cy.current
    if (!graph) return
    graph.batch(()=>{
    graph.elements().removeClass('muted focused neighbor-edge neighbor-label')
    if (selection && selection.kind!=='relation') {
      const node=graph.getElementById(selection.id)
      const neighborhood=node.closedNeighborhood()
      graph.elements().not(neighborhood).addClass('muted')
      node.addClass('focused')
      neighborhood.nodes().addClass('neighbor-label')
      neighborhood.edges().addClass('neighbor-edge')

    }
    })
  },[selection,data,nodes,spatial])

  const selected=selection
  const incident=selected ? data?.edges.filter(edge=>edge.source===selected.id||edge.target===selected.id)??[] : []
  const types=Array.from(new Set(nodes.map(node=>node.properties.entity_type||'other')))
  async function findPath(start=pathFrom, end=pathTo) {
    if(!start.trim()||!end.trim()||pathBusy)return
    setPathBusy(true);setPathError('');setPathResult(undefined)
    try {
      const params=new URLSearchParams({source:start.trim(),target:end.trim()})
      const r=await fetch('/api/course-graph/path?'+params,{cache:'no-store'})
      if(!r.ok){
        const body=await r.json().catch(()=>null)
        throw new Error(typeof body?.detail==='string'?body.detail:`关联路径读取失败（HTTP ${r.status}）`)
      }
      setPathResult(await r.json())
    }catch(e){setPathError((e as Error).message)}finally{setPathBusy(false)}
  }
  const metrics=data?.course_graph?.metrics
  const currentChapter=chapterCatalog.find(item=>String(item.chapter)===chapter)
  const listTerm=listFilter.trim().toLowerCase()
  const listedNodes=nodes.filter(node=>[node.id,...node.labels,...(node.properties.aliases||[])]
    .some(label=>label.toLowerCase().includes(listTerm)))

  return <section ref={workspace} className="graph-workspace" data-immersive={immersive} aria-label="图谱探索工作区">
    <header className="course-graph-heading">
      <div className="course-graph-title">
        <span className="graph-heading-icon" aria-hidden="true"><Network size={23} strokeWidth={1.7}/></span>
        <div>
          <h1>全课程知识图谱</h1>
          <p>按章节浏览课程概念，沿知识关系查看课件原页。</p>
        </div>
      </div>
      {metrics&&<dl className="course-graph-metrics" aria-label="全课图谱覆盖">
        <div><dt>讲次</dt><dd>{metrics.documents}</dd></div>
        <div><dt>概念</dt><dd>{metrics.concepts}</dd></div>
        <div><dt>知识关系</dt><dd>{metrics.semantic_relations}</dd></div>
      </dl>}
    </header>
    <div className="graph-workspace-toolbar">
      <div className="graph-scope-controls">
        {onReturn&&<button className="graph-control" onClick={onReturn}><ArrowLeft size={15}/>返回这条回答</button>}
        {full&&anchor&&<button className="graph-control" aria-pressed={neighborsOnly} onClick={()=>setNeighborsOnly(v=>!v)}>仅看直接连接</button>}
        {full&&<select aria-label="筛选关系类型" value={edgeType} onChange={e=>setEdgeType(e.target.value)}><option value="all">全部关系</option><option value="semantic">知识关系</option><option value="membership">章节归属</option></select>}
        <button className="graph-control" aria-pressed={spatial} onClick={()=>setSpatial(v=>!v)}>{spatial?'三维视图 · 切换二维':'二维视图 · 切换三维'}</button>
        <button className="graph-control" aria-pressed={full&&!chapter&&view==='overview'&&searched==='*'} onClick={()=>openScope('full')}>
          <Network size={16}/>全课总览
        </button>
        {full&&<select aria-label="选择课程章节" value={chapter} onChange={event=>{
          const value=event.target.value
          openScope('full',value,value?'concepts':'overview')
        }}>
          <option value="">全部 12 讲</option>
          {chapterCatalog.map(item=><option key={item.chapter} value={item.chapter}>第 {item.chapter} 讲 · {item.title}</option>)}
        </select>}
        {full&&!chapter&&<button className="graph-control" aria-pressed={view==='concepts'}
          onClick={()=>openScope('full','',view==='concepts'?'overview':'concepts')}>全部概念</button>}
        {!full&&<label className="graph-connected-control">
          <input type="checkbox" checked={connectedOnly} onChange={event=>{
            setConnectedOnly(event.target.checked);setSelection(undefined);setInspector('list')
          }}/>仅显示有关联实体
        </label>}
      </div>
      <div className="graph-toolbar-actions">
        <form className="graph-search" onSubmit={event=>{event.preventDefault();void load(query.trim()||'*')}}>
          <Search size={16}/>
          <input aria-label="搜索知识实体" placeholder="搜索概念、英文名或缩写" value={query} onChange={event=>setQuery(event.target.value)}/>
          {(query||searched!=='*')&&<button type="button" className="graph-search-clear" aria-label="清除搜索"
            onClick={()=>{setQuery('');void load()}}><X size={15}/></button>}
          <button className="graph-search-submit">搜索</button>
        </form>
        {full&&<details name="course-graph-tools" className="graph-toolbar-menu graph-path-menu">
          <summary className="graph-control"><GitBranch size={15}/><span>路径</span><ChevronDown size={13}/></summary>
          <div className="graph-toolbar-popover course-graph-path">
            <label>课程学习路径<select aria-label="选择学习路径" defaultValue="" disabled={pathBusy} onChange={e=>{
              const [start,end]=e.target.value.split('|')
              if(start&&end){setPathFrom(start);setPathTo(end);void findPath(start,end)}
            }}><option value="">选择主题</option>{[
              ['词表示','cbow','word-vector'],['序列标注','hmm','decoding'],['循环网络','forget-gate','cell-state'],
              ['注意力机制','transformer','query'],['预训练模型','encoder','mlm'],['信息检索','nlp','retrieval']
            ].map(([title,start,end])=><option key={title} value={start+'|'+end}>{title}</option>)}</select></label>
            <form className="course-path-form" onSubmit={event=>{event.preventDefault();void findPath()}}>
              <input aria-label="关联起点" placeholder="起点，例如 RNN" value={pathFrom} onChange={event=>setPathFrom(event.target.value)}/>
              <input aria-label="关联终点" placeholder="终点，例如 LSTM" value={pathTo} onChange={event=>setPathTo(event.target.value)}/>
              <button className="graph-control" disabled={pathBusy||!pathFrom.trim()||!pathTo.trim()}>{pathBusy?'查找中…':'查找关联'}</button>
            </form>
            {pathError&&<p className="graph-path-error" role="alert">{pathError}</p>}
            {pathResult&&<div className="course-path-result" aria-live="polite">
              {pathResult.message?<p>{pathResult.message}</p>:<>
                <p>{pathResult.nodes.map(node=>node.label).join(' → ')}</p>
                {pathResult.edges.map((edge,index)=><p key={index}><strong>{edge.label}</strong>{edge.traversed_reverse?' · 反向遍历':''}
                  {edge.sources.map((source,sourceIndex)=><button className="text-button" key={sourceIndex} onClick={()=>onSource(source)}>{source.name.replace(/\.pdf$/i,'')} · 第{source.page_start}页</button>)}
                </p>)}
              </>}
            </div>}
          </div>
        </details>}
        <details name="course-graph-tools" className="graph-toolbar-menu">
          <summary className="graph-control"><History size={15}/><span>{full?'历史':'历史图谱'}</span><ChevronDown size={13}/></summary>
          <div className="graph-toolbar-popover">
            <label>研究历史图谱<select aria-label="可视化图谱版本" value={profile} onChange={event=>{
              const value=event.target.value
              event.currentTarget.closest('details')?.removeAttribute('open')
              openScope(value)
            }}>
              <option value="full">返回全课程图谱</option>
              <option value="pilot">原 5 页真实图谱</option><option value="expanded">独立 40 页真实图谱</option>
              {chapterAvailable&&<option value="chapter">第 12 讲 · 知识图谱（4 页）</option>}
              {extraChapters.map(item=><option key={item.key} value={'extra-'+item.key}>{item.title}（{item.pages} 页）</option>)}
            </select></label>
          </div>
        </details>
        {full&&<details name="course-graph-tools" className="graph-toolbar-menu">
          <summary className="graph-control"><Download size={15}/><span>导出</span><ChevronDown size={13}/></summary>
          <div className="graph-toolbar-popover graph-export-links">
            <a href="/api/course-graph/export/json" download>下载 JSON</a>
            <a href="/api/course-graph/export/graphml" download>下载 GraphML</a>
            <a href="/api/course-graph/export/zip" download>下载完整图谱</a>
          </div>
        </details>}
      </div>
    </div>
    <div className="graph-summary" aria-live="polite">
      <div className="graph-scene-name">
        <strong>{searched!=='*'?`${searched} 的邻域`:currentChapter?`第 ${currentChapter.chapter} 讲 · ${currentChapter.title}`:full?(view==='concepts'?'全部概念':'课程总览'):'研究历史图谱'}</strong>
        {data&&<span>{data.course_graph?.concepts_in_view??nodes.length} 个{full?'概念':'实体'} · {data.course_graph?.semantic_edges_in_view??data.edges.length} 条知识关系</span>}
      </div>
      <button className="graph-control graph-inspector-button" aria-expanded={inspectorExpanded} aria-controls="graph-source-inspector"
        onClick={()=>setInspectorExpanded(value=>!value)}><PanelRight size={16}/>{inspectorExpanded?'收起详情':'实体与来源'}</button>
      {!nativeFull&&!fullHint&&<button className="graph-control graph-inspector-button" onClick={()=>void enterScreen()}><Layers3 size={16}/><span>全屏浏览</span></button>}
      {fullHint&&<span role="status">{fullHint}</span>}
      {immersive&&<button className="graph-control graph-inspector-button" onClick={leaveScreen}><X size={16}/><span>退出大屏</span></button>}
    </div>
    <div className="graph-workspace-body" data-inspector={inspectorExpanded}>
      <div className="graph-visualization">
        <div className="graph-stage-light" aria-hidden="true"><div className="graph-stage-base"/></div>
        {spatial&&data?<div className="graph-canvas"><OrbitGraph nodes={nodes} edges={data.edges} colors={entityColors} controls={orbit} directed={data.directed} selected={selection?.id} onNode={activateNode} onEdge={selectRelation} onClear={()=>{setAnchor('');setSelection(undefined);setInspectorExpanded(false);setInspector('list')}}/></div>:<div ref={canvas} className="graph-canvas" role="img" aria-label="交互式知识图谱，可通过实体与来源列表浏览节点"/>}
        {!!nodes.length&&<>
          <div className="graph-canvas-hint">{spatial?'拖动空白旋转 · 拖动节点移动 · 滚轮缩放':'滚轮缩放 · 拖动平移 · 点击追溯'}</div>
          <div className="graph-zoom-controls" role="group" aria-label="画布控制">
            <button aria-label="适应视图" title="适应视图" onClick={()=>spatial?orbit.current?.reset():cy.current?.fit(undefined,40)}><Layers3 size={17}/></button>
            <button aria-label="放大知识图谱" title="放大" onClick={()=>{if(spatial)return orbit.current?.zoom(1.3);const graph=cy.current;if(graph)graph.zoom({level:Math.min(2,graph.zoom()*1.3),renderedPosition:{x:graph.width()/2,y:graph.height()/2}})}}><Plus size={17}/></button>
            <button aria-label="缩小知识图谱" title="缩小" onClick={()=>{if(spatial)return orbit.current?.zoom(1/1.3);const graph=cy.current;if(graph)graph.zoom({level:Math.max(.15,graph.zoom()/1.3),renderedPosition:{x:graph.width()/2,y:graph.height()/2}})}}><Minus size={17}/></button>
          </div>
        </>}
        {!nodes.length&&<div className="graph-visualization-empty">{loading?<div className="ui-loading"><LoaderCircle className="spin"/>正在读取图谱</div>:<EmptyState title={error?'图谱加载失败':connectedOnly&&data?.nodes.length?'当前视图没有关联实体':searched==='*'?'暂无可用图谱':'没有匹配实体'} description={error||(connectedOnly&&data?.nodes.length?'关闭“仅显示有关联实体”可浏览全部发布实体。':data?.message)||'可更换关键词或清除搜索。'}>
          {error&&<button className="primary" onClick={()=>void load(searched)}>重试加载</button>}
        </EmptyState>}</div>}
        {!!nodes.length&&<div className="graph-type-legend" aria-label="图谱图例">
          {types.map(type=><span key={type}><i style={{background:entityColors[type]||fallbackNodeColor}}/>{typeNames[type]||type}</span>)}
          {full&&<small><span className="graph-line-sample"/>知识关系<span className="graph-line-sample is-dashed"/>课程归属</small>}
        </div>}
      </div>
      <aside ref={inspectorPanel} id="graph-source-inspector" className="graph-inspector" data-expanded={inspectorExpanded} hidden={!inspectorExpanded} aria-label="图谱来源详情">
        <div className="graph-inspector-tabs segmented-control"><button aria-pressed={inspector==='list'} onClick={()=>setInspector('list')}>实体列表 <span>{nodes.length}</span></button>
          <button aria-pressed={inspector==='detail'} disabled={!selected} onClick={()=>setInspector('detail')}>来源详情</button></div>
        {inspector==='list'?<div className="graph-entity-list"><label className="search-field"><Search size={15}/><input aria-label="筛选当前视图实体" placeholder="筛选当前视图" value={listFilter} onChange={e=>setListFilter(e.target.value)}/></label>
          {listedNodes.length?<ul>{listedNodes.map(node=><li key={node.id}><button onClick={()=>activateNode(node)}><i style={{background:entityColors[node.properties.entity_type||'']||fallbackNodeColor}}/><span>{node.labels[0]||node.id}<small>{typeNames[node.properties.entity_type||'']||node.properties.entity_type||'未分类'}</small></span><ChevronRight size={16}/></button></li>)}</ul>:<p className="graph-list-empty">{loading?'正在读取实体…':'当前视图没有匹配实体。'}</p>}
        </div>:selected&&<div className="graph-detail" key={selected.id}>
          <button className="text-button" onClick={()=>setInspector('list')}><ArrowLeft size={14}/>返回实体列表</button>
          <h2 tabIndex={-1} ref={detailHeading}>{selected.labels[0]||selected.id}</h2>
          {selected.kind!=='relation'&&<><h3>直接关系 · {incident.length}</h3>{!incident.length&&<p>当前视图没有显示直接关系。</p>}{incident.map(edge=><button className="graph-relation" key={JSON.stringify([edge.raw_id,edge.source,edge.target])} onClick={()=>selectRelation(edge)}>{nameOf(edge.source)} {edge.properties.relation_label} {data?.directed&&!['contrasts_with','intersects_with'].includes(edge.properties.relation_type||'')?'→':'↔'} {nameOf(edge.target)}<ChevronRight size={15}/></button>)}</>}
          <StatusBadge tone={selected.review_status==='correct'?'success':selected.review_status==='error'?'danger':'neutral'}>{judgments[selected.review_status||'']||'原始抽取记录'}</StatusBadge>
          {selected.review_note&&<p>{selected.review_note}</p>}
          <h3>{full?'课件原文与关系说明':data?.release_review?'审核后原文摘录':'原始抽取描述'}</h3><p>{selected.properties.description?.replaceAll('<SEP>','；')||'未记录'}</p>
          {selected.properties.normalization_note&&<p className="graph-normalization-note">术语归一说明：{selected.properties.normalization_note}</p>}
          {full&&selected.kind==='concept'&&<div className="course-concept-meta"><p>涉及章节：{selected.properties.chapter_ids?.map(n=>`第${n}讲`).join('、')}</p><p>原文出现于 {selected.properties.mention_pages} 页</p>{selected.properties.aliases&&<details><summary>术语与别名</summary><p>{selected.properties.aliases.join(' · ')}</p></details>}</div>}
          {selected.kind!=='relation'&&<button className="secondary-link" onClick={()=>{setQuery(selected.id);void load(selected.id)}}><Network size={15}/>展开邻域</button>}
          <h3>课程来源</h3>{selected.sources.map((source,index)=><div className="graph-source" key={index}><button onClick={()=>onSource(source)}><FileText size={16}/><span>{source.name}<small>PDF {source.page_start}{source.page_end!==source.page_start?'–'+source.page_end:''}{source.printed_slide?' · 幻灯片 '+source.printed_slide:''}</small></span><ChevronRight size={15}/></button><details><summary>查看引用片段</summary><p>{source.excerpt||source.text}</p></details></div>)}

          <details className="graph-version-details"><summary>资源版本与原始标识</summary><VersionBadge value={data?.index_id}/><p>原始标识 {selected.raw_id||selected.id}</p><p>快照 {data?.snapshot}</p><p>未映射片段 {selected.missing_chunk_ids?.length??'未记录'}</p><p>{data?.directed?'图谱按有向边存储。':'图谱按无向边存储，语义方向需阅读来源判断。'}</p></details>
          {readonlyChapter?<p>章节图谱供浏览和核对来源，图谱问答使用 40 页版本。</p>:
            <button className="primary" disabled={profile==='expanded'&&!courseDemo} title={profile==='expanded'&&!courseDemo?'当前图谱问答使用原 5 页配置':'转到课程问答'} onClick={()=>onQuestion('请解释 '+(selected.labels[0]||selected.id)+' 及其相关知识点')}>围绕此概念提问</button>}
        </div>}
      </aside>
    </div>
    <footer className="graph-resource-footer"><VersionBadge value={data?.index_id} label="浏览版本"/>
      <span>{full&&metrics?`已扫描 ${metrics.scanned_text_pages} 页文本 · ${metrics.cross_chapter_concepts} 个跨讲概念`:!full?`研究历史视图 · 语义索引 ${semantic?.state==='ready'&&semantic.pages!=null?semantic.pages+' 页':'未就绪'}`:''}</span>
    </footer>
  </section>
}
