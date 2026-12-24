import {useEffect, useLayoutEffect, useRef} from 'react'
import type {RefObject} from 'react'

type Node = {id:string; labels:string[]; kind?:string; properties:{entity_type?:string}}
type Edge = {source:string;target:string;kind?:string;properties:{relation_label?:string;relation_type?:string}}
export type OrbitControls = {zoom:(factor:number)=>void;reset:()=>void}
type Point = {x:number;y:number;z:number}
type Props<N extends Node,E extends Edge> = {
  nodes:N[];edges:E[];colors:Record<string,string>;selected?:string;directed:boolean
  controls:RefObject<OrbitControls|null>;onNode:(node:N)=>void;onEdge:(edge:E)=>void;onClear:()=>void
}

export function OrbitGraph<N extends Node,E extends Edge>(props:Props<N,E>) {
  const canvas=useRef<HTMLCanvasElement>(null)
  const live=useRef(props)
  const redraw=useRef<()=>void>(()=>{})
  useLayoutEffect(()=>{live.current=props;redraw.current()},[props])
  const {nodes,edges,controls}=props
  useEffect(()=>{
    const surface=canvas.current!
    const ctx=surface.getContext('2d')
    if(!ctx)return
    // Equal-area spiral on a sphere. The course hub sits at its center.
    const positions=new Map<string,Point>()
    nodes.forEach((n,i)=>{
      const y=1-2*(i+.5)/nodes.length, ring=Math.sqrt(1-y*y), angle=i*Math.PI*(3-Math.sqrt(5))
      positions.set(n.id,n.kind==='course'?{x:0,y:0,z:0}:{x:ring*Math.cos(angle),y,z:ring*Math.sin(angle)})
    })
    // Rasterize stable labels and sphere shading once; dragging only projects and composites them.
    const textures=new Map<string,HTMLCanvasElement>()
    const labels=new Map<string,HTMLCanvasElement>()
    for(const node of nodes){
      const color=live.current.colors[node.properties.entity_type||'other']||'#9cade0'
      if(!textures.has(color)){
        const sprite=document.createElement('canvas');sprite.width=sprite.height=64
        const brush=sprite.getContext('2d')!
        const glow=brush.createRadialGradient(26,24,0,32,32,30)
        glow.addColorStop(0,'#f2f4ff');glow.addColorStop(.38,color);glow.addColorStop(.64,color+'70');glow.addColorStop(1,color+'ab')
        brush.fillStyle=glow;brush.strokeStyle=color;brush.lineWidth=2
        brush.beginPath();brush.arc(32,32,30,0,2*Math.PI);brush.fill();brush.stroke()
        textures.set(color,sprite)
      }
      const label=node.labels[0]||node.id
      const sprite=document.createElement('canvas'),brush=sprite.getContext('2d')!
      brush.font='30px "Microsoft YaHei", sans-serif'
      sprite.width=Math.ceil(brush.measureText(label).width)+12;sprite.height=48
      brush.font='30px "Microsoft YaHei", sans-serif';brush.textBaseline='alphabetic'
      brush.strokeStyle='#07152b';brush.lineWidth=5;brush.strokeText(label,6,34)
      brush.fillStyle='#e0edff';brush.fillText(label,6,34);labels.set(node.id,sprite)
    }
    const links=edges.filter(e=>positions.has(e.source)&&positions.has(e.target))
    let yaw=.32,pitch=-.18,zoom=1,frame=0,w=1,h=1
    let hits:{node:N;x:number;y:number;r:number;k:number;depth:number}[]=[]
    let segments:{edge:E;x:number;y:number;dx:number;dy:number}[]=[]
    let gesture:{id:number;x:number;y:number;lastX:number;lastY:number;moved:boolean;hit?:typeof hits[number]}|undefined
    function paint(){
      if(!ctx)return
      frame=0;ctx.clearRect(0,0,w,h)
      const ca=Math.cos(yaw),sa=Math.sin(yaw),cb=Math.cos(pitch),sb=Math.sin(pitch)
      const size=Math.max(1,Math.min(w*.39,h*.36))*zoom
      hits=nodes.map(node=>{
        const p=positions.get(node.id)!, x=p.x*ca+p.z*sa,z=p.z*ca-p.x*sa
        const depth=z*cb+p.y*sb,k=size*3.6/(3.6-depth)
        return {node,depth,k,x:w/2+x*k,y:h/2+(p.y*cb-z*sb)*k,r:(node.kind==='course'?15:nodes.length>90?5:10)*k/size*Math.sqrt(zoom)}
      }).sort((a,b)=>a.depth-b.depth)
      const byId=new Map(hits.map(item=>[item.node.id,item]))
      const focus=gesture?.hit?.node.id??live.current.selected
      const neighbors=new Set([focus]);segments=[]
      const paths=new Map<string,Path2D>()
      for(const e of links){
        const a=byId.get(e.source)!,b=byId.get(e.target)!,active=e.source===focus||e.target===focus
        if(active){neighbors.add(e.source);neighbors.add(e.target)}
        const dx=b.x-a.x,dy=b.y-a.y
        segments.push({edge:e,x:a.x,y:a.y,dx,dy})
        const key=(active?'active':'base')+(e.kind==='membership'?'Dash':'Line')
        let path=paths.get(key)
        if(!path){path=new Path2D();paths.set(key,path)}
        path.moveTo(a.x,a.y);path.lineTo(b.x,b.y)
        if(active&&e.properties.relation_label){
          ctx.font='12px "Microsoft YaHei", sans-serif';ctx.textAlign='center';ctx.fillStyle='#e1f5ff'
          const arrow=live.current.directed&&!['contrasts_with','intersects_with'].includes(e.properties.relation_type||'')?(dx>=0?' →':' ←'):''
          ctx.fillText(e.properties.relation_label+arrow,(a.x+b.x)/2,(a.y+b.y)/2-4)
        }
      }
      for(const key of ['baseDash','baseLine','activeDash','activeLine']){
        const path=paths.get(key)
        if(!path)continue
        const active=key.startsWith('active')
        ctx.strokeStyle=active?'#96dcff':focus?'#57769a32':'#759dca81';ctx.lineWidth=active?2.3:1
        ctx.setLineDash(key.endsWith('Dash')?[4,4]:[]);ctx.stroke(path)
      }
      ctx.setLineDash([])
      for(const {node,x,y,r,depth} of hits){
        const color=live.current.colors[node.properties.entity_type||'other']||'#9cade0'
        ctx.globalAlpha=focus&&!neighbors.has(node.id)?.43:.82+.16*depth
        ctx.drawImage(textures.get(color)!,x-r,y-r,2*r,2*r)
        if(node.id===focus){ctx.strokeStyle='#fff';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.stroke()}
        const sprite=labels.get(node.id)!, scale=Math.max(10,Math.min(17,11+depth*2+zoom))/30
        ctx.drawImage(sprite,x-sprite.width*scale/2,y+r+14-34*scale,sprite.width*scale,sprite.height*scale)
      }
      ctx.globalAlpha=1
    }
    function schedule(){if(!frame)frame=requestAnimationFrame(paint)}
    redraw.current=schedule
    function changeZoom(f:number){zoom=Math.max(.4,Math.min(5,zoom*f));schedule()}
    controls.current={zoom:changeZoom,reset(){yaw=.32;pitch=-.18;zoom=1;schedule()}}
    const resize=new ResizeObserver(()=>{
      const rect=surface.getBoundingClientRect();w=rect.width;h=rect.height
      const ratio=Math.min(2,window.devicePixelRatio||1)
      surface.width=Math.max(1,Math.round(w*ratio));surface.height=Math.max(1,Math.round(h*ratio))
      ctx.setTransform(ratio,0,0,ratio,0,0);schedule()
    });resize.observe(surface)
    function down(e:PointerEvent){if(gesture||e.button!==0)return
      const rect=surface.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top
      const hit=[...hits].reverse().find(p=>Math.hypot(x-p.x,y-p.y)<=p.r+4)
      gesture={id:e.pointerId,x,y,lastX:x,lastY:y,moved:false,hit};surface.setPointerCapture(e.pointerId)
    }
    function move(e:PointerEvent){if(!gesture||gesture.id!==e.pointerId)return
      const rect=surface.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top
      if(!gesture.moved&&Math.hypot(x-gesture.x,y-gesture.y)<4)return
      const dx=x-gesture.lastX,dy=y-gesture.lastY;gesture.moved=true
      if(gesture.hit){
        const p=positions.get(gesture.hit.node.id)!,u=dx/gesture.hit.k,v=dy/gesture.hit.k
        p.x+=Math.cos(yaw)*u+Math.sin(yaw)*Math.sin(pitch)*v
        p.y+=Math.cos(pitch)*v;p.z+=Math.sin(yaw)*u-Math.cos(yaw)*Math.sin(pitch)*v
        const length=Math.hypot(p.x,p.y,p.z);if(length>2){p.x*=2/length;p.y*=2/length;p.z*=2/length}
      }else{yaw+=dx*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.008))}
      gesture.lastX=x;gesture.lastY=y;schedule()
    }
    function up(e:PointerEvent){if(!gesture||gesture.id!==e.pointerId)return
      const g=gesture;gesture=undefined
      if(!g.moved&&e.type==='pointerup'){
        if(g.hit)live.current.onNode(g.hit.node)
        else{
          const edge=segments.find(s=>{const t=((g.x-s.x)*s.dx+(g.y-s.y)*s.dy)/(s.dx*s.dx+s.dy*s.dy);return t>0&&t<1&&Math.hypot(g.x-s.x-t*s.dx,g.y-s.y-t*s.dy)<4})
          if(edge)live.current.onEdge(edge.edge);else live.current.onClear()
        }
      }
      schedule()
    }
    function wheel(e:WheelEvent){e.preventDefault();changeZoom(Math.exp(-Math.sign(e.deltaY)*.12))}
    surface.addEventListener('pointerdown',down);surface.addEventListener('pointermove',move);surface.addEventListener('pointerup',up);surface.addEventListener('pointercancel',up);surface.addEventListener('wheel',wheel,{passive:false})
    return ()=>{resize.disconnect();cancelAnimationFrame(frame);redraw.current=()=>{};controls.current=null
      surface.removeEventListener('pointerdown',down);surface.removeEventListener('pointermove',move);surface.removeEventListener('pointerup',up);surface.removeEventListener('pointercancel',up);surface.removeEventListener('wheel',wheel)}
  },[nodes,edges,controls])
  return <canvas ref={canvas} aria-label="三维课程知识图谱，可通过实体列表浏览节点" style={{position:'absolute',inset:0,width:'100%',height:'100%',touchAction:'none',cursor:'grab'}}/>
}
