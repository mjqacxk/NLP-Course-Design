import {Component, type ReactNode} from 'react'
import {RotateCw} from 'lucide-react'

export class PageBoundary extends Component<{children:ReactNode},{failed:boolean}>{
  state={failed:false}
  static getDerivedStateFromError(){return {failed:true}}
  render(){
    if(this.state.failed)return <div className="page-load-error" role="alert"><strong>页面暂时未能加载</strong><p>检查本地服务后刷新页面，已保存的学习记录会保留。</p><button className="secondary-link" onClick={()=>window.location.reload()}><RotateCw size={16}/>重新加载</button></div>
    return this.props.children
  }
}
