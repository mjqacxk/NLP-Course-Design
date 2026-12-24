import {
  BookOpen, CheckCircle2, ChevronDown, FlaskConical, History, LayoutDashboard,
  Layers3, MessageSquare, Network, ScanText, Search,
} from 'lucide-react'
import {useEffect, useId, useRef, useState, type ReactNode} from 'react'

export const navigation = [
  {id: 'home', label: '工作台', group: '探索空间', icon: LayoutDashboard, primary: true},
  {id: 'chat', label: '课程问答', group: '课程学习', icon: MessageSquare, primary: true},
  {id: 'graph', label: '知识图谱', group: '课程学习', icon: Network, primary: true},
  {id: 'review', label: '课程题库', group: '课程学习', icon: CheckCircle2, primary: true},
  {id: 'research', label: '研究概览', group: '研究工作', icon: FlaskConical, primary: true},
  {id: 'library', label: '课件库', group: '课程学习', icon: BookOpen},
  {id: 'learning', label: '学习记录', group: '课程学习', icon: History},
  {id: 'grading', label: '答案评测', group: '研究工作', icon: Layers3},
  {id: 'baseline', label: '交付质量', group: '质量工具', icon: ScanText},
  {id: 'quality', label: '审核档案', group: '质量工具', icon: History},
]

export function NavigationDisclosure({label, icon, children, current=false}: {
  label: string
  icon?: ReactNode
  children: (close: () => void) => ReactNode
  current?: boolean
}) {
  const [open, setOpen] = useState(false)
  const panelId = useId()
  const container = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const closeOutside = (event: PointerEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false)
    }
    const closeOnSearch = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') setOpen(false)
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('keydown', closeOnSearch)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('keydown', closeOnSearch)
    }
  }, [open])

  function close() {
    trigger.current?.focus({preventScroll: true})
    setOpen(false)
  }

  return (
    <div
      ref={container}
      className="navigation-disclosure"
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false)
      }}
      onKeyDown={event => {
        if (open && event.key === 'Escape') {
          event.preventDefault()
          event.stopPropagation()
          close()
        }
      }}
    >
      <button
        type="button"
        ref={trigger}
        className="disclosure-trigger"
        aria-expanded={open}
        aria-controls={panelId}
        data-current={current}
        onClick={() => setOpen(value => !value)}
      >
        {icon}{label}<ChevronDown className="disclosure-chevron" size={14}/>
      </button>
      <div id={panelId} className="disclosure-panel" hidden={!open}>
        {open && children(close)}
      </div>
    </div>
  )
}

function PageLink({item, page}: {item: typeof navigation[number]; page: string}) {
  return (
    <a href={'#' + item.id} aria-current={page === item.id ? 'page' : undefined}>
      <item.icon size={17}/><span>{item.label}</span>
    </a>
  )
}

export function WorkspaceNav({page, onSearch, status}: {
  page: string
  onSearch: () => void
  status: 'loading' | 'ready' | 'limited'
}) {
  const current = navigation.find(item => item.id === page)
  return (
    <header className="workspace-masthead">
      <div className="masthead-inner">
        <a className="masthead-brand" href="#home" aria-label="NLP LAB 工作台首页">
          <span className="masthead-logo"><Network size={21}/></span>
          <span><strong>NLP LAB</strong><small>自然语言处理</small></span>
        </a>
        <nav className="masthead-primary" aria-label="主导航">
          {navigation.filter(item => item.primary).map(item => (
            <PageLink key={item.id} item={item} page={page}/>
          ))}
        </nav>
        <div className="masthead-tools">
          <button type="button" className="masthead-search" aria-label="打开全局搜索" onClick={onSearch}>
            <Search size={17}/><span>搜索</span><kbd>Ctrl K</kbd>
          </button>
          <NavigationDisclosure
            key={page}
            label="更多"
            current={!!current && !current.primary}
          >
            {close => (
              <nav className="masthead-more" aria-label="更多工作区">
                {navigation.filter(item => !item.primary).map(item => (
                  <a key={item.id} href={'#' + item.id} aria-current={page === item.id ? 'page' : undefined} onClick={close}>
                    <item.icon size={17}/>{item.label}
                  </a>
                ))}
              </nav>
            )}
          </NavigationDisclosure>
          <span className="masthead-status" data-status={status}>
            <i/>{status === 'ready' ? '问答在线' : status === 'limited' ? '问答受限' : '连接中'}
          </span>
        </div>
      </div>
    </header>
  )
}
