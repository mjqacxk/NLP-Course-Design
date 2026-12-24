import { useEffect, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  FileText,
  FlaskConical,
  MessageSquare,
  Network,
  ShieldCheck,
} from "lucide-react";
import { VersionBadge } from "./ui";
import { ServiceReadiness, type ModelState } from "./RetrievalControls";
import heroArtwork from "./assets/knowledge-network.webp";

type Release = {
  id: string;
  published_at: string;
  current_catalog?: { state: string };
  completion: { disposed: number; total: number; open_items: number };
  graphs: { key: string; published_nodes: number; published_edges: number }[];
};
type Catalog = {
  latest_catalog?: {
    id: string;
    n: number;
    holdout: number;
    all_types: Record<string, number>;
  };
};
type Document = { id: string; name: string; page_count: number };
export function WorkbenchHome({
  stats,
  models,
  docs,
  history,
  onNavigate,
  onDocument,
  onHistory,
}: {
  stats?: { documents: number; pages: number };
  models?: ModelState;
  docs: Document[];
  history: { id: string; title: string }[];
  onNavigate: (id: string) => void;
  onDocument: (doc: Document) => void;
  onHistory: (id: string) => void;
}) {
  const [release, setRelease] = useState<Release>(),
    [catalog, setCatalog] = useState<Catalog>(),
    [error, setError] = useState(""),
    [revision, setRevision] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setError("");
    async function read<T>(url: string): Promise<T> {
      const r = await fetch(url, { signal: c.signal, cache: "no-store" });
      if (!r.ok) throw new Error("部分研究摘要暂不可用，请重试。");
      return r.json();
    }
    void Promise.allSettled([
      read<Release>("/api/release-review"),
      read<Catalog>("/api/course-rounds/status"),
    ]).then(([r, d]) => {
      if (c.signal.aborted) return;
      if (r.status === "fulfilled") setRelease(r.value);
      else setError(r.reason.message);
      if (d.status === "fulfilled") setCatalog(d.value);
      else setError(d.reason.message);
    });
    return () => c.abort();
  }, [revision]);
  const graph = release?.graphs.find((g) => g.key === "main40");
  const courseGraph = models?.services?.course_graph?.available ? models.services.course_graph.metrics : undefined;
  const metrics = [
    { label: "课件物理页", value: stats?.pages, unit: "页", detail: stats && `${stats.documents} 份课程资料` },
    { label: "问答索引覆盖", value: models?.services?.course_answer?.index?.pages, unit: "页", detail: "全课问答文本索引" },
    { label: "冻结题集 · Silver", value: catalog?.latest_catalog?.n, unit: "题",
      detail: catalog?.latest_catalog && `${Object.keys(catalog.latest_catalog.all_types).length} 类题型 · 自主复核` },
    { label: courseGraph ? "全课图谱概念" : "研究图谱发布实体", value: courseGraph?.concepts ?? graph?.published_nodes, unit: "个",
      detail: courseGraph ? `${courseGraph.semantic_relations} 条知识关系 · ${courseGraph.documents} 讲` : graph && `${graph.published_edges} 条关系 · 40 页研究范围` },
  ];
  return (
    <section className="content-page workbench-home">
      <section className="workbench-hero">
        <div className="workbench-hero-art" aria-hidden="true">
          <img src={heroArtwork} alt="" width={1200} height={800} fetchPriority="high" />
        </div>
        <div className="workbench-hero-copy">
          <span className="workbench-hero-context">自然语言处理 · B+C 课程设计</span>
          <h1><span>语言智能</span>{" "}<span>研究工作台</span></h1>
          <p>课程问答、知识图谱与 LightRAG 复现。每处引用都可回到课件原页。</p>
          <div className="workbench-hero-actions">
            <button className="workbench-hero-primary" onClick={() => onNavigate("chat")}>
              开始问答 <ArrowRight size={17} />
            </button>
            <button className="workbench-hero-secondary" onClick={() => onNavigate("research")}>
              查看研究 <ArrowUpRight size={16} />
            </button>
          </div>
        </div>
      </section>
      {error && (
        <div className="inline-feedback" role="alert">
          {error}
          <button onClick={() => setRevision(r => r + 1)}>重新读取</button>
        </div>
      )}
      <dl className="overview-metrics" aria-label="课程与研究资源">
        {metrics.map(metric => (
          <div key={metric.label}>
            <dt>{metric.label}</dt>
            <dd><strong>{metric.value?.toLocaleString() ?? "—"}</strong><span>{metric.unit}</span></dd>
            {metric.detail && <dd className="overview-metric-detail">{metric.detail}</dd>}
          </div>
        ))}
      </dl>
      <div className="workspace-jump-links">
        <button onClick={() => onNavigate("graph")}>
          <span className="workspace-jump-icon"><Network size={22}/></span>
          <span><strong>探索知识图谱</strong><small>查看实体关系与课件来源</small></span>
          <ArrowRight size={17}/>
        </button>
        <button onClick={() => onNavigate("review")}>
          <span className="workspace-jump-icon"><BookOpen size={22}/></span>
          <span><strong>进入课程题库</strong><small>筛选题型，练习后核对答案</small></span>
          <ArrowRight size={17}/>
        </button>
      </div>
      <div className="home-lower">
        <section className="home-resources">
          <div className="home-section-title">
            <h2>课程资料</h2>
            <button onClick={() => onNavigate("library")}>
              全部课件 <ArrowUpRight size={15} />
            </button>
          </div>
          <div className="home-document-list">
            {docs.slice(0, 3).map((d, i) => (
              <button key={d.id} onClick={() => onDocument(d)}>
                <span className="home-doc-icon">
                  <FileText size={19} />
                </span>
                <span>
                  <small>
                    LECTURE{" "}
                    {d.name.match(/lec(\d+)/i)?.[1]?.padStart(2, "0") ||
                      String(i + 1).padStart(2, "0")}
                  </small>
                  <strong>
                    {d.name
                      .replace(/^lec\d+\s*/i, "")
                      .replace(/\.(pdf|pptx)$/i, "")}
                  </strong>
                </span>
                <em>{d.page_count} 页</em>
                <ArrowUpRight size={16} />
              </button>
            ))}
            {!docs.length && (
              <p className="subtle-message">
                {stats?.documents === 0
                  ? "还没有课程资料，请前往课件库导入。"
                  : "正在读取课程资料…"}
              </p>
            )}
          </div>
        </section>
        <section className="research-spotlight">
          <div className="spotlight-label">
            <FlaskConical size={17} /> 论文复现与课程迁移
          </div>
          <h2>
            LightRAG 的复现与证据改进
          </h2>
          <p>查看证据打包、分项回答与同预算对照，沿原始记录核查每项结论。</p>
          <button onClick={() => onNavigate("research")}>
            打开研究工作区 <ArrowUpRight size={16} />
          </button>
          <a
            href="https://aclanthology.org/2025.findings-emnlp.568/"
            target="_blank"
            rel="noreferrer"
          >
            LightRAG · Findings of EMNLP 2025 <ArrowUpRight size={12} />
          </a>
        </section>
      </div>
      <section className="home-bottom">
        <div>
          <h2>当前服务</h2>
          <ServiceReadiness models={models} />
        </div>
        <div className="home-provenance">
          <ShieldCheck size={18} />
          <div>
            <strong>发布审核</strong>
            <p>
              {release
                ? `结项清单 ${release.completion.disposed} / ${release.completion.total} 条已有处置结论`
                : "正在读取结项清单"}
              {release?.current_catalog?.state === "matched"
                ? " · 目录匹配"
                : ""}
            </p>
            {release && <VersionBadge value={release.id} label="审核版" />}
            <button onClick={() => onNavigate("baseline")}>
              查看审核范围 <ArrowRight size={14} />
            </button>
          </div>
        </div>
      </section>
      {!!history.length && (
        <section className="home-recent">
          <div className="home-section-title">
            <h2>最近对话</h2>
            <button onClick={() => onNavigate("learning")}>
              学习记录 <ArrowUpRight size={15} />
            </button>
          </div>
          <div>
            {history.slice(0, 3).map((h) => (
              <button key={h.id} onClick={() => onHistory(h.id)}>
                <MessageSquare size={16} />
                <span>{h.title}</span>
                <ArrowRight size={15} />
              </button>
            ))}
          </div>
        </section>
      )}
      <footer className="workbench-footer">
        <span>
          NLP LAB <i /> 自然语言处理课程设计
        </span>
      </footer>
    </section>
  );
}
