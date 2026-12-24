import { useRef, useState } from "react";
import {
  Archive,
  ArrowUpRight,
  BookOpen,
  CheckCircle2,
  FileText,
  LayoutGrid,
  List,
  LoaderCircle,
  Network,
  RotateCw,
  Search,
  Upload,
  X,
} from "lucide-react";
import { EmptyState, PageHeader } from "./ui";
import type { ModelState } from "./RetrievalControls";

export type CourseDocument = {
  kg_pages?: number[];
  semantic_pages?: number[];
  id: string;
  name: string;
  size: number;
  page_count: number;
  status: string;
  format?: string;
  error?: string;
  index: { status: string; completed: number; total: number; error?: string };
};
const stages: Record<string, string> = {
  uploaded: "已上传",
  needs_ocr: "需 OCR 解析",
  source_changed: "源文件已变更",
  parsing: "解析中",
  parsed: "解析完成",
  failed: "处理失败",
  interrupted: "已中断",
  indexing: "索引构建中",
  ready: "可检索",
  stale: "需同步",
};

function CourseCover({doc, onOpen}: {doc: CourseDocument; onOpen: () => void}) {
  const src = `/api/documents/${encodeURIComponent(doc.id)}/pages/1/image`;
  const [failed, setFailed] = useState(false);

  if (failed) return null;
  return (
    <button type="button" className="library-cover" aria-label={`预览 ${doc.name} 原页`} onClick={onOpen}>
      <img src={src} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)}/>
      <span><FileText size={14}/>PDF 第 1 页</span>
    </button>
  );
}

export function LibraryWorkspace({
  docs,
  stats,
  models,
  action,
  onUpload,
  onOpen,
  onAction,
  onArchive,
}: {
  docs: CourseDocument[];
  stats?: { documents: number; pages: number; model_ready: boolean };
  models?: ModelState;
  action: string;
  onUpload: (files: FileList | null) => Promise<void>;
  onOpen: (doc: CourseDocument) => void;
  onAction: (doc: CourseDocument, verb: string) => void;
  onArchive: (doc: CourseDocument) => void;
}) {
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState("all"),
    [view, setView] = useState<"grid" | "list">("grid");
  const upload = useRef<HTMLInputElement>(null);
  const visible = docs.filter(
    (d) =>
      d.name.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()) &&
      (filter === "all" ||
        (filter === "graph" ? !!d.kg_pages?.length : d.status === "parsed")),
  );
  return (
    <section className="content-page library-workspace">
      <PageHeader
        eyebrow="COURSE LIBRARY"
        title="课程资料库"
        description="按课件名称检索，打开原页或导入新资料。"
        actions={
          <button
            className="primary"
            disabled={!!action}
            onClick={() => upload.current?.click()}
          >
            {action === "upload" ? (
              <LoaderCircle className="spin" size={17} />
            ) : (
              <Upload size={17} />
            )}
            导入课件
          </button>
        }
      />
      <input
        ref={upload}
        hidden
        type="file"
        multiple
        accept=".pdf,.pptx"
        onChange={(e) => {
          void onUpload(e.target.files).finally(() => {
            if (upload.current) upload.current.value = "";
          });
        }}
      />
      <div className="library-summary">
        <div className="library-summary-copy">
          <span className="library-summary-icon">
            <BookOpen size={26} />
          </span>
          <div>
            <h2>课件收录情况</h2>
          </div>
        </div>
        <div className="library-summary-numbers">
          <div>
            <strong>{stats?.documents ?? "—"}</strong>
            <span>份课程资料</span>
          </div>
          <div>
            <strong>{stats?.pages?.toLocaleString() ?? "—"}</strong>
            <span>个物理页</span>
          </div>
          <div>
            <strong>{docs.filter((d) => d.status === "parsed").length}</strong>
            <span>份已解析</span>
          </div>
        </div>
      </div>
      <div className="library-toolbar">
        <div className="library-filters" role="group" aria-label="课件筛选">
          {[
            ["all", "全部资料", docs.length],
            [
              "parsed",
              "已解析",
              docs.filter((d) => d.status === "parsed").length,
            ],
            [
              "graph",
              "图谱试点",
              docs.filter((d) => !!d.kg_pages?.length).length,
            ],
          ].map(([id, label, count]) => (
            <button
              key={id}
              aria-pressed={filter === id}
              onClick={() => setFilter(String(id))}
            >
              {label}
              <span>{count}</span>
            </button>
          ))}
        </div>
        <div className="library-tools">
          <label className="search-field">
            <Search size={16} />
            <input
              aria-label="搜索课件"
              placeholder="搜索课件…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button aria-label="清除课件搜索" onClick={() => setQuery("")}>
                <X size={14} />
              </button>
            )}
          </label>
          <div
            className="segmented-control library-view"
            role="group"
            aria-label="资料显示方式"
          >
            <button
              aria-label="网格视图"
              aria-pressed={view === "grid"}
              onClick={() => setView("grid")}
            >
              <LayoutGrid size={17} />
            </button>
            <button
              aria-label="列表视图"
              aria-pressed={view === "list"}
              onClick={() => setView("list")}
            >
              <List size={17} />
            </button>
          </div>
        </div>
      </div>
      <div className="library-result-count" role="status">
        {query ? `匹配 ${visible.length} 份资料` : `${visible.length} 份资料`}
        <span>PDF / PPTX · 点击查看课件原页</span>
      </div>
      {!visible.length && (
        <EmptyState
          title={docs.length ? "没有匹配的课件" : "课程资料尚未导入"}
          description={
            docs.length
              ? "更换关键词，或清除筛选查看全部资料。"
              : "导入 PDF 或 PPTX 课件，开始构建课程知识库。"
          }
        >
          <button
            className="secondary-link"
            onClick={() => {
              setQuery("");
              setFilter("all");
              if (!docs.length) upload.current?.click();
            }}
          >
            {docs.length ? "清除筛选" : "导入课件"}
          </button>
        </EmptyState>
      )}
      <div className={"library-documents view-" + view}>
        {visible.map((d, i) => (
          <article className="library-card" key={d.id}>
            <div className="library-card-top">
              <span className="library-file-icon">
                <FileText size={23} />
              </span>
              <span className="library-lecture">
                LECTURE{" "}
                {d.name.match(/lec(\d+)/i)?.[1]?.padStart(2, "0") ||
                  String(i + 1).padStart(2, "0")}
              </span>
              <button
                className="library-archive"
                aria-label={"移出 " + d.name}
                title="移出知识库"
                disabled={!!action}
                onClick={() => onArchive(d)}
              >
                <Archive size={15} />
              </button>
            </div>
            {view === "grid" && d.status === "parsed" && /\.pdf$/i.test(d.name) && d.page_count > 0 && (
              <CourseCover doc={d} onOpen={() => onOpen(d)}/>
            )}
            <div className="library-card-title">
              <h3>
                {d.name
                  .replace(/^lec\d+\s*/i, "")
                  .replace(/\.(pdf|pptx)$/i, "")}
              </h3>
              <p>
                {(d.format || d.name.split(".").pop() || "PDF")
                  .toUpperCase()
                  .replace(/^\./, "")}
                <i /> {d.page_count} 页<i />
                {(d.size / 1048576).toFixed(1)} MB
              </p>
            </div>
            <div className="library-card-tags">
              <span
                className={
                  d.status === "parsed" ? "tag-success" : "tag-neutral"
                }
              >
                <CheckCircle2 size={12} />
                {stages[d.status] || d.status}
              </span>
              {!!d.kg_pages?.length && (
                <span className="tag-graph">
                  <Network size={12} />
                  图谱 {d.kg_pages.length} 页
                </span>
              )}
            </div>
            <div className="library-coverage">
              <div>
                <span>
                  {models?.course_demo?.enabled
                    ? d.semantic_pages?.length
                      ? "已纳入全课问答"
                      : "原页浏览已收录"
                    : stages[d.index.status] || "原页可浏览"}
                </span>
                <small>
                  {d.semantic_pages?.length
                    ? `${d.semantic_pages.length} 页语义索引`
                    : d.status === "parsed"
                      ? "正文已解析"
                      : "正在准备资料"}
                </small>
              </div>
              {!!d.semantic_pages?.length && (
                <progress
                  aria-label={d.name + "语义索引页覆盖"}
                  value={d.semantic_pages.length}
                  max={d.page_count || 1}
                />
              )}
            </div>
            {(d.error || d.index.error) && (
              <p role="status" className="task-error">
                {d.error || d.index.error}
              </p>
            )}
            {d.index.status === "indexing" && (
              <progress
                aria-label={d.name + "索引构建进度"}
                value={d.index.completed}
                max={d.index.total || 1}
              />
            )}
            <footer>
              <button className="library-open" onClick={() => onOpen(d)}>
                查看课件
                <ArrowUpRight size={15} />
              </button>
              {!(models?.course_demo?.enabled && d.status === "parsed") && (
                <button
                  className="library-retry"
                  disabled={
                    !!action ||
                    d.index.status === "indexing" ||
                    ((!stats?.model_ready || !d.kg_pages?.length) &&
                      d.status === "parsed")
                  }
                  title={
                    d.status === "parsed"
                      ? "在获批试点范围内构建图谱"
                      : "重新解析此课件"
                  }
                  onClick={() =>
                    onAction(d, d.status === "parsed" ? "index" : "parse")
                  }
                >
                  <RotateCw size={13} />
                  {d.status === "parsed" ? "构建试点" : "重新解析"}
                </button>
              )}
              <span className="library-file-type">
                {d.name.split(".").pop()?.toUpperCase()}
              </span>
            </footer>
          </article>
        ))}
      </div>
      <button
        className="library-import-zone"
        disabled={!!action}
        onClick={() => upload.current?.click()}
      >
        <Upload size={21} />
        <span>
          <strong>让知识库继续生长</strong>
          <small>导入 PDF、PPTX 课件，自动检查重复资料</small>
        </span>
        <span className="import-plus">+</span>
      </button>
    </section>
  );
}
