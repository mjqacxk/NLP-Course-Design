import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  FileText,
  LoaderCircle,
  Search,
  X,
} from "lucide-react";
import type { CourseSource } from "./SourceViewer";
import { EmptyState, VersionBadge } from "./ui";
type Question = {
  id: string;
  question: string;
  answer: string;
  type: string;
  split?: string;
  review_route: string;
  sources: Record<string, CourseSource>;
  points: { claim?: string; quote?: string; source?: string }[];
};
const categories: Record<string, string> = {
  definition: "概念定义",
  principle: "机制原理",
  comparison: "方法比较",
  cross_chapter: "跨课件",
  numeric_formula: "数值与公式",
  source_short_answer: "原文短答",
};
export function CourseQuestionBank({
  onSource,
}: {
  onSource: (s: CourseSource) => void;
}) {
  const bank = useRef<HTMLElement>(null),
    detailHeading = useRef<HTMLHeadingElement>(null);
  const [questions, setQuestions] = useState<Question[]>([]),
    [version, setVersion] = useState(""),
    [loading, setLoading] = useState(true),
    [error, setError] = useState(""),
    [revision, setRevision] = useState(0);
  const [query, setQuery] = useState(""),
    [type, setType] = useState("all"),
    [page, setPage] = useState(0),
    [selected, setSelected] = useState(""),
    [answer, setAnswer] = useState(false);
  useEffect(() => {
    const c = new AbortController();
    setLoading(true);
    setError("");
    void fetch("/api/course-rounds/dataset/latest", {
      cache: "no-store",
      signal: c.signal,
    })
      .then(async (r) => {
        if (!r.ok) throw new Error("课程题集读取失败（HTTP " + r.status + "）");
        return r.json();
      })
      .then((r) => {
        if (!c.signal.aborted) {
          setQuestions(r.questions);
          setVersion(r.id || r.manifest?.id || r.catalog?.id || "");
        }
      })
      .catch((e) => {
        if (!c.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!c.signal.aborted) setLoading(false);
      });
    return () => c.abort();
  }, [revision]);
  const term = query.trim().toLocaleLowerCase(),
    visible = questions.filter(
      (q) =>
        (type === "all" || q.type === type) &&
        [q.question, ...Object.values(q.sources).map((s) => s.name)].some((s) =>
          s.toLocaleLowerCase().includes(term),
        ),
    );
  const pages = Math.ceil(visible.length / 12),
    current = visible.find((q) => q.id === selected);
  useEffect(() => {
    if (selected) {
      bank.current?.scrollIntoView({ block: "start" });
      detailHeading.current?.focus({ preventScroll: true });
    }
  }, [selected]);
  function paginate(next: number) {
    setPage(next);
    bank.current?.scrollIntoView({ block: "start" });
  }
  function reset() {
    setPage(0);
    setSelected("");
    setAnswer(false);
  }
  return (
    <section ref={bank} className="question-bank" aria-label="课程冻结题库">
      <div className="bank-heading">
        <div>
          <h2>冻结题集</h2>
          <p>
            {loading
              ? "正在读取冻结题集…"
              : `${questions.length} 道课程练习 · 自主 Silver 标签 · 每题可核对原文`}
          </p>
        </div>
        <a
          className="secondary-link"
          href="/api/course-rounds/dataset/latest"
          target="_blank"
          rel="noreferrer"
        >
          导出题集 <ArrowUpRight size={15} />
        </a>
      </div>
      <div className="bank-filters">
        <div role="group" aria-label="题目类型">
          {["all", ...Object.keys(categories)].map((key) => (
            <button
              key={key}
              aria-pressed={type === key}
              onClick={() => {
                setType(key);
                reset();
              }}
            >
              {key === "all" ? "全部题目" : categories[key]}
              <span>
                {key === "all"
                  ? questions.length
                  : questions.filter((q) => q.type === key).length}
              </span>
            </button>
          ))}
        </div>
        <label className="search-field">
          <Search size={16} />
          <input
            aria-label="搜索课程题目"
            placeholder="搜索问题或课件…"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              reset();
            }}
          />
          {query && (
            <button
              aria-label="清除题目搜索"
              onClick={() => {
                setQuery("");
                reset();
              }}
            >
              <X size={14} />
            </button>
          )}
        </label>
      </div>
      {loading ? (
        <div className="page-loading" role="status">
          <LoaderCircle className="spin" />
          正在加载课程题集
        </div>
      ) : error ? (
        <EmptyState title="暂时无法读取题集" description={error}>
          <button className="primary" onClick={() => setRevision((r) => r + 1)}>
            重新读取
          </button>
        </EmptyState>
      ) : current ? (
        <article className="bank-detail">
          <button className="text-button" onClick={() => setSelected("")}>
            <ArrowLeft size={15} />
            返回题目列表
          </button>
          <div className="bank-detail-meta">
            <span>{categories[current.type] || current.type}</span>
            <span>Silver · 自主复核</span>
            <code>{current.id}</code>
          </div>
          <h3 ref={detailHeading} tabIndex={-1}>
            {current.question}
          </h3>
          <div className="bank-detail-actions">
            <button className="primary" onClick={() => setAnswer((v) => !v)}>
              {answer ? "收起参考答案" : "查看参考答案"}
              <BookOpen size={16} />
            </button>
            <span>先独立思考，再对照原文。</span>
          </div>
          {answer && (
            <div className="bank-answer">
              <span className="eyebrow">REFERENCE ANSWER</span>
              <p>{current.answer}</p>
              {!!current.points?.length && (
                <details>
                  <summary>得分点与原文依据</summary>
                  {current.points.map((p, i) => (
                    <div key={i}>
                      <p>{p.claim || p.quote}</p>
                      {p.claim && p.quote && <blockquote>{p.quote}</blockquote>}
                    </div>
                  ))}
                </details>
              )}
            </div>
          )}
          <div className="bank-source-heading">
            <FileText size={16} />
            课件依据 · {Object.keys(current.sources).length} 处
          </div>
          <div className="bank-sources">
            {Object.entries(current.sources).map(([key, s]) => (
              <button
                key={key}
                onClick={() =>
                  onSource({
                    ...s,
                    excerpt:
                      current.points?.find((p) => p.source === key)?.quote ??
                      s.excerpt,
                  })
                }
              >
                <FileText size={17} />
                <span>
                  <strong>{s.name}</strong>
                  <small>PDF 第 {s.page_start} 页 · 查看原页</small>
                </span>
                <ArrowUpRight size={16} />
              </button>
            ))}
          </div>
        </article>
      ) : (
        <>
          <div className="bank-count" role="status">
            {query
              ? `匹配 ${visible.length} 道题目`
              : `共 ${visible.length} 道题目`}
            <span>点击题目，展开参考答案与来源</span>
          </div>
          {!visible.length ? (
            <EmptyState
              title="没有匹配的题目"
              description="换个关键词，或选择其他题型。"
            />
          ) : (
            <div className="question-grid">
              {visible.slice(page * 12, page * 12 + 12).map((q) => (
                <button
                  className="question-card"
                  key={q.id}
                  onClick={() => {
                    setSelected(q.id);
                    setAnswer(false);
                  }}
                >
                  <div>
                    <span className="question-type">
                      {categories[q.type] || q.type}
                    </span>
                  </div>
                  <h3>{q.question}</h3>
                  <footer>
                    <span>
                      <FileText size={13} />
                      {Object.keys(q.sources).length} 处原文依据
                    </span>
                    <ArrowUpRight size={17} />
                  </footer>
                </button>
              ))}
            </div>
          )}
          {pages > 1 && (
            <div className="bank-pagination">
              <span>
                第 {page + 1} / {pages} 页
              </span>
              <div>
                <button
                  className="secondary-link"
                  aria-label="上一页题目"
                  disabled={!page}
                  onClick={() => paginate(page - 1)}
                >
                  <ArrowLeft size={15} />
                  上一页
                </button>
                <button
                  className="secondary-link"
                  aria-label="下一页题目"
                  disabled={page >= pages - 1}
                  onClick={() => paginate(page + 1)}
                >
                  下一页
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>
          )}
        </>
      )}
      {version && (
        <div className="bank-version">
          <VersionBadge value={version} label="冻结版本" />
        </div>
      )}
    </section>
  );
}
