import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, FileText, Search, X } from "lucide-react";
import { navigation } from "./WorkspaceNav";

export function CommandPalette({
  open,
  onClose,
  onNavigate,
  docs,
  onDocument,
}: {
  open: boolean;
  onClose: () => void;
  onNavigate: (id: string) => void;
  docs: { id: string; name: string; page_count: number }[];
  onDocument: (id: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null),
    input = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState(""),
    [selected, setSelected] = useState(0);
  const term = query.trim().toLocaleLowerCase();
  const results = [
    ...navigation
      .filter((n) => (n.label + n.group).toLocaleLowerCase().includes(term))
      .map((n) => ({
        id: "nav-" + n.id,
        label: n.label,
        detail: n.group,
        icon: n.icon,
        action: () => onNavigate(n.id),
      })),
    ...docs
      .filter((d) => d.name.toLocaleLowerCase().includes(term))
      .slice(0, 8)
      .map((d) => ({
        id: "doc-" + d.id,
        label: d.name,
        detail: d.page_count + " 页 · 课程资料",
        icon: FileText,
        action: () => onDocument(d.id),
      })),
  ];
  useEffect(() => {
    if (!open) {
      dialog.current?.close();
      return;
    }
    const previous =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    setQuery("");
    setSelected(0);
    dialog.current?.showModal();
    input.current?.focus();
    return () => {
      dialog.current?.close();
      previous?.isConnected && previous.focus();
    };
  }, [open]);
  const active = Math.min(selected, Math.max(0, results.length - 1));
  useEffect(() => {
    if (open)
      document
        .getElementById(results[active]?.id)
        ?.scrollIntoView({ block: "nearest" });
  }, [active, open, query]);
  function run(index: number) {
    if (!results[index]) return;
    results[index].action();
    onClose();
  }
  return (
    <dialog
      className="command-dialog"
      ref={dialog}
      aria-label="搜索工作区"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
    >
      <div className="command-content">
        <div className="command-search">
          <Search size={21} />
          <input
            ref={input}
            role="combobox"
            aria-expanded={open}
            aria-controls="workspace-command-results"
            aria-activedescendant={results[active]?.id}
            aria-autocomplete="list"
            aria-label="搜索页面或课件"
            placeholder="搜索功能、页面或课程资料…"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelected(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setSelected((i) => Math.min(i + 1, results.length - 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSelected((i) => Math.max(i - 1, 0));
              } else if (e.key === "Enter") {
                e.preventDefault();
                run(active);
              }
            }}
          />
          <button aria-label="关闭搜索" onClick={onClose}>
            <X size={18} />
          </button>
        </div>
        <div
          className="command-list"
          id="workspace-command-results"
          role="listbox"
          aria-label="搜索结果"
        >
          {results.map((r, i) => (
            <button
              role="option"
              aria-selected={active === i}
              id={r.id}
              key={r.id}
              className={active === i ? "selected" : ""}
              onMouseEnter={() => setSelected(i)}
              onClick={() => run(i)}
            >
              <span className="command-item-icon">
                <r.icon size={18} />
              </span>
              <span>
                <strong>{r.label}</strong>
                <small>{r.detail}</small>
              </span>
              <ArrowUpRight size={16} />
            </button>
          ))}
          {!results.length && (
            <div className="command-empty">
              <Search size={24} />
              <strong>没有找到匹配项</strong>
              <p>试试“图谱”“评测”，或课件名称中的关键词。</p>
            </div>
          )}
        </div>
        <div className="command-footer">
          <span>
            <kbd>↑</kbd>
            <kbd>↓</kbd> 选择 <kbd>Enter</kbd> 打开
          </span>
          <span>
            <kbd>Esc</kbd> 关闭
          </span>
        </div>
      </div>
    </dialog>
  );
}
