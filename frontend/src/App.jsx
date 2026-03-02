import { useState, useRef, useEffect } from "react";
import "./App.css";

const API = "http://localhost:8000";

const PIPELINE_STEPS = [
  { id: 1, label: "Ingesting and preprocessing documents" },
  { id: 2, label: "Adaptive chunking strategy" },
  { id: 3, label: "Generating embeddings and writing to ChromaDB" },
];

function fmtBytes(b) {
  if (b < 1024) return b + " B";
  if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
  return (b / 1048576).toFixed(1) + " MB";
}

function Notification({ msg, type, onDone }) {
  useEffect(() => {
    const t = setTimeout(onDone, 3500);
    return () => clearTimeout(t);
  }, [onDone]);
  return <div className={"notif " + type}>{msg}</div>;
}

function IndexPage({ onNotify }) {
  const [files, setFiles] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState(null);
  const fileRef = useRef();

  function addFiles(incoming) {
    setFiles(prev => {
      const existing = new Set(prev.map(f => f.name));
      return [...prev, ...[...incoming].filter(f => !existing.has(f.name))];
    });
  }

  function removeFile(name) {
    setFiles(f => f.filter(x => x.name !== name));
  }

  async function runIndex() {
    setLoading(true); setStep(1); setResult(null);
    const fd = new FormData();
    files.forEach(f => fd.append("files", f));
    try {
      await new Promise(r => setTimeout(r, 600)); setStep(2);
      await new Promise(r => setTimeout(r, 500)); setStep(3);
      const res = await fetch(API + "/index", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json()).detail);
      const data = await res.json();
      setResult(data);
      onNotify("Indexing complete", "success");
    } catch (e) {
      onNotify(e.message, "error");
    } finally {
      setLoading(false); setStep(0);
    }
  }

  return (
    <div className="page">
      <div className="page-title">Document <em>Indexing</em></div>
      <div className="page-subtitle">Ingest, chunk, and vectorize documents into the knowledge base.</div>

      <div className="card">
        <span className="card-label">Upload Documents</span>
        <div
          className={"dropzone" + (dragging ? " dragover" : "")}
          onDragOver={e => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={e => { e.preventDefault(); setDragging(false); addFiles(e.dataTransfer.files); }}
          onClick={() => fileRef.current.click()}
        >
          <input ref={fileRef} type="file" multiple style={{ display: "none" }}
            accept=".pdf,.docx,.doc,.md,.txt,.py,.js,.ts,.java,.cpp,.go,.rs,.csv,.json,.yaml,.ipynb"
            onChange={e => addFiles(e.target.files)} />
          <div className="drop-icon">up</div>
          <div className="drop-title">Drop files here or click to browse</div>
          <div className="drop-hint">PDF, DOCX, MD, TXT, Python, JS, Java, CSV, JSON, Jupyter</div>
        </div>

        {files.length > 0 && (
          <div className="file-list">
            {files.map(f => (
              <div className="file-row" key={f.name}>
                <span className="file-name">{f.name}</span>
                <span className="file-row-right">
                  <span className="file-size">{fmtBytes(f.size)}</span>
                  <button className="file-remove" onClick={e => { e.stopPropagation(); removeFile(f.name); }}>x</button>
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {loading && (
        <div className="card">
          <span className="card-label">Pipeline Status</span>
          <div className="progress-track">
            {PIPELINE_STEPS.map(s => (
              <div key={s.id} className={"progress-step" + (step === s.id ? " active" : step > s.id ? " done" : "")}>
                <div className="step-indicator">{step > s.id ? "ok" : "0" + s.id}</div>
                <span className="step-label">{s.label}</span>
                {step === s.id && <div className="spinner" />}
              </div>
            ))}
          </div>
        </div>
      )}

      {result && !loading && (
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-value">{result.chunks_created}</div>
            <div className="stat-label">Chunks Indexed</div>
          </div>
          <div className="stat-card">
            <div className={"stat-value stat-status " + (result.embeddings_stored ? "ok" : "fail")}>
              {result.embeddings_stored ? "Stored" : "Failed"}
            </div>
            <div className="stat-label">ChromaDB Status</div>
          </div>
        </div>
      )}

      <button className="btn btn-primary" disabled={!files.length || loading} onClick={runIndex}>
        {loading && <div className="spinner" />}
        {loading ? "Processing..." : "Run Indexing Pipeline"}
      </button>
    </div>
  );
}

function QueryPage({ model, onNotify }) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  async function runQuery() {
    if (!query.trim()) return;
    setLoading(true); setResult(null);
    try {
      const res = await fetch(API + "/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: query }),
      });
      if (!res.ok) throw new Error((await res.json()).detail);
      setResult(await res.json());
    } catch (e) {
      onNotify(e.message, "error");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <div className="page-title">Semantic <em>Query</em></div>
      <div className="page-subtitle">Ask questions across the indexed document corpus. Responses are grounded and cited.</div>

      <div className="card">
        <span className="card-label">Query</span>
        <textarea className="query-input" rows={5}
          placeholder="Enter your question — e.g. What are the indemnification clauses in the vendor contracts?"
          value={query}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) runQuery(); }}
        />
        <div className="query-footer">
          <span className="meta-line">Ctrl + Enter to submit</span>
          <button className="btn btn-primary" disabled={!query.trim() || loading} onClick={runQuery}>
            {loading && <div className="spinner" />}
            {loading ? "Synthesizing..." : "Run Query"}
          </button>
        </div>
      </div>

      {result && (
        <div className="answer-card">
          <div className="answer-header">
            <span className="answer-label">Response</span>
            <span className="answer-meta">{result.chunks_retrieved} chunks retrieved / {result.model}</span>
          </div>
          <div className="answer-body">{result.answer}</div>
          {result.sources && result.sources.length > 0 && (
            <div className="sources-section">
              <div className="sources-label">Sources</div>
              <div className="source-pills">
                {[...new Set(result.sources)].map(s => (
                  <span key={s} className="source-pill">{s}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function DatabasePage({ onNotify }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(false);

  async function refresh() {
    setLoading(true);
    try {
      const res = await fetch(API + "/stats");
      if (!res.ok) throw new Error("Could not reach API");
      setStats(await res.json());
    } catch (e) {
      onNotify(e.message, "error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { refresh(); }, []);

  return (
    <div className="page">
      <div className="page-title">Vector <em>Database</em></div>
      <div className="page-subtitle">ChromaDB collection status and technology stack configuration.</div>

      {stats && (
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-value">{stats.total_chunks.toLocaleString()}</div>
            <div className="stat-label">Total Chunks Indexed</div>
          </div>
          <div className="stat-card">
            <div className="stat-value stat-name">{stats.collection}</div>
            <div className="stat-label">Collection Name</div>
          </div>
        </div>
      )}

      <div className="card">
        <span className="card-label">Stack Configuration</span>
        <table className="stack-table">
          <thead><tr><th>Component</th><th>Technology</th></tr></thead>
          <tbody>
            {[
              ["LLM",           stats ? (stats.model || "Ollama") : "Ollama"],
              ["Embeddings",    "sentence-transformers/all-MiniLM-L6-v2"],
              ["Vector DB",     stats ? "ChromaDB / " + stats.persist_dir : "ChromaDB"],
              ["Distance",      "Cosine similarity"],
              ["Orchestration", "LangGraph"],
              ["Chunking",      "Semantic / Markdown / Code-aware / Fixed"],
            ].map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{v}</td></tr>
            ))}
          </tbody>
        </table>
      </div>

      <button className="btn btn-ghost" onClick={refresh} disabled={loading}>
        {loading && <div className="spinner" />}
        Refresh Statistics
      </button>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState("index");
  const [notif, setNotif] = useState(null);
  const [model, setModel] = useState("llama3.2");

  useEffect(() => {
    fetch(API + "/health").then(r => r.json()).then(d => setModel(d.model)).catch(() => {});
  }, []);

  function onNotify(msg, type) {
    setNotif({ msg, type: type || "info" });
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-brand">
          <div className="brand-mark" />
          <span className="brand-name">RAG <em>Intelligence</em> Platform</span>
        </div>
        <div className="topbar-meta">
          <div className="status-dot" />
          <span className="topbar-model">  <span>{model}</span></span>
        </div>
      </header>

      <nav className="sidebar">
        <div>
          <div className="nav-section-label">Navigation</div>
          {[
            { id: "index",    label: "Index Documents", icon: "+" },
            { id: "query",    label: "Query",            icon: ">" },
            { id: "database", label: "Database",         icon: "=" },
          ].map(n => (
            <div key={n.id} className={"nav-item" + (page === n.id ? " active" : "")} onClick={() => setPage(n.id)}>
              <span className="nav-icon">{n.icon}</span>
              {n.label}
            </div>
          ))}
        </div>
        <div className="sidebar-footer">
          <div className="nav-section-label" style={{ padding: "0 0 0.5rem" }}>Stack</div>
          {[["LLM","Ollama"],["Embed","sentence-transformers"],["DB","ChromaDB"],["Orch","LangGraph"]].map(([k,v]) => (
            <div className="stack-row" key={k}>
              <span className="stack-key">{k}</span>
              <span className="stack-val">{v}</span>
            </div>
          ))}
        </div>
      </nav>

      <main className="main">
        {page === "index"    && <IndexPage    onNotify={onNotify} />}
        {page === "query"    && <QueryPage    model={model} onNotify={onNotify} />}
        {page === "database" && <DatabasePage onNotify={onNotify} />}
      </main>

      {notif && <Notification msg={notif.msg} type={notif.type} onDone={() => setNotif(null)} />}
    </div>
  );
}