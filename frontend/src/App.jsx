import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  consolidateMemories,
  createMemory,
  deleteAllUserMemories,
  deleteSingleMemory,
  listMemories,
  pruneMemories,
} from "./api/memories";
import { listReviewQueue } from "./api/reviews";
import ReviewWorkspace from "./components/ReviewWorkspace.jsx";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "memories", label: "Memories" },
  { id: "review", label: "Human Review" },
  { id: "add", label: "Add Memory" },
  { id: "maintenance", label: "Maintenance" },
];

const CATEGORY_META = {
  task_outcome: { label: "Task Outcomes", color: "#5e50f9" },
  domain_fact: { label: "Domain Facts", color: "#00c292" },
  user_preference: { label: "User Preferences", color: "#2563eb" },
};

function formatDate(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [userIdInput, setUserIdInput] = useState("default_user");
  const [activeUserId, setActiveUserId] = useState("default_user");
  const [searchQuery, setSearchQuery] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("");

  const [memoriesData, setMemoriesData] = useState({
    user_id: "default_user",
    total: 0,
    counts_by_category: { task_outcome: 0, domain_fact: 0, user_preference: 0 },
    memories: [],
  });
  const [loading, setLoading] = useState(false);
  const [queueItems, setQueueItems] = useState([]);
  const [busyAction, setBusyAction] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");

  // Add-memory form state
  const [newCategory, setNewCategory] = useState("domain_fact");
  const [newContent, setNewContent] = useState("");
  const [newTools, setNewTools] = useState("");
  const [newWorked, setNewWorked] = useState(true);
  const [newImportance, setNewImportance] = useState("1.0");

  const deleteDialogRef = useRef(null);
  const tabRefs = useRef({});

  const fetchMemories = useCallback(async (uid, query, category) => {
    setLoading(true);
    setErrorMessage("");
    try {
      const data = await listMemories(uid, { query, category });
      setMemoriesData(data);
    } catch (err) {
      setErrorMessage(err.message || "Failed to load memories.");
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchQueue = useCallback(async (uid) => {
    try {
      const items = await listReviewQueue({ user_id: uid });
      setQueueItems(items);
    } catch {
      // Queue errors surface via main refresh if backend is down
    }
  }, []);

  useEffect(() => {
    fetchMemories(activeUserId, "", "");
    fetchQueue(activeUserId);
  }, [activeUserId, fetchMemories, fetchQueue]);

  const stats = useMemo(() => {
    const items = memoriesData.memories || [];
    if (items.length === 0) {
      return { avgEffective: 0, avgImportance: 0, totalHits: 0, workedPct: 0 };
    }
    const effSum = items.reduce((acc, m) => acc + (m.effective_score || 0), 0);
    const impSum = items.reduce((acc, m) => acc + (m.record.importance || 0), 0);
    const hitsSum = items.reduce((acc, m) => acc + (m.record.access_count || 0), 0);
    const workedCount = items.filter((m) => m.record.worked).length;
    return {
      avgEffective: effSum / items.length,
      avgImportance: impSum / items.length,
      totalHits: hitsSum,
      workedPct: Math.round((workedCount / items.length) * 100),
    };
  }, [memoriesData.memories]);

  function handleTabKeyDown(e, index) {
    let nextIndex = null;
    if (e.key === "ArrowRight") nextIndex = (index + 1) % TABS.length;
    if (e.key === "ArrowLeft") nextIndex = (index - 1 + TABS.length) % TABS.length;
    if (e.key === "Home") nextIndex = 0;
    if (e.key === "End") nextIndex = TABS.length - 1;
    if (nextIndex === null) return;

    e.preventDefault();
    const nextTab = TABS[nextIndex];
    setActiveTab(nextTab.id);
    tabRefs.current[nextTab.id]?.focus();
  }

  function handleSwitchUser(e) {
    e.preventDefault();
    const trimmed = userIdInput.trim();
    if (!trimmed) return;
    setStatusMessage("");
    setSearchQuery("");
    setCategoryFilter("");
    setActiveUserId(trimmed);
  }

  function handleTopSearchSubmit(e) {
    e.preventDefault();
    setActiveTab("memories");
    fetchMemories(activeUserId, searchQuery, categoryFilter);
  }

  function handleCategoryChip(category) {
    setCategoryFilter(category);
    fetchMemories(activeUserId, searchQuery, category);
  }

  function handleResetFilters() {
    setSearchQuery("");
    setCategoryFilter("");
    fetchMemories(activeUserId, "", "");
  }

  async function handleCreateMemory(e) {
    e.preventDefault();
    const content = newContent.trim();
    if (!content) return;

    setBusyAction("create");
    setErrorMessage("");
    setStatusMessage("");
    try {
      const toolsUsed = newTools
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      await createMemory(activeUserId, {
        category: newCategory,
        content,
        tools_used: toolsUsed,
        worked: newWorked,
        importance: Number(newImportance) || 1.0,
      });
      setNewContent("");
      setNewTools("");
      setStatusMessage(`Saved memory for "${activeUserId}".`);
      await fetchMemories(activeUserId, searchQuery, categoryFilter);
      setActiveTab("memories");
    } catch (err) {
      setErrorMessage(err.message || "Could not create memory.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleConsolidate() {
    setBusyAction("consolidate");
    setErrorMessage("");
    setStatusMessage("");
    try {
      const res = await consolidateMemories(activeUserId);
      setStatusMessage(
        `Consolidated ${res.merged_clusters} cluster(s), merged ${res.removed_count} duplicate(s).`,
      );
      await fetchMemories(activeUserId, searchQuery, categoryFilter);
    } catch (err) {
      setErrorMessage(err.message || "Consolidation failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handlePrune() {
    setBusyAction("prune");
    setErrorMessage("");
    setStatusMessage("");
    try {
      const res = await pruneMemories(activeUserId);
      setStatusMessage(`Pruned ${res.pruned_count} stale memory record(s).`);
      await fetchMemories(activeUserId, searchQuery, categoryFilter);
    } catch (err) {
      setErrorMessage(err.message || "Prune failed.");
    } finally {
      setBusyAction("");
    }
  }

  async function handleDeleteSingle(memoryId) {
    setBusyAction(`delete-${memoryId}`);
    setErrorMessage("");
    setStatusMessage("");
    try {
      await deleteSingleMemory(activeUserId, memoryId);
      setStatusMessage("Deleted memory.");
      await fetchMemories(activeUserId, searchQuery, categoryFilter);
    } catch (err) {
      setErrorMessage(err.message || "Delete failed.");
    } finally {
      setBusyAction("");
    }
  }

  function openDeleteAllModal() {
    deleteDialogRef.current?.showModal();
  }

  async function handleDeleteDialogClose(e) {
    const dialog = e.currentTarget;
    const choice = dialog.returnValue;
    dialog.returnValue = "";
    if (choice !== "confirm") return;

    setBusyAction("delete-all");
    setErrorMessage("");
    setStatusMessage("");
    try {
      const res = await deleteAllUserMemories(activeUserId);
      setStatusMessage(`Deleted all ${res.deleted_count} memories for "${activeUserId}".`);
      await fetchMemories(activeUserId, "", "");
    } catch (err) {
      setErrorMessage(err.message || "Failed to delete user memories.");
    } finally {
      setBusyAction("");
    }
  }

  const pendingReviewCount = queueItems.filter((item) => item.status === "pending").length;

  const counts = memoriesData.counts_by_category || {};
  const maxCategoryCount = Math.max(
    1,
    counts.task_outcome || 0,
    counts.domain_fact || 0,
    counts.user_preference || 0,
  );

  return (
    <div className="app-shell">
      <header className="navbar">
        <div className="navbar-top">
          <search className="top-search-wrap">
            <form className="top-search-form" onSubmit={handleTopSearchSubmit}>
              <label htmlFor="global-search" className="visually-hidden">
                Semantic search across memories
              </label>
              <input
                id="global-search"
                name="q"
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search memories semantically..."
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
              />
              <button type="submit" className="btn btn-soft" disabled={loading}>
                {loading ? "..." : "Search"}
              </button>
            </form>
          </search>

          <div className="brand-mark">
            <span className="brand-dot" aria-hidden="true" />
            <span>AgentMem</span>
          </div>

          <form className="user-switcher" onSubmit={handleSwitchUser}>
            <label htmlFor="user-id-input" className="visually-hidden">
              Active User ID
            </label>
            <input
              id="user-id-input"
              name="user_id"
              type="text"
              value={userIdInput}
              onChange={(e) => setUserIdInput(e.target.value)}
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              required
            />
            <button type="submit" className="btn btn-mint">
              Switch User
            </button>
          </form>
        </div>

        <div className="navbar-tabs" role="tablist" aria-label="Memory dashboard sections">
          {TABS.map((tab, index) => {
            const isSelected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[tab.id] = el;
                }}
                type="button"
                role="tab"
                id={`tab-${tab.id}`}
                aria-selected={isSelected}
                tabIndex={isSelected ? 0 : -1}
                className="nav-tab"
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, index)}
              >
                {tab.label}
                {tab.id === "memories" && (
                  <span className="tab-count">{memoriesData.total}</span>
                )}
                {tab.id === "review" && pendingReviewCount > 0 && (
                  <span className="tab-count tab-count-alert">{pendingReviewCount}</span>
                )}
              </button>
            );
          })}
        </div>
      </header>

      <main className="page-container">
        <div className="welcome-row">
          <div>
            <h1>Hi, {activeUserId}</h1>
            <p className="subtitle">
              Long-term ChromaDB memory inspector · {memoriesData.total} stored record(s)
            </p>
          </div>
          <div className="welcome-actions">
            <button
              type="button"
              className="btn btn-outline"
              onClick={() => {
                fetchMemories(activeUserId, searchQuery, categoryFilter);
                fetchQueue(activeUserId);
              }}
              disabled={loading}
            >
              {loading ? "Refreshing..." : "Refresh"}
            </button>
            <button
              type="button"
              className="btn btn-mint"
              onClick={() => setActiveTab("add")}
            >
              + Add Memory
            </button>
          </div>
        </div>

        <div aria-live="polite" className="announcements">
          {statusMessage && <div className="banner banner-success">{statusMessage}</div>}
          {errorMessage && <div className="banner banner-error">{errorMessage}</div>}
        </div>

        {/* TAB 1: OVERVIEW */}
        <section
          role="tabpanel"
          id="panel-overview"
          aria-labelledby="tab-overview"
          hidden={activeTab !== "overview"}
        >
          <div className="overview-top-grid">
            <article className="card">
              <div className="card-header">
                <h2>Memory Breakdown by Category</h2>
                <span className="muted">Weighted distribution</span>
              </div>
              <div className="bar-list">
                {Object.entries(CATEGORY_META).map(([key, meta]) => {
                  const val = counts[key] || 0;
                  const pct = Math.round((val / maxCategoryCount) * 100);
                  return (
                    <div key={key} className="bar-row">
                      <span className="bar-label">{meta.label}</span>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{ width: `${pct}%`, background: meta.color }}
                        />
                      </div>
                      <strong className="bar-num">{val}</strong>
                    </div>
                  );
                })}
              </div>
              <p className="card-footnote">
                Memories are retrieved by semantic similarity multiplied by time-decayed importance.
              </p>
            </article>

            <article className="card hero-mint-card">
              <p className="hero-eyebrow">Memory Health</p>
              <div className="hero-metric">{stats.workedPct}%</div>
              <p className="hero-caption">
                of remembered approaches succeeded · avg effective score{" "}
                <strong>{stats.avgEffective.toFixed(2)}</strong>
              </p>
              <button
                type="button"
                className="btn btn-hero-light"
                onClick={() => setActiveTab("memories")}
              >
                Explore All Memories
              </button>
            </article>
          </div>

          <div className="kpi-grid">
            <article className="card kpi-card kpi-indigo">
              <strong className="kpi-value">{memoriesData.total}</strong>
              <span className="kpi-label">Total Memories</span>
              <span className="kpi-sub">User: {activeUserId}</span>
            </article>
            <article className="card kpi-card kpi-mint">
              <strong className="kpi-value">{stats.avgImportance.toFixed(2)}</strong>
              <span className="kpi-label">Avg Importance</span>
              <span className="kpi-sub">Scale 0.0 – 5.0</span>
            </article>
            <article className="card kpi-card kpi-blue">
              <strong className="kpi-value">{stats.totalHits}</strong>
              <span className="kpi-label">Total Retrieval Hits</span>
              <span className="kpi-sub">Reinforces usefulness</span>
            </article>
            <article className="card kpi-card kpi-amber">
              <strong className="kpi-value">{counts.user_preference || 0}</strong>
              <span className="kpi-label">User Preferences</span>
              <span className="kpi-sub">Injected into planning</span>
            </article>
          </div>

          <article className="card">
            <div className="card-header">
              <h2>Recent Top Memories</h2>
              <button
                type="button"
                className="link-btn"
                onClick={() => setActiveTab("memories")}
              >
                View all →
              </button>
            </div>
            {memoriesData.memories.length === 0 ? (
              <p className="empty-inline">
                No memories stored yet for <strong>{activeUserId}</strong>. Add one or run a task!
              </p>
            ) : (
              <ul className="compact-list">
                {memoriesData.memories.slice(0, 4).map(({ record, effective_score }) => (
                  <li key={record.id} className="compact-row">
                    <span
                      className="cat-dot"
                      style={{ background: CATEGORY_META[record.category]?.color || "#64748b" }}
                    />
                    <span className="compact-content">{record.content}</span>
                    <span className="compact-score">score {effective_score.toFixed(2)}</span>
                  </li>
                ))}
              </ul>
            )}
          </article>
        </section>

        {/* TAB 2: MEMORIES EXPLORER */}
        <section
          role="tabpanel"
          id="panel-memories"
          aria-labelledby="tab-memories"
          hidden={activeTab !== "memories"}
        >
          <div className="card filter-bar">
            <div className="pill-group" role="group" aria-label="Filter by category">
              <button
                type="button"
                className={`pill ${categoryFilter === "" ? "pill-active" : ""}`}
                onClick={() => handleCategoryChip("")}
              >
                All ({memoriesData.total})
              </button>
              {Object.entries(CATEGORY_META).map(([key, meta]) => (
                <button
                  key={key}
                  type="button"
                  className={`pill ${categoryFilter === key ? "pill-active" : ""}`}
                  onClick={() => handleCategoryChip(key)}
                >
                  {meta.label}
                </button>
              ))}
            </div>

            {(searchQuery || categoryFilter) && (
              <button type="button" className="btn btn-outline" onClick={handleResetFilters}>
                Clear Filters
              </button>
            )}
          </div>

          {memoriesData.memories.length === 0 ? (
            <div className="card empty-state">
              No memories match your current filter for <strong>{activeUserId}</strong>.
            </div>
          ) : (
            <ul className="memory-list">
              {memoriesData.memories.map(({ record, effective_score, similarity }) => (
                <li key={record.id} className="card memory-card">
                  <div className="memory-card-top">
                    <div className="badges">
                      <span className={`badge badge-${record.category}`}>
                        {CATEGORY_META[record.category]?.label || record.category}
                      </span>
                      <span className={`badge ${record.worked ? "badge-worked" : "badge-failed"}`}>
                        {record.worked ? "WORKED" : "FAILED"}
                      </span>
                      {similarity !== null && similarity !== undefined && (
                        <span className="badge badge-sim">sim {similarity.toFixed(2)}</span>
                      )}
                    </div>

                    <button
                      type="button"
                      className="btn-delete-subtle"
                      onClick={() => handleDeleteSingle(record.id)}
                      disabled={busyAction !== ""}
                      aria-label={`Delete memory ${record.id}`}
                    >
                      Delete
                    </button>
                  </div>

                  <p className="memory-content">{record.content}</p>
                  {record.plan_summary && (
                    <p className="memory-plan">Plan: {record.plan_summary}</p>
                  )}

                  <div className="memory-meta">
                    <span>Effective: <strong>{effective_score.toFixed(2)}</strong></span>
                    <span>Importance: <strong>{record.importance.toFixed(2)}</strong></span>
                    <span>Hits: <strong>{record.access_count}</strong></span>
                    <span>Last used: {formatDate(record.last_accessed_at)}</span>
                  </div>

                  {record.tools_used.length > 0 && (
                    <div className="tool-pills">
                      {record.tools_used.map((tool) => (
                        <span key={tool} className="tool-pill">{tool}</span>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* TAB 3: ADD MEMORY (DEDICATED VIEW) */}
        <section
          role="tabpanel"
          id="panel-add"
          aria-labelledby="tab-add"
          hidden={activeTab !== "add"}
        >
          <article className="card form-card">
            <h2>Add Memory or Preference for “{activeUserId}”</h2>
            <p className="subtitle">
              Seed domain facts or user preferences directly into ChromaDB for future planning runs.
            </p>

            <form onSubmit={handleCreateMemory} className="add-form">
              <div className="field">
                <label htmlFor="new-category">Category</label>
                <select
                  id="new-category"
                  name="category"
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                >
                  <option value="domain_fact">Domain Fact</option>
                  <option value="user_preference">User Preference</option>
                  <option value="task_outcome">Task Outcome</option>
                </select>
              </div>

              <div className="field">
                <label htmlFor="new-content">Memory Content *</label>
                <textarea
                  id="new-content"
                  name="content"
                  rows={4}
                  value={newContent}
                  onChange={(e) => setNewContent(e.target.value)}
                  placeholder="e.g. Always include SQL row counts and average latency in markdown summaries."
                  required
                />
              </div>

              <div className="field">
                <label htmlFor="new-tools">Tools Used (comma-separated)</label>
                <input
                  id="new-tools"
                  name="tools_used"
                  type="text"
                  value={newTools}
                  onChange={(e) => setNewTools(e.target.value)}
                  placeholder="database_query, file_write"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                />
              </div>

              <div className="field-row">
                <div className="field">
                  <label htmlFor="new-importance">Initial Importance (0.0 – 5.0)</label>
                  <input
                    id="new-importance"
                    name="importance"
                    type="text"
                    inputMode="decimal"
                    value={newImportance}
                    onChange={(e) => setNewImportance(e.target.value)}
                  />
                </div>

                <div className="checkbox-field">
                  <input
                    id="new-worked"
                    name="worked"
                    type="checkbox"
                    checked={newWorked}
                    onChange={(e) => setNewWorked(e.target.checked)}
                  />
                  <label htmlFor="new-worked">Approach worked</label>
                </div>
              </div>

              <div className="form-footer">
                <button
                  type="button"
                  className="btn btn-outline"
                  onClick={() => setActiveTab("memories")}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-mint" disabled={busyAction !== ""}>
                  {busyAction === "create" ? "Saving..." : "Save Memory"}
                </button>
              </div>
            </form>
          </article>
        </section>

        {/* TAB 4: MAINTENANCE & PRIVACY */}
        <section
          role="tabpanel"
          id="panel-maintenance"
          aria-labelledby="tab-maintenance"
          hidden={activeTab !== "maintenance"}
        >
          <div className="maintenance-grid">
            <article className="card action-card">
              <h2>Consolidate Duplicates</h2>
              <p className="subtitle">
                Cluster near-duplicate memories in the same category and ask Gemini to merge them
                into one high-signal summary.
              </p>
              <button
                type="button"
                className="btn btn-indigo"
                onClick={handleConsolidate}
                disabled={busyAction !== ""}
              >
                {busyAction === "consolidate" ? "Consolidating..." : "Run Consolidation"}
              </button>
            </article>

            <article className="card action-card">
              <h2>Decay &amp; Prune Stale</h2>
              <p className="subtitle">
                Apply exponential time-decay and delete unused memories whose effective score fell
                below the minimum threshold.
              </p>
              <button
                type="button"
                className="btn btn-outline"
                onClick={handlePrune}
                disabled={busyAction !== ""}
              >
                {busyAction === "prune" ? "Pruning..." : "Prune Stale Memories"}
              </button>
            </article>

            <article className="card action-card danger-card">
              <h2>Delete User Data</h2>
              <p className="subtitle">
                Permanently erase every long-term memory stored in ChromaDB for{" "}
                <strong>{activeUserId}</strong>.
              </p>
              <button
                type="button"
                className="btn btn-danger"
                onClick={openDeleteAllModal}
                disabled={busyAction !== "" || memoriesData.total === 0}
              >
                Delete All User Data
              </button>
            </article>
          </div>
        </section>

        {/* TAB 5: HUMAN REVIEW INTERFACE */}
        <section
          role="tabpanel"
          id="panel-review"
          aria-labelledby="tab-review"
          hidden={activeTab !== "review"}
        >
          <ReviewWorkspace
            activeUserId={activeUserId}
            queueItems={queueItems}
            onQueueRefresh={() => Promise.all([fetchQueue(activeUserId), fetchMemories(activeUserId, searchQuery, categoryFilter)])}
            onStatusChange={setStatusMessage}
            onErrorChange={setErrorMessage}
          />
        </section>
      </main>

      <dialog
        ref={deleteDialogRef}
        aria-labelledby="delete-dialog-title"
        onClose={handleDeleteDialogClose}
      >
        <h1 id="delete-dialog-title">Delete all memories for “{activeUserId}”?</h1>
        <p>
          This permanently removes all {memoriesData.total} stored memories in ChromaDB for this
          user. This action cannot be undone.
        </p>
        <form method="dialog" className="dialog-actions">
          <button value="cancel" className="btn btn-outline" autoFocus>
            Cancel
          </button>
          <button value="confirm" className="btn btn-danger">
            Delete All
          </button>
        </form>
      </dialog>
    </div>
  );
}
