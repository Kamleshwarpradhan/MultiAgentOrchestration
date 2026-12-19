import { useEffect, useRef, useState } from "react";
import {
  askClarifyingQuestion,
  getReviewItem,
  getTaskStatus,
  startDecideReview,
  startTask,
} from "../api/reviews";
import AgentChatWidget from "./AgentChatWidget.jsx";
import TaskGraphView from "./TaskGraphView.jsx";

const LEVEL_META = {
  notify: { label: "Notify", className: "level-notify" },
  approve_action: { label: "Approve Action", className: "level-action" },
  approve_plan: { label: "Approve Plan", className: "level-plan" },
  take_over: { label: "Take Over", className: "level-takeover" },
};

function formatTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString();
}

export default function ReviewWorkspace({
  activeUserId,
  queueItems,
  onQueueRefresh,
  onStatusChange,
  onErrorChange,
}) {
  const [taskInput, setTaskInput] = useState("");
  const [requireReview, setRequireReview] = useState(false);
  const [runningTask, setRunningTask] = useState(false);
  const [activeTask, setActiveTask] = useState(null);

  const [queueFilter, setQueueFilter] = useState("pending");
  const [selectedItem, setSelectedItem] = useState(null);

  const [asking, setAsking] = useState(false);
  const [decisionNote, setDecisionNote] = useState("");
  const [deciding, setDeciding] = useState(false);
  const pollTimerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, []);

  function startPollingTask(taskId, onComplete) {
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    pollTimerRef.current = setInterval(async () => {
      try {
        const res = await getTaskStatus(taskId);
        const task = res?.task;
        if (!task) return;
        setActiveTask(task);

        if (task.status !== "running") {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          await onQueueRefresh();
          await onComplete(task);
        }
      } catch (err) {
        clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
        setRunningTask(false);
        setDeciding(false);
        onErrorChange(err.message || "Lost connection while polling task status.");
      }
    }, 700);
  }

  const filteredQueue = queueItems.filter((item) => {
    if (!queueFilter) return true;
    return item.status === queueFilter;
  });

  const activeReview =
    selectedItem && queueItems.some((i) => i.review_id === selectedItem.review_id)
      ? queueItems.find((i) => i.review_id === selectedItem.review_id) || selectedItem
      : filteredQueue[0] || queueItems[0] || null;

  async function handleSelectReview(reviewId) {
    try {
      const fresh = await getReviewItem(reviewId);
      setSelectedItem(fresh);
      if (fresh.task_id) {
        const taskRes = await getTaskStatus(fresh.task_id).catch(() => null);
        if (taskRes?.task) {
          setActiveTask(taskRes.task);
        }
      }
    } catch (err) {
      onErrorChange(err.message || "Failed to load review details.");
    }
  }

  async function handleRunTask(e) {
    e.preventDefault();
    const prompt = taskInput.trim();
    if (!prompt) return;

    setRunningTask(true);
    onErrorChange("");
    onStatusChange("Starting task...");
    try {
      const started = await startTask({
        user_request: prompt,
        user_id: activeUserId,
        require_human_review: requireReview,
      });
      setActiveTask(started);
      setTaskInput("");

      startPollingTask(started.task_id, async (task) => {
        setRunningTask(false);
        if (task.status === "failed") {
          onErrorChange(task.error || "Task execution failed.");
          return;
        }
        if (task.status === "pending_review" && task.pending_review_id) {
          setQueueFilter("pending");
          const fresh = await getReviewItem(task.pending_review_id);
          setSelectedItem(fresh);
          onStatusChange(`Task ${task.task_id} paused at "${fresh.stage}" for human review.`);
        } else {
          onStatusChange(`Task ${task.task_id} completed.`);
        }
      });
    } catch (err) {
      setRunningTask(false);
      onErrorChange(err.message || "Failed to start task.");
    }
  }

  async function handleAskQuestion(reviewId, question) {
    setAsking(true);
    onErrorChange("");
    try {
      const updated = await askClarifyingQuestion(reviewId, question);
      setSelectedItem(updated);
      await onQueueRefresh();
    } catch (err) {
      onErrorChange(err.message || "Failed to ask clarifying question.");
    } finally {
      setAsking(false);
    }
  }

  async function handleDecision(action) {
    if (!activeReview) return;
    if (action === "take_over" && !decisionNote.trim()) {
      onErrorChange("Please enter your direct output in the note box before clicking Take Over.");
      return;
    }

    setDeciding(true);
    onErrorChange("");
    onStatusChange(`Applying "${action}"...`);
    try {
      const running = await startDecideReview(activeReview.review_id, {
        action,
        note: decisionNote.trim(),
      });
      setActiveTask(running);
      setDecisionNote("");

      startPollingTask(running.task_id, async (task) => {
        setDeciding(false);
        if (task.status === "failed") {
          onErrorChange(task.error || "Task failed after decision.");
          return;
        }
        if (task.status === "pending_review" && task.pending_review_id) {
          setQueueFilter("pending");
          const nextReview = await getReviewItem(task.pending_review_id);
          setSelectedItem(nextReview);
          onStatusChange(
            `Applied "${action}" — paused at next gate (${nextReview.stage}: ${LEVEL_META[nextReview.level]?.label || nextReview.level}).`,
          );
        } else {
          const updatedReview = await getReviewItem(activeReview.review_id).catch(() => null);
          if (updatedReview) setSelectedItem(updatedReview);
          onStatusChange(`Applied "${action}" — task ${task.task_id} finished.`);
        }
      });
    } catch (err) {
      setDeciding(false);
      onErrorChange(err.message || "Failed to submit decision.");
    }
  }

  const levelInfo = activeReview
    ? LEVEL_META[activeReview.level] || { label: activeReview.level, className: "level-action" }
    : null;

  return (
    <div className="review-workspace">
      {/* Compact Task Launcher Bar */}
      <article className="card task-runner-card">
        <form className="task-runner-form" onSubmit={handleRunTask}>
          <div className="field task-input-grow">
            <label htmlFor="task-prompt-input" className="visually-hidden">
              Task request
            </label>
            <input
              id="task-prompt-input"
              name="user_request"
              type="text"
              value={taskInput}
              onChange={(e) => setTaskInput(e.target.value)}
              placeholder="Enter a task (e.g. 'Query metrics table' or 'Delete stale rows from metrics')..."
              required
            />
          </div>

          <div className="checkbox-field">
            <input
              id="require-review-checkbox"
              name="require_human_review"
              type="checkbox"
              checked={requireReview}
              onChange={(e) => setRequireReview(e.target.checked)}
            />
            <label htmlFor="require-review-checkbox">Require plan review</label>
          </div>

          <button type="submit" className="btn btn-mint" disabled={runningTask}>
            {runningTask ? "Running..." : "Run Task"}
          </button>
        </form>
      </article>

      {/* Side-by-Side Workbench: Left = Planning/Queue/Decisions | Right = Visual Graph & Output */}
      <div className="workbench-grid">
        {/* LEFT COLUMN */}
        <section className="workbench-left" aria-label="Planning and Decision Controls">
          {/* Compact Queue Switcher */}
          <article className="card queue-strip-card">
            <div className="card-header">
              <h2>Review Queue</h2>
              <div className="pill-group" role="group" aria-label="Queue status filter">
                {[
                  { id: "pending", label: "Pending" },
                  { id: "notified", label: "Notify" },
                  { id: "resolved", label: "Resolved" },
                  { id: "", label: "All" },
                ].map((f) => (
                  <button
                    key={f.id || "all"}
                    type="button"
                    className={`pill pill-sm ${queueFilter === f.id ? "pill-active" : ""}`}
                    onClick={() => setQueueFilter(f.id)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            {filteredQueue.length === 0 ? (
              <p className="empty-inline">No {queueFilter || ""} review items.</p>
            ) : (
              <ul className="queue-list-compact">
                {filteredQueue.map((item) => {
                  const lvl = LEVEL_META[item.level] || { label: item.level, className: "level-action" };
                  const isActive = activeReview?.review_id === item.review_id;
                  return (
                    <li key={item.review_id}>
                      <button
                        type="button"
                        className={`queue-item-btn ${isActive ? "queue-item-active" : ""}`}
                        onClick={() => handleSelectReview(item.review_id)}
                      >
                        <div className="queue-item-top">
                          <span className={`level-badge ${lvl.className}`}>{lvl.label}</span>
                          <span className="muted">
                            {item.stage} · {formatTime(item.created_at)}
                          </span>
                        </div>
                        <div className="queue-item-title">{item.user_request}</div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </article>

          {/* Planning / Gate Details + Decision Controls */}
          {!activeReview ? (
            <div className="card empty-state">
              Run a task above or select an item from the queue to review its plan and approve.
            </div>
          ) : (
            <article className="card decision-panel-card">
              <div className="memory-card-top">
                <div className="badges">
                  <span className={`level-badge ${levelInfo.className}`}>{levelInfo.label}</span>
                  <span className="badge badge-task_outcome">Gate: {activeReview.stage}</span>
                  <span className="badge badge-sim">Task {activeReview.task_id}</span>
                </div>
                <span className="muted">{activeReview.status}</span>
              </div>

              <h2>{activeReview.user_request}</h2>

              <div className="proposed-box">
                <p className="proposed-label">Proposed Action &amp; Plan Reasoning</p>
                <p className="proposed-text">{activeReview.proposed_action}</p>
                {activeReview.agent_reasoning && (
                  <p className="muted">{activeReview.agent_reasoning}</p>
                )}
              </div>

              {activeReview.reasons?.length > 0 && (
                <div className="reasons-block">
                  <h3>Escalation Triggers</h3>
                  <ul>
                    {activeReview.reasons.map((r, idx) => (
                      <li key={idx}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}

              {activeReview.status === "pending" ? (
                <div className="decision-controls-section">
                  <div className="field">
                    <label htmlFor="decision-note-input">
                      Decision Note / Modification / Take-Over Output
                    </label>
                    <textarea
                      id="decision-note-input"
                      name="note"
                      rows={3}
                      value={decisionNote}
                      onChange={(e) => setDecisionNote(e.target.value)}
                      placeholder="Optional for Approve/Reject; instructions for Modify; final answer for Take Over..."
                    />
                  </div>

                  <div className="decision-btn-row">
                    <button
                      type="button"
                      className="btn btn-mint"
                      disabled={deciding}
                      onClick={() => handleDecision("approve")}
                    >
                      {deciding ? "Applying..." : "Approve"}
                    </button>
                    <button
                      type="button"
                      className="btn btn-indigo"
                      disabled={deciding}
                      onClick={() => handleDecision("modify")}
                    >
                      Modify
                    </button>
                    <button
                      type="button"
                      className="btn btn-outline"
                      disabled={deciding}
                      onClick={() => handleDecision("take_over")}
                    >
                      Take Over
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled={deciding}
                      onClick={() => handleDecision("reject")}
                    >
                      Reject
                    </button>
                  </div>
                </div>
              ) : (
                <div className="resolution-banner">
                  Resolved: <strong>{activeReview.human_action || activeReview.status}</strong>
                  {activeReview.human_note ? ` — "${activeReview.human_note}"` : ""}
                </div>
              )}

              {/* Attached Memories & Past Decisions */}
              {(activeReview.relevant_memories?.length > 0 ||
                activeReview.past_decisions?.length > 0) && (
                <div className="attached-context">
                  {activeReview.relevant_memories?.length > 0 && (
                    <div>
                      <h3>Relevant Memories</h3>
                      <ul className="mini-list">
                        {activeReview.relevant_memories.map((mem, idx) => (
                          <li key={mem.id || idx}>
                            <span className="badge badge-domain_fact">{mem.category}</span>{" "}
                            {mem.content}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {activeReview.past_decisions?.length > 0 && (
                    <div>
                      <h3>Past Similar Decisions</h3>
                      <ul className="mini-list">
                        {activeReview.past_decisions.map((dec, idx) => (
                          <li key={idx}>
                            <span className={`badge ${dec.worked ? "badge-worked" : "badge-failed"}`}>
                              sim {Number(dec.similarity || 0).toFixed(2)}
                            </span>{" "}
                            {dec.content}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </article>
          )}
        </section>

        {/* RIGHT COLUMN: Live Visual DAG Graph + Final Output */}
        <section className="workbench-right" aria-label="Execution Graph and Output">
          <TaskGraphView task={activeTask} activeReview={activeReview} />

          {activeTask?.status === "completed" && activeTask.final_output && (
            <article className="card final-output-card">
              <div className="card-header">
                <h2>Final Output · Task {activeTask.task_id}</h2>
                <span className="badge badge-worked">COMPLETED</span>
              </div>
              <p className="latest-task-output">{activeTask.final_output}</p>
            </article>
          )}
        </section>
      </div>

      {/* Floating bottom-right Ask Agent chatbot */}
      <AgentChatWidget
        activeReview={activeReview}
        onAskQuestion={handleAskQuestion}
        asking={asking}
      />
    </div>
  );
}
