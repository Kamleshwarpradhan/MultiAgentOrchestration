import { useState } from "react";
import {
  askClarifyingQuestion,
  decideReview,
  getReviewItem,
  runTask,
} from "../api/reviews";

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
  const [latestTask, setLatestTask] = useState(null);

  const [queueFilter, setQueueFilter] = useState("pending");
  const [selectedId, setSelectedId] = useState(null);
  const [selectedItem, setSelectedItem] = useState(null);

  const [questionText, setQuestionText] = useState("");
  const [asking, setAsking] = useState(false);

  const [decisionNote, setDecisionNote] = useState("");
  const [deciding, setDeciding] = useState(false);

  const filteredQueue = queueItems.filter((item) => {
    if (!queueFilter) return true;
    return item.status === queueFilter;
  });

  const activeReview =
    selectedItem && queueItems.some((i) => i.review_id === selectedItem.review_id)
      ? queueItems.find((i) => i.review_id === selectedItem.review_id) || selectedItem
      : filteredQueue[0] || queueItems[0] || null;

  async function handleSelectReview(reviewId) {
    setSelectedId(reviewId);
    try {
      const fresh = await getReviewItem(reviewId);
      setSelectedItem(fresh);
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
    onStatusChange("");
    try {
      const res = await runTask({
        user_request: prompt,
        user_id: activeUserId,
        require_human_review: requireReview,
      });
      setLatestTask(res);
      setTaskInput("");
      await onQueueRefresh();

      if (res.status === "pending_review" && res.pending_review_id) {
        setQueueFilter("pending");
        await handleSelectReview(res.pending_review_id);
        onStatusChange(`Task ${res.task_id} paused for human review.`);
      } else {
        onStatusChange(`Task ${res.task_id} completed automatically.`);
      }
    } catch (err) {
      onErrorChange(err.message || "Failed to execute task.");
    } finally {
      setRunningTask(false);
    }
  }

  async function handleAskQuestion(e) {
    e.preventDefault();
    if (!activeReview) return;
    const q = questionText.trim();
    if (!q) return;

    setAsking(true);
    onErrorChange("");
    try {
      const updated = await askClarifyingQuestion(activeReview.review_id, q);
      setSelectedItem(updated);
      setQuestionText("");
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
      onErrorChange("Please enter your direct output or instructions in the note box for Take Over.");
      return;
    }

    setDeciding(true);
    onErrorChange("");
    onStatusChange("");
    try {
      const res = await decideReview(activeReview.review_id, {
        action,
        note: decisionNote.trim(),
      });
      setSelectedItem(res.review);
      setLatestTask(res.task);
      setDecisionNote("");
      await onQueueRefresh();

      if (res.task.status === "pending_review" && res.task.pending_review_id) {
        await handleSelectReview(res.task.pending_review_id);
        onStatusChange(`Decision "${action}" applied — task paused at next review gate.`);
      } else {
        onStatusChange(`Decision "${action}" applied — task ${res.task.task_id} completed.`);
      }
    } catch (err) {
      onErrorChange(err.message || "Failed to submit decision.");
    } finally {
      setDeciding(false);
    }
  }

  const levelInfo = activeReview
    ? LEVEL_META[activeReview.level] || { label: activeReview.level, className: "level-action" }
    : null;

  const planSubtasks = activeReview?.plan?.subtasks || [];
  const completedMap = activeReview?.completed_subtasks || {};

  return (
    <div className="review-workspace">
      {/* Task Runner */}
      <article className="card task-runner-card">
        <div className="card-header">
          <h2>Run Task with Human-in-the-Loop Policy</h2>
          <span className="muted">Triggers pre-plan or post-review approvals automatically</span>
        </div>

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
              placeholder="e.g. Query metrics table, or 'Delete stale rows from metrics' to trigger approval..."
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

        {latestTask && (
          <div className="latest-task-box">
            <div className="latest-task-meta">
              <span>
                Task <strong>{latestTask.task_id}</strong>
              </span>
              <span className={`badge ${latestTask.status === "completed" ? "badge-worked" : "badge-sim"}`}>
                {latestTask.status === "completed" ? "COMPLETED" : "PENDING REVIEW"}
              </span>
            </div>
            {latestTask.final_output && (
              <p className="latest-task-output">{latestTask.final_output}</p>
            )}
          </div>
        )}
      </article>

      {/* Split Queue + Inspector */}
      <div className="review-split-grid">
        <aside className="card queue-column" aria-label="Approval Queue">
          <div className="card-header">
            <h2>Approval Queue</h2>
            <span className="muted">{filteredQueue.length} item(s)</span>
          </div>

          <div className="pill-group queue-pills" role="group" aria-label="Queue status filter">
            {[
              { id: "pending", label: "Pending" },
              { id: "notified", label: "Notifications" },
              { id: "resolved", label: "Resolved" },
              { id: "", label: "All" },
            ].map((f) => (
              <button
                key={f.id || "all"}
                type="button"
                className={`pill ${queueFilter === f.id ? "pill-active" : ""}`}
                onClick={() => setQueueFilter(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>

          {filteredQueue.length === 0 ? (
            <p className="empty-inline">No items in this queue view.</p>
          ) : (
            <ul className="queue-list">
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
                        <span className="muted">{formatTime(item.created_at)}</span>
                      </div>
                      <div className="queue-item-title">{item.user_request}</div>
                      <div className="queue-item-sub">
                        Stage: {item.stage} · Status: {item.status}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        <section className="review-detail-col" aria-label="Review Decision Details">
          {!activeReview ? (
            <div className="card empty-state">
              Select a review item from the queue (or run a task above) to inspect agent context,
              ask clarifying questions, and approve or override decisions.
            </div>
          ) : (
            <>
              <article className="card">
                <div className="memory-card-top">
                  <div className="badges">
                    <span className={`level-badge ${levelInfo.className}`}>{levelInfo.label}</span>
                    <span className="badge badge-task_outcome">Stage: {activeReview.stage}</span>
                    <span className="badge badge-sim">Task {activeReview.task_id}</span>
                  </div>
                  <span className="muted">Status: {activeReview.status}</span>
                </div>

                <h2>{activeReview.user_request}</h2>

                <div className="proposed-box">
                  <p className="proposed-label">Agent Proposed Action</p>
                  <p className="proposed-text">{activeReview.proposed_action}</p>
                  {activeReview.agent_reasoning && (
                    <p className="muted">Reasoning: {activeReview.agent_reasoning}</p>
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

                {planSubtasks.length > 0 && (
                  <div className="progress-block">
                    <h3>Execution Progress</h3>
                    <ul className="progress-list">
                      {planSubtasks.map((sub) => {
                        const done = completedMap[sub.id];
                        return (
                          <li key={sub.id} className="progress-item">
                            <span className="progress-id">{sub.id}</span>
                            <span className="progress-desc">
                              <strong>[{sub.assigned_specialist}]</strong> {sub.description}
                              {done?.output?.summary ? ` — ${done.output.summary}` : ""}
                            </span>
                            <span className={`badge ${done ? (done.status === "Success" ? "badge-worked" : "badge-failed") : "badge-user_preference"}`}>
                              {done ? `${done.status} (${Number(done.confidence).toFixed(2)})` : "Pending"}
                            </span>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                )}
              </article>

              {/* Relevant Memories + Past Similar Decisions */}
              <div className="context-pair-grid">
                <article className="card">
                  <h3>Relevant Memories</h3>
                  {activeReview.relevant_memories?.length ? (
                    <ul className="mini-list">
                      {activeReview.relevant_memories.map((mem, idx) => (
                        <li key={mem.id || idx}>
                          <span className="badge badge-domain_fact">{mem.category}</span>{" "}
                          {mem.content}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="empty-inline">No long-term memories attached to this task.</p>
                  )}
                </article>

                <article className="card">
                  <h3>Past Similar Decisions</h3>
                  {activeReview.past_decisions?.length ? (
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
                  ) : (
                    <p className="empty-inline">No prior human decisions found for similar tasks.</p>
                  )}
                </article>
              </div>

              {/* Clarifying Chat Panel */}
              <article className="card">
                <h3>Ask the Agent Before Deciding</h3>
                <div className="chat-thread">
                  {activeReview.chat_history?.length ? (
                    activeReview.chat_history.map((msg, idx) => (
                      <div
                        key={idx}
                        className={`chat-bubble ${msg.role === "human" ? "chat-human" : "chat-agent"}`}
                      >
                        <span className="chat-role">{msg.role === "human" ? "You" : "Agent"}</span>
                        <p>{msg.message}</p>
                      </div>
                    ))
                  ) : (
                    <p className="empty-inline">
                      Ask a clarifying question (e.g., “Why was confidence low?” or “Which rows are affected?”).
                    </p>
                  )}
                </div>

                <form className="chat-form" onSubmit={handleAskQuestion}>
                  <label htmlFor="clarify-question-input" className="visually-hidden">
                    Clarifying question
                  </label>
                  <input
                    id="clarify-question-input"
                    name="question"
                    type="text"
                    value={questionText}
                    onChange={(e) => setQuestionText(e.target.value)}
                    placeholder="Ask the agent a clarifying question..."
                    disabled={asking}
                  />
                  <button type="submit" className="btn btn-soft" disabled={asking}>
                    {asking ? "Asking..." : "Ask"}
                  </button>
                </form>
              </article>

              {/* Action Controls */}
              {activeReview.status === "pending" ? (
                <article className="card">
                  <h3>Your Decision</h3>
                  <div className="field">
                    <label htmlFor="decision-note-input">
                      Feedback / Modification Instructions / Take-Over Output
                    </label>
                    <textarea
                      id="decision-note-input"
                      name="note"
                      rows={3}
                      value={decisionNote}
                      onChange={(e) => setDecisionNote(e.target.value)}
                      placeholder="Optional for Approve/Reject; recommended for Modify; required for Take Over..."
                    />
                  </div>

                  <div className="decision-btn-row">
                    <button
                      type="button"
                      className="btn btn-mint"
                      disabled={deciding}
                      onClick={() => handleDecision("approve")}
                    >
                      Approve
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
                </article>
              ) : (
                <article className="card">
                  <h3>Resolution</h3>
                  <p className="empty-inline">
                    Status: <strong>{activeReview.status}</strong>
                    {activeReview.human_action ? ` · Action: ${activeReview.human_action}` : ""}
                    {activeReview.human_note ? ` · Note: "${activeReview.human_note}"` : ""}
                  </p>
                </article>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
