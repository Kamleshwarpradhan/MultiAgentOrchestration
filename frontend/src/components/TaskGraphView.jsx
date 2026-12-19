import { useLayoutEffect, useMemo, useRef, useState } from "react";

function computeWaves(subtasks) {
  if (!subtasks || subtasks.length === 0) return [];
  const depthMap = {};
  const byId = Object.fromEntries(subtasks.map((s) => [s.id, s]));

  function getDepth(id, seen = new Set()) {
    if (depthMap[id] !== undefined) return depthMap[id];
    if (seen.has(id)) return 0;
    const sub = byId[id];
    if (!sub || !sub.dependencies || sub.dependencies.length === 0) {
      depthMap[id] = 0;
      return 0;
    }
    const nextSeen = new Set(seen);
    nextSeen.add(id);
    const d = 1 + Math.max(...sub.dependencies.map((dep) => getDepth(dep, nextSeen)));
    depthMap[id] = d;
    return d;
  }

  for (const s of subtasks) getDepth(s.id);
  const maxDepth = Math.max(0, ...Object.values(depthMap));
  const waves = Array.from({ length: maxDepth + 1 }, () => []);
  for (const s of subtasks) {
    waves[depthMap[s.id]].push(s);
  }
  return waves;
}

function getNodeStatus(subtaskId, completedMap, reviewMap, activeReview) {
  const res = completedMap?.[subtaskId];
  const rev = reviewMap?.[subtaskId];

  if (!res) {
    return { key: "pending", label: "Pending" };
  }
  if (res.status === "Failed") {
    return { key: "failed", label: `Failed (${res.attempts || 1}x)` };
  }
  if (rev && rev.approved === false) {
    return { key: "rejected", label: "Needs Revision" };
  }
  if (activeReview?.status === "pending" && activeReview?.current_step?.flagged_subtasks?.includes(subtaskId)) {
    return { key: "escalated", label: `Escalated (${Number(res.confidence).toFixed(2)})` };
  }
  return { key: "success", label: `Done (${Number(res.confidence).toFixed(2)})` };
}

function getPipelineStage(task, activeReview) {
  if (!task) return "intake";
  if (task.status === "completed") return "delivery";
  if (activeReview?.stage === "planning") return "planning";
  if (activeReview?.stage === "review") return "review";
  if (Object.keys(task.completed_subtasks || {}).length > 0) return "subtasks";
  return "planning";
}

const EMPTY_ARRAY = [];
const EMPTY_OBJECT = {};

export default function TaskGraphView({ task, activeReview }) {
  const plan = task?.plan || activeReview?.plan || null;
  const subtasks = plan?.subtasks || EMPTY_ARRAY;
  const completedMap = useMemo(() => {
    if (task?.completed_subtasks && Object.keys(task.completed_subtasks).length > 0) {
      return task.completed_subtasks;
    }
    return activeReview?.completed_subtasks || EMPTY_OBJECT;
  }, [task?.completed_subtasks, activeReview?.completed_subtasks]);
  const reviewMap = task?.review_results || EMPTY_OBJECT;

  const waves = useMemo(() => computeWaves(subtasks), [subtasks]);
  const containerRef = useRef(null);
  const nodeRefs = useRef({});
  const [edges, setEdges] = useState([]);
  const [hoveredId, setHoveredId] = useState(null);

  const planRevisions = useMemo(() => {
    const trace = task?.execution_trace || [];
    return trace.filter((t) => t.node === "planning").length;
  }, [task?.execution_trace]);

  const currentStage = getPipelineStage(task, activeReview);

  useLayoutEffect(() => {
    function measureEdges() {
      const container = containerRef.current;
      if (!container) return;
      const cRect = container.getBoundingClientRect();
      const nextEdges = [];

      for (const sub of subtasks) {
        const targetEl = nodeRefs.current[sub.id];
        if (!targetEl) continue;
        const tRect = targetEl.getBoundingClientRect();
        const x2 = tRect.left - cRect.left;
        const y2 = tRect.top - cRect.top + tRect.height / 2;

        for (const depId of sub.dependencies || []) {
          const sourceEl = nodeRefs.current[depId];
          if (!sourceEl) continue;
          const sRect = sourceEl.getBoundingClientRect();
          const x1 = sRect.right - cRect.left;
          const y1 = sRect.top - cRect.top + sRect.height / 2;
          const dx = Math.max(24, (x2 - x1) * 0.5);
          nextEdges.push({
            id: `${depId}->${sub.id}`,
            d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
            status: getNodeStatus(depId, completedMap, reviewMap, activeReview).key,
          });
        }
      }
      setEdges((prev) => {
        if (
          prev.length === nextEdges.length &&
          prev.every(
            (e, idx) =>
              e.id === nextEdges[idx].id &&
              e.d === nextEdges[idx].d &&
              e.status === nextEdges[idx].status,
          )
        ) {
          return prev;
        }
        return nextEdges;
      });
    }

    measureEdges();
    const ro = new ResizeObserver(measureEdges);
    if (containerRef.current) ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, [subtasks, completedMap, reviewMap, activeReview]);

  const stages = [
    { id: "intake", label: "1. Intake" },
    { id: "planning", label: "2. Planning" },
    { id: "subtasks", label: "3. Specialists" },
    { id: "review", label: "4. Review" },
    { id: "delivery", label: "5. Delivery" },
  ];
  const stageIdx = stages.findIndex((s) => s.id === currentStage);

  return (
    <article className="card graph-card">
      <div className="card-header">
        <div>
          <h2>Workflow &amp; Subtask Execution Graph</h2>
          <p className="subtitle">
            {plan ? plan.goal_summary : "Run a task to visualize the execution plan and subtask status"}
            {planRevisions > 1 ? ` · Revised ${planRevisions}x` : ""}
          </p>
        </div>
        {plan && (
          <span className="badge badge-task_outcome">
            Plan conf {Number(plan.plan_confidence ?? 1).toFixed(2)}
          </span>
        )}
      </div>

      {/* 5-step Stage Stepper */}
      <ol className="stage-stepper" aria-label="Task lifecycle stage">
        {stages.map((st, idx) => {
          const stateClass =
            idx < stageIdx
              ? "stage-done"
              : idx === stageIdx
                ? task?.status === "pending_review"
                  ? "stage-paused"
                  : "stage-active"
                : "stage-upcoming";
          return (
            <li key={st.id} className={`stage-pill ${stateClass}`}>
              {st.label}
            </li>
          );
        })}
      </ol>

      {/* Dependency Wave DAG */}
      {waves.length === 0 ? (
        <div className="empty-inline">No subtask graph generated yet.</div>
      ) : (
        <div className="dag-canvas" ref={containerRef}>
          <svg className="dag-svg" aria-hidden="true">
            <defs>
              <marker
                id="dag-arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8" />
              </marker>
            </defs>
            {edges.map((edge) => (
              <path
                key={edge.id}
                d={edge.d}
                fill="none"
                stroke={edge.status === "failed" ? "#ef4444" : edge.status === "success" ? "#00c292" : "#cbd5e1"}
                strokeWidth="2.2"
                markerEnd="url(#dag-arrow)"
              />
            ))}
          </svg>

          <div className="dag-waves">
            {waves.map((waveSubtasks, wIdx) => (
              <div key={wIdx} className="dag-wave-col">
                <span className="dag-wave-label">Wave {wIdx + 1}</span>
                <div className="dag-wave-nodes">
                  {waveSubtasks.map((sub) => {
                    const status = getNodeStatus(sub.id, completedMap, reviewMap, activeReview);
                    const res = completedMap?.[sub.id];
                    const rev = reviewMap?.[sub.id];
                    const isHovered = hoveredId === sub.id;

                    return (
                      <div
                        key={sub.id}
                        className="dag-node-wrap"
                        onMouseEnter={() => setHoveredId(sub.id)}
                        onMouseLeave={() => setHoveredId((prev) => (prev === sub.id ? null : prev))}
                      >
                        <button
                          type="button"
                          ref={(el) => {
                            nodeRefs.current[sub.id] = el;
                          }}
                          className={`dag-node dag-node-${status.key}`}
                          aria-describedby={`tooltip-${sub.id}`}
                          onFocus={() => setHoveredId(sub.id)}
                          onBlur={() => setHoveredId((prev) => (prev === sub.id ? null : prev))}
                        >
                          <div className="dag-node-top">
                            <span className="dag-node-id">{sub.id}</span>
                            <span className={`dag-status-tag tag-${status.key}`}>
                              {status.label}
                            </span>
                          </div>
                          <div className="dag-node-spec">{sub.assigned_specialist}</div>
                          <div className="dag-node-desc">{sub.description}</div>
                        </button>

                        {isHovered && (
                          <div
                            id={`tooltip-${sub.id}`}
                            role="tooltip"
                            className="dag-tooltip"
                          >
                            <div className="dag-tooltip-head">
                              <strong>
                                {sub.id} ({sub.assigned_specialist})
                              </strong>
                              <span>{status.label}</span>
                            </div>
                            <p className="dag-tooltip-desc">{sub.description}</p>
                            {res?.error && (
                              <p className="dag-tooltip-error">
                                <strong>Failure reason:</strong> {res.error}
                              </p>
                            )}
                            {rev?.feedback && (
                              <p className="dag-tooltip-meta">
                                <strong>Reviewer:</strong> {rev.feedback}
                              </p>
                            )}
                            {res?.output?.summary && (
                              <p className="dag-tooltip-meta">
                                <strong>Output:</strong> {res.output.summary}
                              </p>
                            )}
                            {res?.tool_calls?.length > 0 && (
                              <p className="dag-tooltip-meta">
                                <strong>Tools:</strong>{" "}
                                {res.tool_calls.map((t) => t.tool).join(", ")}
                              </p>
                            )}
                            {!res && (
                              <p className="dag-tooltip-meta">
                                Waiting to execute
                                {sub.dependencies?.length
                                  ? ` (needs: ${sub.dependencies.join(", ")})`
                                  : "."}
                              </p>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </article>
  );
}
