const API_BASE = import.meta.env.VITE_API_URL || "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

export function runTask({ user_request, user_id, require_human_review = false }) {
  return request("/tasks/run", {
    method: "POST",
    body: JSON.stringify({ user_request, user_id, require_human_review }),
  });
}

export function startTask({ user_request, user_id, require_human_review = false }) {
  return request("/tasks/start", {
    method: "POST",
    body: JSON.stringify({ user_request, user_id, require_human_review }),
  });
}

export function getTaskStatus(taskId) {
  return request(`/tasks/${encodeURIComponent(taskId)}`);
}

export function listReviewQueue({ status = "", user_id = "" } = {}) {
  const params = new URLSearchParams();
  if (status) params.set("status", status);
  if (user_id) params.set("user_id", user_id);
  const qs = params.toString();
  return request(`/reviews/queue${qs ? `?${qs}` : ""}`);
}

export function getReviewItem(reviewId) {
  return request(`/reviews/${encodeURIComponent(reviewId)}`);
}

export function askClarifyingQuestion(reviewId, question) {
  return request(`/reviews/${encodeURIComponent(reviewId)}/ask`, {
    method: "POST",
    body: JSON.stringify({ question }),
  });
}

export function decideReview(reviewId, { action, note = "" }) {
  return request(`/reviews/${encodeURIComponent(reviewId)}/decide`, {
    method: "POST",
    body: JSON.stringify({ action, note }),
  });
}

export function startDecideReview(reviewId, { action, note = "" }) {
  return request(`/reviews/${encodeURIComponent(reviewId)}/decide_start`, {
    method: "POST",
    body: JSON.stringify({ action, note }),
  });
}
