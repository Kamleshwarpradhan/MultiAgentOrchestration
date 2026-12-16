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

export function listMemories(userId, { query = "", category = "" } = {}) {
  const params = new URLSearchParams();
  if (query.trim()) params.set("q", query.trim());
  if (category) params.set("category", category);
  const qs = params.toString();
  return request(`/memories/${encodeURIComponent(userId)}${qs ? `?${qs}` : ""}`);
}

export function createMemory(userId, payload) {
  return request(`/memories/${encodeURIComponent(userId)}`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function consolidateMemories(userId) {
  return request(`/memories/${encodeURIComponent(userId)}/consolidate`, {
    method: "POST",
  });
}

export function pruneMemories(userId) {
  return request(`/memories/${encodeURIComponent(userId)}/prune`, {
    method: "POST",
  });
}

export function deleteSingleMemory(userId, memoryId) {
  return request(
    `/memories/${encodeURIComponent(userId)}/${encodeURIComponent(memoryId)}`,
    { method: "DELETE" },
  );
}

export function deleteAllUserMemories(userId) {
  return request(`/memories/${encodeURIComponent(userId)}`, {
    method: "DELETE",
  });
}
