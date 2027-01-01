import { sha256 as jsSha256 } from 'js-sha256';

export const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

async function request(path, options = {}) {
  const res = await fetch(API_BASE + path, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (payload?.detail) detail = payload.detail;
    } catch {
      // ignore JSON parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function sha256(data) {
  if (!globalThis.crypto?.subtle) return jsSha256(data);
  const buf = typeof data === 'string' ? new TextEncoder().encode(data) : data;
  const b = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('');
}

export function mediaUrl(path) {
  if (!path) return null;
  if (path.startsWith('http://') || path.startsWith('https://') || path.startsWith('blob:')) return path;
  return API_BASE + (path.startsWith('/') ? path : '/' + path);
}

export const api = {
  getHealth: () => request('/health'),
  getModelsStatus: () => request('/models/status'),
  unloadModels: () => request('/models/unload', { method: 'POST' }),
  getModelEvaluation: () => request('/models/evaluation'),
  getDatasetsStatus: () => request('/datasets/status'),
  validateDatasets: () => request('/datasets/validate'),
  rebuildKnowledgeBase: () => request('/knowledge-base/rebuild', { method: 'POST' }),
  getRagStatus: () => request('/rag/status'),
  queryRag: (query, top_k = 5) =>
    request('/rag/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k }),
    }),
  rebuildSourceIndex: () => request('/source-index/rebuild', { method: 'POST' }),
  listInvestigations: () => request('/investigations'),
  getInvestigation: (id) => request(`/investigations/${encodeURIComponent(id)}`),
  getAgents: (id) => request(`/investigations/${encodeURIComponent(id)}/agents`),
  getFinding: (id, agent) => request(`/investigations/${encodeURIComponent(id)}/agents/${encodeURIComponent(agent)}`),
  getReport: (id) => request(`/investigations/${encodeURIComponent(id)}/report`),
  getReportPdfUrl: (id) => `${API_BASE}/investigations/${encodeURIComponent(id)}/report/pdf`,
  createInvestigation({ file, claim, offline, asDocument }) {
    const f = new FormData();
    if (file) f.append('file', file);
    f.append('claim', claim || '');
    if (offline?.length) f.append('offline_agents', JSON.stringify(offline));
    if (asDocument) f.append('as_document', 'true');
    return request('/investigations', { method: 'POST', body: f });
  },
  submitReview: (id, body) =>
    request(`/investigations/${encodeURIComponent(id)}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
