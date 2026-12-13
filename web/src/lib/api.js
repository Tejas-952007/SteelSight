export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8001').replace(/\/$/, '')

export const DEFECT_LABELS = {
  crazing: 'Crazing',
  inclusion: 'Inclusion',
  patches: 'Patches',
  pitted_surface: 'Pitted Surface',
  'rolled-in_scale': 'Rolled-in Scale',
  scratches: 'Scratches',
}

export function displayClass(name) {
  return DEFECT_LABELS[name] || name
}

export async function fetchHealth() {
  const res = await fetch(`${API_URL}/health`)
  if (!res.ok) throw new Error('API unreachable')
  return res.json()
}

export async function fetchSamples() {
  const res = await fetch(`${API_URL}/samples`)
  if (!res.ok) return []
  return res.json()
}

export async function predictSingle(file, shift = 'A', includeHeatmap = true) {
  const form = new FormData()
  form.append('file', file)
  form.append('shift', shift)
  form.append('include_heatmap', String(includeHeatmap))
  const res = await fetch(`${API_URL}/predict`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function predictBatch(files, shift = 'A') {
  const form = new FormData()
  for (const file of files) form.append('files', file)
  form.append('shift', shift)
  form.append('include_heatmap', 'false')
  const res = await fetch(`${API_URL}/predict/batch`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function fetchStats() {
  const res = await fetch(`${API_URL}/stats`)
  if (!res.ok) throw new Error('Failed to load stats')
  return res.json()
}

export async function fetchHistory({ limit = 200, shift = '', status = '' } = {}) {
  const params = new URLSearchParams({ limit: String(limit) })
  if (shift) params.set('shift', shift)
  if (status) params.set('status', status)
  const res = await fetch(`${API_URL}/history?${params.toString()}`)
  if (!res.ok) throw new Error('Failed to load history')
  return res.json()
}

export async function submitReview(inspectionId, payload) {
  const res = await fetch(`${API_URL}/inspections/${inspectionId}/review`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function fetchBenchmarks() {
  const res = await fetch(`${API_URL}/benchmarks`)
  if (!res.ok) return {}
  return res.json()
}
