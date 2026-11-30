const API_BASE = 'http://localhost:8000/api'

async function parseJson(response) {
  if (!response.ok) {
    const body = await response.text()
    throw new Error(body || `Request failed with status ${response.status}`)
  }
  return response.json()
}

export async function uploadImage(file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await fetch(`${API_BASE}/upload`, {
    method: 'POST',
    body: formData,
  })
  return parseJson(response)
}

export async function analyzeBackground(file) {
  const formData = new FormData()
  formData.append('file', file)
  const response = await fetch(`${API_BASE}/background/analyze`, {
    method: 'POST',
    body: formData,
  })
  return parseJson(response)
}

export async function selectForeground(payload) {
  const response = await fetch(`${API_BASE}/foreground/select`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return parseJson(response)
}

export async function composeScene(payload) {
  const response = await fetch(`${API_BASE}/compose`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return parseJson(response)
}

export function imageUrl(path) {
  if (!path) {
    return ''
  }
  if (path.startsWith('http')) {
    return path
  }
  return `http://localhost:8000${path}`
}
