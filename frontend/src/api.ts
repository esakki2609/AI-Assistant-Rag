import type { DocumentInfo, HistoryMessage, StreamEvent } from './types'

const API = '/api' // proxied to FastAPI (vite.config.ts in dev, nginx in Docker)
const SERVER_REPLY_TIMEOUT_MS = 15_000

async function errorMessage(response: Response): Promise<string> {
  // FastAPI errors look like {"detail": "..."} or {"detail": [{msg: ...}]} for 422.
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join(', ')
  } catch {
    /* not JSON */
  }
  return `Request failed (${response.status})`
}

export async function fetchDocuments(): Promise<DocumentInfo[]> {
  const response = await fetch(`${API}/documents`)
  if (!response.ok) throw new Error(await errorMessage(response))
  return response.json()
}

/**
 * POST /chat/stream and call onEvent for every Server-Sent Event.
 * EventSource only supports GET, so we read the response body stream ourselves.
 * SSE format: blocks separated by a blank line, each with a "data: {json}" line.
 */
export async function streamChat(
  request: { question: string; sources?: string[]; history: HistoryMessage[] },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  // The server replies (headers) right away, even if the AI answer itself is slow.
  // No reply within 15s means the backend is down: fail fast instead of waiting forever.
  const noReply = new AbortController()
  const timer = setTimeout(() => noReply.abort(), SERVER_REPLY_TIMEOUT_MS)
  let response: Response
  try {
    response = await fetch(`${API}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
      signal: signal ? AbortSignal.any([signal, noReply.signal]) : noReply.signal,
    })
  } catch (error) {
    if (noReply.signal.aborted) throw new Error('The server is not responding. Is the backend running?')
    throw error
  } finally {
    clearTimeout(timer)
  }
  // 400/422 (guardrails, validation) happen BEFORE streaming starts.
  if (!response.ok || !response.body) throw new Error(await errorMessage(response))

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    // A network chunk can end in the middle of an event: keep the incomplete tail.
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() ?? ''
    for (const block of blocks) {
      const dataLine = block.split('\n').find((line) => line.startsWith('data: '))
      if (dataLine) onEvent(JSON.parse(dataLine.slice('data: '.length)))
    }
  }
}
