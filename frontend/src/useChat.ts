import { useCallback, useEffect, useReducer, useRef } from 'react'
import { streamChat } from './api'
import type { ChatMessage, Citation, HistoryMessage } from './types'

// Memory: the last 3 exchanges (question + answer) = 6 messages, matching the backend limit.
const MAX_HISTORY_MESSAGES = 6
const STORAGE_KEY = 'etech-chat'

type Action =
  | { type: 'ask'; userId: string; assistantId: string; question: string; sources: string[] }
  | { type: 'token'; id: string; text: string }
  | { type: 'done'; id: string; citations: Citation[]; found: boolean; grounded: boolean }
  | { type: 'error'; id: string; message: string }
  | { type: 'clear' }

// The reducer: (current messages, action) => new messages. Every change to the
// conversation goes through here, so state updates are predictable and easy to test.
function reducer(messages: ChatMessage[], action: Action): ChatMessage[] {
  const update = (id: string, change: (m: ChatMessage) => ChatMessage) =>
    messages.map((m) => (m.id === id ? change(m) : m))

  switch (action.type) {
    case 'ask':
      return [
        ...messages,
        { id: action.userId, role: 'user', content: action.question, citations: [], status: 'done' },
        {
          id: action.assistantId,
          role: 'assistant',
          content: '',
          citations: [],
          status: 'streaming',
          searchedSources: action.sources,
        },
      ]
    case 'token':
      return update(action.id, (m) => ({ ...m, content: m.content + action.text }))
    case 'done':
      return update(action.id, (m) => ({
        ...m,
        status: 'done',
        citations: action.citations,
        found: action.found,
        grounded: action.grounded,
      }))
    case 'error':
      return update(action.id, (m) => ({ ...m, status: 'error', content: action.message }))
    case 'clear':
      return []
  }
}

function loadSaved(): ChatMessage[] {
  try {
    const saved: ChatMessage[] = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]')
    // An answer that was still streaming when the page closed can't continue.
    return saved.map((m): ChatMessage =>
      m.status === 'streaming'
        ? { ...m, status: 'error', content: 'This answer was interrupted (page reloaded).' }
        : m,
    )
  } catch {
    return []
  }
}

/** Last 3 complete question+answer pairs, in the shape the backend expects.
 *  A question whose answer failed or was stopped is skipped: it has no answer to pair with. */
export function buildHistory(messages: ChatMessage[]): HistoryMessage[] {
  const pairs: HistoryMessage[] = []
  messages.forEach((m, i) => {
    const answer = messages[i + 1]
    if (m.role === 'user' && answer?.role === 'assistant' && answer.status === 'done') {
      pairs.push({ role: 'user', content: m.content }, { role: 'assistant', content: answer.content })
    }
  })
  return pairs.slice(-MAX_HISTORY_MESSAGES)
}

export function useChat() {
  const [messages, dispatch] = useReducer(reducer, [], loadSaved)
  const abortRef = useRef<AbortController | null>(null)
  const isBusy = messages.some((m) => m.status === 'streaming')

  // Save to localStorage so a page refresh doesn't lose the conversation.
  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(messages))
  }, [messages])

  const send = useCallback(
    async (question: string, sources: string[]) => {
      const history = buildHistory(messages) // taken BEFORE adding the new question
      const assistantId = crypto.randomUUID()
      dispatch({ type: 'ask', userId: crypto.randomUUID(), assistantId, question, sources })

      abortRef.current = new AbortController()
      let finished = false
      try {
        await streamChat(
          { question, sources: sources.length ? sources : undefined, history },
          (event) => {
            if (event.type === 'token') dispatch({ type: 'token', id: assistantId, text: event.text })
            if (event.type === 'done')
              dispatch({
                type: 'done',
                id: assistantId,
                citations: event.citations,
                found: event.found,
                grounded: event.grounded,
              })
            if (event.type === 'error') dispatch({ type: 'error', id: assistantId, message: event.message })
            if (event.type !== 'token') finished = true
          },
          abortRef.current.signal,
        )
        // The connection closed without a final event (e.g. server restarted).
        if (!finished) dispatch({ type: 'error', id: assistantId, message: 'The answer was interrupted. Please try again.' })
      } catch (error) {
        const message =
          error instanceof DOMException && error.name === 'AbortError'
            ? 'Stopped.'
            : error instanceof Error
              ? error.message
              : 'Something went wrong.'
        dispatch({ type: 'error', id: assistantId, message })
      }
    },
    [messages],
  )

  const stop = useCallback(() => abortRef.current?.abort(), [])
  const clear = useCallback(() => dispatch({ type: 'clear' }), [])

  return { messages, isBusy, send, stop, clear }
}
