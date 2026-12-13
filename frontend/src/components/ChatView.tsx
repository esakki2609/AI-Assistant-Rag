import { useEffect, useRef, useState, type FormEvent } from 'react'
import type { ChatMessage, Citation } from '../types'
import { MessageBubble } from './MessageBubble'

const SUGGESTIONS = [
  'How many casual leaves do I get per year?',
  'I want 7 days of earned leave. When do I apply and who approves it?',
  'My hotel in Mumbai costs INR 7,000 a night. Is that allowed?',
  'What happens on my first day?',
]
const MAX_QUESTION_LENGTH = 1000 // same limit as the backend

interface Props {
  messages: ChatMessage[]
  isBusy: boolean
  onSend: (question: string) => void
  onStop: () => void
  onClear: () => void
  onOpenCitation: (citation: Citation) => void
  titleOf: (source: string) => string
  onSearchAll: () => void
}

/** Shown while waiting for the first word: free-tier answers can take 30s+.
 *  It restarts at 0 each time it mounts, so no reset logic is needed. */
function WaitingIndicator() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])
  return (
    <p className="text-xs text-slate-500">
      Searching the policies and writing an answer… {seconds}s
      {seconds > 15 && ' (the free AI tier can be slow)'}
    </p>
  )
}

export function ChatView({
  messages,
  isBusy,
  onSend,
  onStop,
  onClear,
  onOpenCitation,
  titleOf,
  onSearchAll,
}: Props) {
  const [input, setInput] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)
  const waitingForFirstWord = messages.at(-1)?.status === 'streaming' && !messages.at(-1)?.content

  // Braces matter: an effect may only return a cleanup function. Without them, this
  // would return scrollIntoView's result (a Promise in newer browsers) and crash React.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const submit = (event?: FormEvent) => {
    event?.preventDefault()
    const question = input.trim()
    if (!question || isBusy) return
    onSend(question)
    setInput('')
  }

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-slate-50">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-6 py-3">
        <p className="text-sm text-slate-600">Ask about leave, travel, approvals or reviews.</p>
        {messages.length > 0 && (
          <button
            onClick={onClear}
            disabled={isBusy}
            className="text-xs text-slate-500 hover:text-red-600 disabled:opacity-40"
          >
            Clear chat
          </button>
        )}
      </header>

      <div className="flex-1 overflow-y-auto px-6 py-6">
        {messages.length === 0 ? (
          <div className="mx-auto mt-16 max-w-xl text-center">
            <h2 className="text-2xl font-semibold text-slate-900">Hi! What would you like to know?</h2>
            <p className="mt-2 text-sm text-slate-500">
              Every answer links to the policy section it came from.
            </p>
            <div className="mt-8 grid gap-2 sm:grid-cols-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => onSend(s)}
                  className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 shadow-sm hover:border-indigo-300 hover:text-indigo-700"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-4">
            {messages.map((m) => (
              <MessageBubble
                key={m.id}
                message={m}
                onOpenCitation={onOpenCitation}
                titleOf={titleOf}
                onSearchAll={onSearchAll}
              />
            ))}
            {waitingForFirstWord && <WaitingIndicator />}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <form onSubmit={submit} className="border-t border-slate-200 bg-white px-6 py-4">
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              // Enter sends, Shift+Enter adds a new line.
              if (e.key === 'Enter' && !e.shiftKey) submit(e)
            }}
            maxLength={MAX_QUESTION_LENGTH}
            rows={1}
            placeholder="Ask a question about ETech policies…"
            className="max-h-40 flex-1 resize-none rounded-xl border border-slate-300 px-4 py-2.5 text-sm focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 focus:outline-none"
          />
          {isBusy ? (
            <button
              type="button"
              onClick={onStop}
              className="rounded-xl bg-slate-200 px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-300"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-40"
            >
              Send
            </button>
          )}
        </div>
        <p className="mx-auto mt-1 max-w-3xl text-right text-xs text-slate-400">
          {input.length}/{MAX_QUESTION_LENGTH}
        </p>
      </form>
    </main>
  )
}
