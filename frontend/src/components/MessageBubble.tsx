import type { ReactNode } from 'react'
import { citationLabel } from '../citations'
import type { ChatMessage, Citation } from '../types'

interface Props {
  message: ChatMessage
  onOpenCitation: (citation: Citation) => void
  titleOf: (source: string) => string
  onSearchAll: () => void
}

/** Turns "Apply 2 weeks ahead [1]." into text + a clickable [1] chip. Also renders **bold**. */
function renderAnswer(text: string, citations: Citation[], onOpen: Props['onOpenCitation']) {
  const byNumber = new Map(citations.map((c) => [c.number, c]))
  // Markdown list lines ("* item" / "- item") -> a real bullet
  text = text.replace(/^\s*[*-]\s+/gm, '• ')
  return text.split(/(\[\d+\]|\*\*[^*]+\*\*)/g).map((part, i): ReactNode => {
    const cite = part.match(/^\[(\d+)\]$/)
    if (cite) {
      const citation = byNumber.get(Number(cite[1]))
      if (!citation) return null // the backend dropped an invalid number: hide it
      return (
        <button
          key={i}
          onClick={() => onOpen(citation)}
          title={citationLabel(citation)}
          className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-indigo-100 px-1 align-text-top text-xs font-semibold text-indigo-700 hover:bg-indigo-200"
        >
          {citation.number}
        </button>
      )
    }
    if (part.startsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>
    return part
  })
}

export function MessageBubble({ message, onOpenCitation, titleOf, onSearchAll }: Props) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-sm text-white">
          {message.content}
        </div>
      </div>
    )
  }

  const notFound = message.status === 'done' && message.found === false
  const tone =
    message.status === 'error'
      ? 'border-red-200 bg-red-50 text-red-800'
      : 'border-slate-200 bg-white text-slate-800'

  return (
    <div className="flex justify-start">
      <div className={`max-w-[80%] rounded-2xl rounded-bl-sm border px-4 py-3 text-sm shadow-sm ${tone}`}>
        <div className="whitespace-pre-wrap leading-relaxed">
          {message.content ? renderAnswer(message.content, message.citations, onOpenCitation) : null}
          {message.status === 'streaming' && <span className="ml-0.5 animate-pulse">▍</span>}
        </div>

        {notFound && (
          // Not found: be helpful, not just "no". Say WHY and what to try next.
          <div className="mt-2 text-slate-600">
            {message.searchedSources?.length ? (
              <>
                <p>
                  You selected <strong>{message.searchedSources.map(titleOf).join(', ')}</strong>,
                  so I only searched there. Please ask a question about that document, or search
                  all documents.
                </p>
                <button
                  onClick={onSearchAll}
                  className="mt-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
                >
                  Search all documents
                </button>
              </>
            ) : (
              <p>Try rephrasing your question, or check with the HR team.</p>
            )}
          </div>
        )}

        {message.status === 'done' && message.found && message.grounded === false && (
          <p className="mt-2 text-xs text-amber-700">
            ⚠ This answer has no source reference. Please verify with HR.
          </p>
        )}

        {message.citations.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-100 pt-2">
            {message.citations.map((c) => (
              <button
                key={c.number}
                onClick={() => onOpenCitation(c)}
                className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-xs text-slate-600 capitalize hover:border-indigo-300 hover:text-indigo-700"
              >
                [{c.number}] {citationLabel(c)}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
