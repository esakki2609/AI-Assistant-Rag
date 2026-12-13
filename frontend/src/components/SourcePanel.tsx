import { citationLabel } from '../citations'
import type { Citation } from '../types'

interface Props {
  citation: Citation
  onClose: () => void
}

/** Shows the exact passage an answer was based on, so the user can verify it. */
export function SourcePanel({ citation, onClose }: Props) {
  const [header, ...body] = citation.text.split('\n')
  return (
    <aside className="flex w-96 shrink-0 flex-col border-l border-slate-200 bg-white">
      <div className="flex items-start justify-between border-b border-slate-200 px-5 py-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
            Source [{citation.number}]
          </p>
          <h2 className="text-sm font-semibold text-slate-900 capitalize">{citationLabel(citation)}</h2>
          <p className="text-xs text-slate-500">{citation.source}</p>
        </div>
        <button
          onClick={onClose}
          aria-label="Close source"
          className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
        >
          ✕
        </button>
      </div>
      <div className="flex-1 overflow-y-auto px-5 py-4">
        <p className="mb-2 text-xs font-medium text-slate-500">{header}</p>
        <blockquote className="whitespace-pre-wrap border-l-4 border-indigo-200 pl-3 text-sm leading-relaxed text-slate-700">
          {body.join('\n')}
        </blockquote>
      </div>
    </aside>
  )
}
