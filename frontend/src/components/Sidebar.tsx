import type { DocumentInfo } from '../types'

interface Props {
  documents: DocumentInfo[]
  error: string | null
  selected: string[]
  onToggle: (source: string) => void
  onClearSelection: () => void
}

const fileType = (source: string) => source.split('.').pop()?.toUpperCase() ?? ''

export function Sidebar({ documents, error, selected, onToggle, onClearSelection }: Props) {
  return (
    <aside className="flex w-72 shrink-0 flex-col border-r border-slate-200 bg-white">
      <div className="border-b border-slate-200 px-5 py-4">
        <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">ETech</p>
        <h1 className="text-lg font-semibold text-slate-900">HR Onboarding Assistant</h1>
        <p className="mt-1 text-xs text-slate-500">Answers come only from the documents below.</p>
      </div>

      <div className="flex items-center justify-between px-5 pt-4 pb-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Knowledge base
        </h2>
        {selected.length > 0 && (
          <button onClick={onClearSelection} className="text-xs text-indigo-600 hover:underline">
            Search all
          </button>
        )}
      </div>
      <p className="px-5 pb-2 text-xs text-slate-500">
        {selected.length
          ? `Searching ${selected.length} selected document${selected.length > 1 ? 's' : ''}`
          : 'Searching all documents. Tick to narrow down.'}
      </p>

      <ul className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
        {error && <li className="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700">{error}</li>}
        {documents.map((doc) => (
          <li key={doc.source}>
            <label className="flex cursor-pointer items-start gap-3 rounded-lg px-2 py-2 hover:bg-slate-50">
              <input
                type="checkbox"
                className="mt-1 accent-indigo-600"
                checked={selected.includes(doc.source)}
                onChange={() => onToggle(doc.source)}
              />
              <span className="min-w-0">
                <span className="block text-sm font-medium text-slate-800">{doc.title}</span>
                <span className="block text-xs text-slate-500">
                  {fileType(doc.source)} · {doc.chunks} sections
                </span>
              </span>
            </label>
          </li>
        ))}
      </ul>
    </aside>
  )
}
