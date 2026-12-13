import { useEffect, useState } from 'react'
import { fetchDocuments } from './api'
import { ChatView } from './components/ChatView'
import { Sidebar } from './components/Sidebar'
import { SourcePanel } from './components/SourcePanel'
import type { Citation, DocumentInfo } from './types'
import { useChat } from './useChat'

export default function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [documentsError, setDocumentsError] = useState<string | null>(null)
  const [selected, setSelected] = useState<string[]>([]) // empty = search all documents
  const [openCitation, setOpenCitation] = useState<Citation | null>(null)
  const chat = useChat()

  useEffect(() => {
    fetchDocuments()
      .then(setDocuments)
      .catch(() => setDocumentsError('Could not reach the server. Is the backend running?'))
  }, [])

  const toggle = (source: string) =>
    setSelected((current) =>
      current.includes(source) ? current.filter((s) => s !== source) : [...current, source],
    )

  return (
    <div className="flex h-full text-slate-900">
      <Sidebar
        documents={documents}
        error={documentsError}
        selected={selected}
        onToggle={toggle}
        onClearSelection={() => setSelected([])}
      />
      <ChatView
        messages={chat.messages}
        isBusy={chat.isBusy}
        onSend={(question) => chat.send(question, selected)}
        onStop={chat.stop}
        onClear={() => {
          chat.clear()
          setOpenCitation(null)
        }}
        onOpenCitation={setOpenCitation}
        titleOf={(source) => documents.find((d) => d.source === source)?.title ?? source}
        onSearchAll={() => setSelected([])}
      />
      {openCitation && <SourcePanel citation={openCitation} onClose={() => setOpenCitation(null)} />}
    </div>
  )
}
