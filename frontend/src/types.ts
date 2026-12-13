// Shapes shared with the backend API (see backend/app/api/schemas.py).

export type Role = 'user' | 'assistant'

export interface Citation {
  number: number
  source: string
  page: number | null
  section: string | null
  text: string
}

export interface DocumentInfo {
  source: string
  title: string
  chunks: number
}

export interface ChatMessage {
  id: string
  role: Role
  content: string
  citations: Citation[]
  status: 'streaming' | 'done' | 'error'
  searchedSources?: string[] // which documents were searched (empty = all)
  found?: boolean
  grounded?: boolean
}

// What the backend accepts as history: just role + text.
export interface HistoryMessage {
  role: Role
  content: string
}

// Events coming from POST /chat/stream
export type StreamEvent =
  | { type: 'token'; text: string }
  | { type: 'done'; citations: Citation[]; found: boolean; grounded: boolean }
  | { type: 'error'; message: string }
