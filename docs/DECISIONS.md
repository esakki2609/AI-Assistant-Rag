# Decisions log

Short notes on each decision: what we chose, what we rejected, and why.
This is raw material for the README. The README itself is written in my own words.

## D1: Option 1, "Chat With Your Docs"
- **Chose:** a provided document collection (`data/documents/`), indexed at startup. Upload is a stretch goal.
- **Why:** it matches the brief ("a document collection") and builds on the RAG fundamentals I know, so I could go deep on quality instead of wide on scope.
- **Rejected:** Option 2 (code needs AST-aware chunking), Option 3 (needs transcript data, plus voice scope), Option 4 (comparing across documents; subjective answers are hard to evaluate).

## D2: Zero-cost stack, with providers behind config
- **LLM:** Gemini free tier (main), Groq free tier (fallback). Rejected OpenAI and Claude because they're paid.
- **Embeddings:** Gemini embedding model (main), local bge-small (optional fallback). OpenAI embeddings have no free tier.
- **Why config-switchable:** free tiers change their limits and models often. Swapping providers should be a one-line `.env` change, not a code change.
- **Risk noted:** the embedding model must be the same at index time and query time. We'll store the model name with the collection and refuse to mix models.
- **Privacy note:** free tiers may use inputs to improve the provider's models, so only use public or sample documents.

## D3: Chroma as the vector DB
- **Chose:** Chroma 1.5.9 in its own container (pinned version, persistent volume).
- **Rejected:** FAISS (a library, not a DB: no server, awkward deletes and metadata filtering). Qdrant and pgvector are noted as production upgrade paths.

## D4: LangChain without LangGraph
- **Why:** the RAG flow is linear (retrieve → prompt → generate). LangGraph is for branching, looping or agentic flows, so it would be over-engineering here. Kept as future work (e.g. query rewriting).
- **How:** use LangChain building blocks (loaders, splitter, model interfaces), but write the pipeline steps explicitly so every step is visible and testable.

## D5: Python FastAPI backend, React + TypeScript frontend
- **Why Python:** the most mature AI and evaluation libraries. FastAPI gives Pydantic validation and auto-generated API docs.
- **Why React + Vite:** fast to build, my strongest area. Rejected Next.js: we don't need server-side rendering because there's already a separate backend.

## D6: Project skeleton conventions (Phase 1)
- **Config:** `pydantic-settings`, read from env vars and `.env`, validated at startup (fail fast). Secrets use `SecretStr`. `.env` is git-ignored and `.env.example` documents the variables.
- **App factory:** `create_app()`, so tests can build a fresh app.
- **Dependencies:** `uv` with a lockfile, so builds are reproducible. Packages are added only in the phase that needs them.
- **Quality:** `ruff` for linting and formatting, `pytest` with FastAPI's `TestClient`.
- **Docker:** slim base image, dependency layer cached separately from code, non-root user, pinned image versions, documents mounted read-only.
