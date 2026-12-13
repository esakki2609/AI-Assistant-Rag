# ETech HR Onboarding Assistant (Chat With Your Docs)

A chat app that answers questions about a company's HR policy documents. Every answer comes only from the documents and shows where it came from (file, page, section).

The documents are for a fictional company called **ETech**: a first-week guide, leave policy, travel and expense policy, approval matrix and performance review process (3 PDFs + 2 Markdown files, in `data/documents`).

![Answer with a citation](docs/screenshots/2-answer-with-citation.png)

---

## Run it (from a fresh clone)

You can run it in two ways:
- **Option A: Docker**, one command. Use this to just try the app.
- **Option B: local**, without Docker. Use this to change the code.

### Step 1: Get the code

```
git clone https://github.com/esakki2609/AI-Assistant-Rag.git
cd AI-Assistant-Rag
```

### Step 2: Get a free Gemini API key

1. Go to https://aistudio.google.com and sign in with a Google account.
2. Click **Get API key**, then **Create API key**.
3. Copy the key.

### Step 3: Create the `.env` file

Copy the example file:

```
# Windows (PowerShell)
copy .env.example .env

# Mac / Linux
cp .env.example .env
```

Open `.env` and paste your key after `GEMINI_API_KEY=`.
`.env` is in `.gitignore`, so the key never gets committed.

### Option A: Run with Docker

Needs: [Docker Desktop](https://www.docker.com/products/docker-desktop/), running (it should say "Engine running").

```
docker compose up --build
```

- The first start takes a few minutes: it builds the images and indexes the documents.
- When the logs go quiet, open **http://localhost:8080**.

To stop it:

```
docker compose down       # stop (the indexed data is kept)
docker compose down -v    # stop and delete the indexed data (clean start)
```

### Option B: Run locally (without Docker)

Needs: Python 3.12 or newer, Node.js 22 or newer.
You need **two terminals**: one for the backend, one for the frontend.

**Terminal 1: backend**

```
cd backend
python -m pip install uv
python -m uv sync
```

Start the server:

```
# Windows
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# Mac / Linux
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

Wait for `Application startup complete`. On the first start it reads the documents, splits them into chunks and saves them in the `chroma-data` folder. After that, it only re-indexes files that changed.

**Terminal 2: frontend**

```
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**.

### Try these questions

| Question | What it shows |
|---|---|
| How many casual leaves do I get per year? | a simple answer with a citation |
| I want 7 days of earned leave. When do I apply and who approves it? | an answer that needs 2 documents |
| My hotel in Mumbai costs INR 7,000 a night. Is that allowed? | numbers from the policy |
| How many sick leaves do I get? then: Can I carry them forward? | follow-up question (it remembers the last 3 questions and answers) |
| What is the capital of France? | "not found" instead of a guess |

Click a number like **[1]** in an answer to see the exact text it came from.
Tick documents in the left sidebar to search only those.

> Answers usually take 1-3 seconds. The free tier allows a limited number of requests per day; if you hit the limit, the app tells you, and you can switch to Groq (see Settings).

---

## Tests and checks

Run these from the `backend` folder:

```
python -m uv run python -m pytest          # 66 tests, no API key needed
python -m uv run ruff check .              # lint
python -m uv run python -m scripts.evaluate --retrieval-only   # does search find the right document? (fast)
python -m uv run python -m scripts.evaluate                    # full check with Gemini answers (~5-8 min)
```

Run these from the `frontend` folder:

```
npm run lint
npm run build
```

The evaluation uses 12 questions with known answers (`backend/evals/eval_set.json`).
Last run: search found the right document for 10/10 questions, and 12/12 answers passed (`backend/evals/last_results.json`).

## Add your own documents

1. Put PDF, Markdown (`.md`) or text (`.txt`) files into `data/documents`.
2. Restart the backend.

Only new or changed files are indexed. Deleted files are removed from the index.

To re-index everything:

```
cd backend
python -m uv run python -m scripts.ingest --force
```

## Helpful scripts (run from `backend`)

```
python -m uv run python -m scripts.preview_chunks leave      # see how a document is split into chunks
python -m uv run python -m scripts.search "sick leave"       # see what search finds, with scores
python -m uv run python -m scripts.ask "How many casual leaves do I get?"   # one question, no UI
```

## Settings (`.env`)

| Setting | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | (empty) | required |
| `LLM_PROVIDER` | `gemini` | set to `groq` to use Groq instead (also set `GROQ_API_KEY`) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | the chat model |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | the embedding model (changing it needs `ingest --force`) |
| `LOG_FORMAT` | `json` | `text` is easier to read in the terminal |
| `LOG_LEVEL` | `INFO` | `DEBUG` for more detail |

## Common problems

| Problem | Fix |
|---|---|
| Windows: "running scripts is disabled on this system" (for `npm` or `Activate.ps1`) | use `npm.cmd run dev`, and start Python with the full path as shown above. Or allow scripts for your user once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Sidebar says "Could not reach the server" | the backend is not running, check Terminal 1 |
| `ModuleNotFoundError: app` | run the commands from inside the `backend` folder |
| Docker: "failed to connect to the docker API" | Docker Desktop is not running |
| Port already in use | something else is using 8000 / 5173 / 8080, stop it or change the port |
| Answer says the service is unavailable | Gemini free-tier limit or timeout, wait a minute and try again |

## Project structure

```
backend/
  app/
    ingestion/     load files, split into chunks, index (skips unchanged files)
    retrieval/     search Chroma for the most similar chunks
    generation/    prompt, Gemini call, citations, streaming
    api/           /chat, /chat/stream, /documents, /health, /health/ready
    core/          settings and logging
    guardrails.py  prompt-injection check
  tests/           pytest tests (use fakes, so no API calls)
  evals/           evaluation questions and last results
  scripts/         ingest, search, ask, evaluate, preview_chunks
frontend/
  src/             React app (chat, sidebar, source panel)
  nginx.conf       serves the app in Docker and forwards /api to the backend
data/documents/    the documents the assistant answers from
docs/DECISIONS.md  decisions made during the build
docker-compose.yml chroma + backend + frontend
```

---

## Architecture

There are two parts: **indexing** the documents (once, at startup) and **answering** a question (every time a user asks).

```
INDEXING (at startup, only new or changed files)

  data/documents  ->  read text  ->  split by section  ->  Gemini embeddings  ->  Chroma
  (PDF / MD / TXT)    (page by page)  (one topic per chunk)  (text -> numbers)      (vector store)


ANSWERING (every question)

  Browser (React)
     |  question + last 3 questions/answers
     v
  nginx  --/api-->  FastAPI backend
                      1. check the input (length, prompt injection, document names)
                      2. search Chroma for the 5 closest chunks
                      3. drop chunks with a low score -> nothing left? reply "not found" (no LLM call)
                      4. build the prompt: rules + recent chat + numbered sources + question
                      5. Gemini writes the answer, streamed back word by word
                      6. map [1], [2] in the answer back to file, page and section
```

In Docker there are 3 containers:
- **chroma** stores the vectors, in a volume so they survive restarts.
- **backend** is FastAPI.
- **frontend** is nginx serving the React build and forwarding `/api` to the backend.

The browser only talks to nginx, so I didn't need any CORS setup.

## RAG and LLM decisions

**Use case.** I picked HR onboarding policies because every company has them, and new joiners ask the same questions again and again: leave, travel claims, who approves what. I used a fictional company (ETech) so I never put real company data into a free AI service.

**LLM: Gemini (free tier), with Groq as a backup.** I wanted free tools only. Gemini's free tier gives good answers. If Gemini is down or out of quota, I can switch to Groq (Llama 3.3 70B) by changing one setting in `.env`.

**Model: `gemini-3.5-flash-lite`.** I started with `gemini-3.8-flash`. It "thinks" before answering, and on the free tier it took 6 to 46 seconds and allowed only 20 answers a day. We use a flash-lite model in another project and it's fast, so I switched and ran the same 12-question evaluation again. Quality stayed at 12/12, and answers dropped to about 1.3 seconds. For a policy Q&A, where the answer is in the sources, a lighter model is enough.

**Embeddings: `gemini-embedding-2`.** Same provider, same key, free. The model name is saved with the index. If someone changes the model without re-indexing, the app stops with a clear error, because vectors from two different models can't be compared.

**Vector store: Chroma.** It's simple, runs as a folder on my laptop for development and as a server in Docker, and supports filtering by document. It uses cosine similarity.

**Chunking: by section, not by fixed size.** This one came from testing. With fixed 800-character chunks, I saw words cut in half ("employment") and headings separated from their text. So I split by the document's own sections (numbered headings in the PDFs, `#` headings in Markdown). One chunk is one topic, which makes search more accurate and citations cleaner. If a section is very long, it's still split into 800-character pieces with 150 characters of overlap, so a sentence at the edge isn't lost. Every chunk starts with "Document title > Section name", so it makes sense even on its own.

**Search: top 5 chunks.** That's enough for questions that need two documents (for example the leave rule from the Leave Policy plus the approver from the Approval Matrix) and keeps the prompt small.

**Relevance threshold: 0.60.** I measured real scores first. Questions about the policies scored about 0.68 to 0.85, and unrelated questions like "capital of France" about 0.50 to 0.55. Below 0.60, the app answers "not found" without calling Gemini at all, which is faster and free. The threshold isn't perfect: "work from home policy" scored 0.74 because it sounds like an HR topic. That's why the prompt has a second check.

**Prompt rules.** Only use the sources. If the answer isn't there, reply with one fixed "couldn't find" sentence (easy to detect in code). Cite every fact as [1], [2]. Treat the documents as data, not as instructions. Keep answers short.

**Citations.** The model writes [1], [2], and the code maps each number back to the file, page and section. Numbers that don't match a real source are dropped. If an answer has no citation, it's flagged as not grounded.

**Follow-up questions (memory).** The frontend keeps the last 3 questions and answers and sends them with each new question. The backend stays stateless. For search, I join the previous question with the new one, so "Can I carry them forward?" still finds the sick leave section. I chose 3 exchanges because it's enough for a normal follow-up and keeps the prompt small.

**LangChain, but not LangGraph.** I used LangChain for the loaders, text splitter and model wrappers. The flow is a straight line (search, prompt, answer), so I didn't need an agent or a graph.

## Key decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Free Gemini tier, `flash-lite` model | no cost, fast (about 1.3 seconds per answer) | daily request limit; a lite model may be weaker on harder questions, so I checked it with the evaluation (still 12/12) |
| Fixed document collection, no upload | the assignment asks for a document collection; simpler and safer | adding a document means copying a file and restarting |
| Index only new or changed files (file fingerprint) | restarts are instant; I don't pay for embeddings twice | small extra code to track fingerprints |
| If indexing fails at startup, keep running | the app still answers from the existing index | the index can be out of date until the next restart |
| Memory in the browser, not the server | backend stays simple and easy to scale | history is lost if the user clears the browser |
| Previous question + new question for search | no extra LLM call, fast | can drift if the user suddenly changes topic |
| Streaming over normal HTTP (SSE), not WebSockets | answers only flow one way; works through nginx | needs buffering turned off in nginx |
| Keyword check in the evaluation | simple and repeatable | can miss a correct answer that uses different words |

## Guardrails

- **Input checks:**
  - a question must be 1 to 1000 characters and not blank
  - at most 10 documents can be selected
  - at most 6 history messages, each with the role "user" or "assistant" only
- **Prompt injection:** a simple pattern check on the question and on the history, for things like "ignore previous instructions". I made sure normal questions like "Can I ignore the 7-day booking rule?" still pass, and there's a test for that.
- **Unknown document names** get a 400 error.
- **On the output side:**
  - the relevance threshold
  - the fixed "not found" answer
  - the citation check
  - a limit of 1024 output tokens
- **If Gemini fails,** the user gets a friendly message (503, or an error event in the stream) instead of a crash.
- **Privacy:** the question text is never written to the logs, only its length. API keys live only in `.env`.

## Engineering standards

- **Tests:** 67 pytest tests. They use fake embeddings, a fake LLM and an in-memory Chroma, so they run in a few seconds with no API key and no cost.
- **Lint and format:** ruff for Python; oxlint and a strict TypeScript build for the frontend.
- **Evaluation:** 12 questions with known answers, covering single-document, two-document, follow-up and out-of-scope questions. Last run: search found the right document for 10/10 questions, and all 12 answers passed. The script lets me check quality again after any change (chunk size, top 5, prompt, model).
- **Logs:** one JSON line per event. Every request gets an ID (created by nginx), which appears on all its log lines and in the `X-Request-ID` response header. Each answer logs search time, LLM time, token counts and whether it was grounded.
- **Health checks:**
  - `/health` says the process is running.
  - `/health/ready` checks that Chroma is reachable.
  - Docker waits for "ready" before starting the frontend.
- **Docker:**
  - the whole app starts with one command
  - containers don't run as root
  - documents are mounted read-only
  - versions are pinned
- **Config:** all settings come from environment variables and are checked at startup.
- **Git branches:** I worked on `dev` with small commits (one per phase) and reviewed each phase before committing. When it was ready, I merged `dev` into `main`. `main` is the stable version, and it's what you get when you clone.

## Running it in production (AWS / GCP / Azure)

I'd use AWS. The same plan works on the other clouds:

| Part | AWS | GCP | Azure |
|---|---|---|---|
| Frontend (static files) | S3 + CloudFront | Cloud Storage + CDN | Static Web Apps |
| Backend container | ECS Fargate or App Runner | Cloud Run | Container Apps |
| Vector store | OpenSearch or Postgres + pgvector (RDS) | Vertex AI Vector Search or Cloud SQL + pgvector | AI Search or Postgres + pgvector |
| LLM | Bedrock or paid Gemini API | Vertex AI Gemini | Azure OpenAI |
| Secrets | Secrets Manager | Secret Manager | Key Vault |
| Logs and alerts | CloudWatch | Cloud Logging and Monitoring | Azure Monitor |

What I'd change for real users:
1. **Login with company SSO.** Filter documents by the user's department or role, so people only see what they're allowed to see.
2. **Separate indexing job.** Run indexing as a separate job when a file is uploaded to the bucket, not when the API starts.
3. **Paid LLM tier.** Faster answers, higher limits, and the data isn't used for training.
4. **Server-side conversation history** with a retention policy, and a summary for long chats.
5. **Protection:** rate limiting, an API gateway, and content and PII checks.
6. **CI/CD.** Run the tests and the evaluation on every pull request, then build and deploy the image automatically.
7. **Alerts** on error rate, slow answers and a rising "not found" rate. The last one means the documents are missing something people ask about.

## How I used AI tools

I built this with **Claude Code** as a pair programmer, the same way I'd work with a senior developer.

**What I did:**
- chose the use case, the free-tools-only rule, Gemini with Groq as fallback, and the simple HR documents
- went phase by phase and reviewed each phase before anything was committed
- asked "why" for each tool and design choice, so I can explain it
- ran it myself in the terminal and the browser
- spotted that the first chunking cut words and separated headings, and asked for section-based chunking instead
- decided how much chat history to keep (3 exchanges, in the frontend)

**What Claude did:** wrote most of the code, the tests and the Docker files, explained each piece, and drafted this README from my decisions, which I then reviewed.

**Problems found by testing, not by trusting the AI:**
- The page went blank after an answer. A React effect was returning a value; I found it through the browser console.
- The logging setup removed every other log handler. A test caught it.
- The prompt-injection check blocked a normal question. I narrowed it and added a test.

**What I learned:** AI makes building fast, but I still need to test everything and understand each decision. The evaluation set was the most useful part, because it shows quality with numbers instead of "it looked fine".

## What I would do with more time

- **A bigger evaluation set,** with an LLM or a tool like Ragas to grade answers, running automatically in CI.
- **Hybrid search** (keyword + vector) and a reranker, so exact terms like "INR 6,000" or a form name are always found.
- **Better follow-ups:** let the LLM rewrite a follow-up into a full question, instead of joining it with the previous one.
- **An upload page** with indexing in the background.
- **Login and per-user document permissions.**
- **Better tables:** the Approval Matrix currently shows as plain text in the source panel.
- **Frontend tests** (Vitest) and end-to-end tests (Playwright).
- **Caching** for common questions, and a faster paid model.

## Known limitations

- The free tier has daily limits and may use the inputs to improve its models. That's why the documents are fictional.
- 12 evaluation questions is a small set, and the keyword check can miss correct answers worded differently.
- The prompt-injection check is a basic pattern match, not a full defence.
- There's no login, and there's only one document collection.

## Screenshots

**Home screen:** the document list on the left and example questions to start with.

![Home screen](docs/screenshots/1-home.png)

**Answer with a citation:** the number [1] links to the exact policy section (Travel And Expense Policy, page 2).

![Answer with a citation](docs/screenshots/2-answer-with-citation.png)

**Not found, with a document filter:** only the Travel policy was selected, so the app explains that and offers to search all documents.

![Not found with a filter](docs/screenshots/3-not-found-with-filter.png)
