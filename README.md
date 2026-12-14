# AYURIP

**AYURIP** is a multi-agent knowledge assistant for Ayurveda, traditional Indian
knowledge, and intellectual-property (IP) awareness. It answers only from a
curated knowledge base, cites the passages it used, verifies the answer before
displaying it, and escalates when the evidence is insufficient or the question
requires professional judgment.

> AYURIP provides information and research assistance. It is **not** legal
> advice, a patentability or infringement opinion, or a substitute for a
> qualified Ayurvedic practitioner, IP attorney, or regulatory professional.

---

## What is implemented

| Area | Implementation |
|---|---|
| Ingestion | PDF (PyMuPDF), TXT, Markdown; page preservation; stable content-addressed chunk IDs; conservative metadata |
| Vector store | Pinecone via `langchain-pinecone` (`PineconeEmbeddings`, `PineconeVectorStore`) |
| Retrieval | Dense Pinecone + local BM25 over the same chunk corpus + RRF + CrossEncoder reranking |
| Orchestration | LangGraph state machine with bounded answer revision |
| Agents | Scope Guard, Retrieval, Answer, Verifier, Escalation |
| External research | Tavily through its official Python client, fully separate from KB evidence |
| Citations | Generated only from actually retrieved documents; internal/external distinction |
| Persistence | SQLite (SQLAlchemy 2.0): sessions, messages, answers, citations, turn logs |
| API | FastAPI: chat, citations, sessions, health |
| UI | Dark HTML/CSS/JavaScript chat, history, source panel, developer trace |
| Tests | 75 automated tests with mocked LLMs and external services |

### Deliberately out of scope

No TKDL integration, TKDL guidance, prior-art search, patent similarity or
prior-art analysis, external patent database search, or claims of access to
official government databases. AYURIP does not provide legal conclusions.

---

## Architecture

```
data/raw/*.pdf|txt|md
        │
        ▼
ingestion/loader.py ──► chunker.py ──► metadata.py
        │
        ├──► data/processed/chunks.jsonl  (BM25 corpus)
        │
        └──► embedder.py ──► Pinecone index (dense corpus)

question
   │
   ▼
Scope Guard ──► Retrieval Agent ──► Dense (Pinecone) + BM25
                                      │
                                      ▼
                                   RRF fusion
                                      │
                                      ▼
                                CrossEncoder
                                      │
                         sufficient? ─┴─► optional Tavily (separate)
                                      │
                                      ▼
                                 Answer Agent
                                      │
                                      ▼
                                 Verifier Agent
                                   │        │
                                valid     invalid
                                   │        │
                             Finalize    Revision (bounded)
                                            │
                                     retry limit → Escalation

API → SQLite: session, messages, answer, citations, turn log
```

`orchestrator/graph.py` contains orchestration only. Agent behaviour lives in
`agents/`, retrieval mechanics in `retrieval/`, and persistence in `storage/`.

---

## Quick start

### 1. Requirements

- Python 3.11+ (tested on 3.13)
- A Pinecone account and API key
- An OpenAI-compatible chat model endpoint
- Optional: Tavily API key for external web research

### 2. Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. Configure

```bash
cp .env.example .env
```

Fill in at minimum:

```dotenv
LLM_API_KEY=...
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1

PINECONE_API_KEY=...
PINECONE_INDEX_NAME=ayurip
PINECONE_NAMESPACE=ayurip-kb
PINECONE_EMBED_MODEL=multilingual-e5-large

TAVILY_API_KEY=...        # optional
DATABASE_URL=sqlite:///./ayurip.db
```

Never commit `.env`.

### 4. Add curated documents

Put only documents you are allowed to use into `data/raw/` (subdirectories are
scanned recursively). Supported now: `.pdf`, `.txt`, `.md`, `.markdown`.
DOCX is not implemented yet; the loader is structured so it can be added
without changing the rest of the pipeline.

Every ingested chunk starts with `is_verified: false`. Ingestion is not human
review, and AYURIP never claims otherwise.

### 5. Build the index

```bash
# First run: creates the index if missing, chunks, embeds, upserts, probes
python -m ingestion.build_index

# Dry run without Pinecone (loads + chunks + writes the BM25 corpus)
python -m ingestion.build_index --dry-run

# Ingest one curated fact-ID knowledge-base PDF (PAT-03, NDPS-01, etc.)
python -m ingestion.build_index --pdf data/AYURIP_Knowledge_Base_v2.0.pdf

# Re-embed everything
python -m ingestion.build_index --full

# Fail instead of creating a missing index
python -m ingestion.build_index --no-create-index
```

The build command:

- validates the index dimension and ingestion manifest before embedding;
- never deletes or recreates an existing index;
- skips sources whose chunk IDs and content hashes are unchanged;
- upserts current chunks, verifies a newly written vector is queryable, then
  deletes superseded IDs for changed sources, so a failed embed/upsert never
  removes retrievable data first;
- prunes vectors for source files deleted from `data/raw` (only when building
  the configured raw directory, never for a `--input` subset);
- batch-upserts and logs failures with chunk IDs;
- runs a real query probe after upsert to prove a chunk is stored and retrievable;
- writes `data/processed/chunks.jsonl` and `data/processed/index_manifest.json`.

The application does **not** re-ingest on startup. Ingestion is an explicit,
repeatable command.

---

## Embedding / index contract (important)

There was **no pre-existing AYURIP ingestion code or Pinecone index** in this
workspace to preserve. The default contract is:

| Setting | Default |
|---|---|
| `PINECONE_EMBED_MODEL` | `multilingual-e5-large` |
| Dimension | `1024` (known hosted-model dimension) |
| Metric | `cosine` |

The dimension is derived from `KNOWN_EMBEDDING_DIMENSIONS` in `config.py` or an
explicit `PINECONE_EMBED_DIMENSION`. Ingestion and retrieval both call
`services/pinecone_client.py`; if the index dimension or manifest model does not
match configuration, they raise `IndexContractError` rather than mixing
embeddings.

### Safe migration to a different embedding model

**Never** re-embed into an existing index created for another model, and never
delete the old index in place.

1. Create a **new** index name (e.g. `ayurip-v2`) in the Pinecone console or let
   the build command create it, with the new model's dimension.
2. Set `PINECONE_INDEX_NAME=ayurip-v2`, the new `PINECONE_EMBED_MODEL`, and
   `PINECONE_EMBED_DIMENSION` if the model is not in the known map.
3. Remove the old local manifest (`data/processed/index_manifest.json`) or point
   `DATA_DIR` at a fresh processed directory.
4. Run `python -m ingestion.build_index --full`.
5. Verify the probe succeeds and run representative queries.
6. Switch the API/UI environment to `ayurip-v2` only after verification.
7. Keep the old index until the rollback window closes.

If an existing index has the wrong dimension, the build command fails with a
migration message. It does not repair, delete, or recreate that index.

---

## Run the application

### API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- Swagger: `http://localhost:8000/docs`
- Health: `GET http://localhost:8000/api/health`

### Web interface

Open `http://localhost:8000` after starting the API. The dark HTML/CSS/JavaScript
interface is served by FastAPI and calls the API from the same origin.

---

## API

### `POST /api/chat`

```json
{
  "session_id": null,
  "message": "What information does AYURIP have about Ashwagandha?"
}
```

Response:

```json
{
  "session_id": "...",
  "answer": "... [KB1] ...",
  "status": "completed",
  "citations": [
    {
      "id": "...",
      "source_type": "internal",
      "source_name": "reference.pdf",
      "page_number": 4,
      "quoted_text": "...",
      "metadata": {"chunk_id": "...", "label": "KB1"}
    }
  ],
  "verification": {"is_valid": true, "issues": [], "citation_issues": []},
  "requires_escalation": false,
  "retry_count": 0,
  "trace": []
}
```

Pass an existing `session_id` to continue a conversation. Omit it to create one.
`status` is one of `completed`, `completed_with_caveat`, `escalated`, `error`.

### Other endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/citations/{id}` | Citation details |
| GET | `/api/sessions?limit=50&offset=0` | Conversation list |
| GET | `/api/sessions/{id}` | Conversation + messages + citations |
| GET | `/api/health` | DB, Pinecone, LLM, Tavily and corpus status (no secrets) |

Health intentionally reports `degraded` rather than faking availability when a
service is missing. It never returns API keys or full secret-bearing URLs.

---

## How retrieval works

1. **Dense** — Pinecone `PineconeVectorStore.as_retriever`, configurable `k`,
   metadata filters, dimension/manifest contract check.
2. **Sparse** — `BM25L` over `data/processed/chunks.jsonl`, the exact same chunks
   that were embedded. BM25L is used because its IDF stays positive on small
   corpora where BM25Okapi can collapse to zero scores.
3. **Fusion** — Reciprocal Rank Fusion (`RRF_K`, default 60), deduplicated by
   `chunk_id`, preserving dense and sparse ranks.
4. **Reranking** — CrossEncoder (`BAAI/bge-reranker-base` by default), configurable
   candidate and final counts. If the local model cannot load, retrieval degrades
   to RRF order and logs the failure; it does not crash the app.
5. **Normalised results** — chunk ID, text, source name, page, metadata, ranks,
   RRF score, rerank score.

If Pinecone is unavailable, the Retrieval Agent records a clear service error and
the workflow escalates. It never pretends retrieval succeeded. If Tavily is
unavailable but the internal KB evidence is sufficient, the internal answer still
proceeds.

---

## Agents

| Agent | Responsibility | Does not |
|---|---|---|
| `ScopeGuardAgent` | Classify in/out of scope, high-impact risk, external-search intent | Answer the question |
| `RetrievalAgent` | Rewrite query, call unified hybrid retrieval, assess evidence sufficiency | Implement retrieval internals or call Tavily directly |
| `AnswerAgent` | Generate an evidence-grounded answer with `[KBn]`/`[WEBn]` labels | Invent sources or fill gaps from memory |
| `VerifierAgent` | Check claim support, citation validity, contradictions, overstatement | Rewrite the answer |
| `EscalationAgent` | Explain refusal/uncertainty and suggest next steps | Fabricate an answer or legal conclusion |

`BaseAgent` centralises prompt loading, LLM access, tracing, logging and errors.
Each agent returns only its own state keys. The graph's `trace` list uses an
append reducer; agents never rewrite conversation state.

Prompts live in `prompts/*.txt`; no long prompts are embedded in Python.

### Verification and retries

`MAX_VERIFICATION_RETRIES` controls revision attempts: a value of `2` allows the
initial draft plus up to two revisions before escalating. The verifier fails closed:

- unknown `[KBn]`/`[WEBn]` labels invalidate the answer;
- factual answers without citations are invalid unless they are explicit
  insufficient-evidence responses;
- verifier LLM failure does not pass the answer;
- when retries are exhausted, the workflow escalates instead of returning an
  unsupported answer.

---

## Storage

SQLite tables:

- `sessions` — id, optional user_id, title, timestamps
- `messages` — role, content, session, timestamp
- `answers` — answer text, status, verification status
- `citations` — internal/external source, page, URL, supporting excerpt, metadata
- `turn_logs` — query, scope decision, chunk IDs, Tavily usage, agent status,
  verification, final status, retry count, error, duration

Large embeddings are never stored in SQLite; they belong in Pinecone.

---

## Configuration reference

All settings are environment variables with defaults in `config.py`.

| Variable | Purpose | Default |
|---|---|---|
| `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` | Chat model | —, `gpt-4o-mini`, OpenAI |
| `LLM_TIMEOUT_SECONDS` | Model request timeout | `60` |
| `PINECONE_API_KEY` | Pinecone auth | — |
| `PINECONE_INDEX_NAME` | Index | `ayurip` |
| `PINECONE_NAMESPACE` | Namespace | `ayurip-kb` |
| `PINECONE_EMBED_MODEL` | Hosted embedding model | `multilingual-e5-large` |
| `PINECONE_EMBED_DIMENSION` | Dimension override | known map / required |
| `PINECONE_CLOUD`, `PINECONE_REGION`, `PINECONE_METRIC` | Index creation | `aws`, `us-east-1`, `cosine` |
| `TAVILY_API_KEY`, `TAVILY_MAX_RESULTS` | External search | —, `5` |
| `ENABLE_WEB_SEARCH` | Allow Tavily | `true` |
| `WEB_SEARCH_FALLBACK` | Try Tavily before escalating an unsupported/out-of-scope question | `true` |
| `DATABASE_URL` | DB | `sqlite:///./ayurip.db` |
| `DATA_DIR` | Raw + processed data | `./data` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Chunking | `1200`, `200` |
| `DENSE_TOP_K`, `BM25_TOP_K`, `RETRIEVAL_TOP_K` | Retrieval counts | `30`, `30`, `20` |
| `RRF_K` | RRF constant | `60` |
| `RERANK_ENABLED`, `RERANK_MODEL` | CrossEncoder | `true`, `bge-reranker-base` |
| `RERANK_CANDIDATES`, `RERANK_TOP_N` | Rerank counts | `20`, `5` |
| `MAX_VERIFICATION_RETRIES` | Revision limit | `2` |
| `WEB_SEARCH_TRIGGER` | `insufficient_only` or `insufficient_or_current` | latter |
| `API_HOST`, `API_PORT`, `CORS_ORIGINS` | API | `0.0.0.0`, `8000`, localhost:8501 |

---

## Tests

```bash
pytest
```

The suite covers:

- PDF/TXT/Markdown loading, page preservation, extraction errors;
- stable chunk IDs, duplicate-filename isolation, metadata validation, dry-run
  ingestion, shared BM25 corpus;
- incremental planning, superseded-ID deletion, removed-source pruning;
- BM25 retrieval/filters, RRF deduplication, reranking and degradation;
- dense retriever normalization and failure handling;
- Pinecone dimension/manifest contract, no-recreate guarantee, and cache-key
  regression coverage for unhashable Settings;
- all five agents with mocked LLM outputs;
- graph routing: in-scope, out-of-scope, Tavily success/failure, verification
  retry, retry-limit escalation, high-impact caveat;
- Tavily client response normalization and missing-key errors;
- citation construction and unknown-label rejection;
- session/message/answer/citation/turn-log persistence;
- FastAPI chat, sessions, citations, health and validation.

No real LLM, Pinecone or Tavily credits are used by the tests.

### Verification status of this checkout

- `pytest`: **75 passed**.
- Ingestion dry run: verified locally.
- API/DB/citation flows: verified with a stub workflow through `TestClient`.
- Live Pinecone upsert/query, live LLM calls, and live Tavily calls: **not
  executed here** because no credentials were available. The code paths are
  real integrations, not mock-only stubs, but they require configured keys to
  verify in your environment. Run `python -m ingestion.build_index` and check
  `/api/health` after configuration.

---

## Operational notes and limitations

- **BM25 is local.** Each API process keeps an in-memory BM25 cache keyed by the
  corpus file's mtime/size. In multi-container deployments, mount
  `data/processed/` on shared persistent storage or rebuild it in each container.
- **No authentication.** `user_id` is optional metadata; there is no user
  isolation. Add auth before exposing the API publicly.
- **SQLite** is suitable for local/single-node use. Use PostgreSQL for multiple
  workers or concurrent production traffic.
- **CrossEncoder** downloads model weights on first use. Without network access it
  degrades to RRF order; this is logged and visible in the trace.
- **Pinecone serverless** is eventually consistent. The ingestion probe retries
  briefly; a failure reports a clear error and does not write the manifest.
- **Stale vectors** for changed sources are deleted after the new chunks are
  upserted. Sources deleted from `data/raw` are pruned on the next default build.
  A build run with `--input` on a subset deliberately skips pruning, so pass the
  full raw directory (or run the default) to remove deleted documents.
- **Source identity is the relative path** under `data/raw`, not just the
  filename. Two files with the same name in different folders are distinct. Moving
  or renaming a file changes its IDs and triggers re-ingestion of that source.
- **SQLite write locks.** Each chat commits the user turn before invoking the
  agent graph, so a slow LLM call does not hold a database write transaction.
- **No DOCX yet.** The loader's format dispatch is the extension point.
- **Ingested sources are unverified** (`is_verified: false`) unless a separate
  human review process is added later.

---

## Project layout

```
AYURIP/
├── agents/            base + five agents + typed schemas
├── orchestrator/      state, routers, LangGraph workflow
├── retrieval/         dense, BM25, RRF, reranker, unified pipeline
├── ingestion/         loader, chunker, metadata, embedder, index builder
├── services/          LLM client, Pinecone contract, Tavily, citations, chat, prompts
├── storage/           SQLAlchemy models, DB setup, turn log
├── api/               FastAPI schemas, routes, app
├── prompts/           agent prompts as text files
├── app/static/        Browser UI served by FastAPI
├── data/raw/          your curated documents (not committed)
├── data/processed/    generated chunks + manifest (not committed)
└── tests/             75 mocked, offline tests
```
