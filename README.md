# Engineering Knowledge Copilot

Local, cited RAG for technical runbooks, architecture guides and incident documentation. Includes a CLI, FastAPI API, browser interface, fictional 10-document corpus, 64 labeled questions, measured benchmarks, and automated tests.

**Status:** working offline prototype. Live Ollama model quality and production security are not validated. The synthetic corpus is demonstration data, not authoritative vendor guidance.

## 1. Quick start (Windows PowerShell)

Use Python 3.13. From the extracted repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
engineering-copilot index
engineering-copilot ask "What should I inspect when Kafka consumer lag rises?"
engineering-copilot ask "What is the Elasticsearch shard count?"
engineering-copilot serve
```

If PowerShell blocks activation, run commands through the venv Python executable using the module engineering_copilot.cli. Open http://127.0.0.1:8000 for the UI, or http://127.0.0.1:8000/docs for Swagger. Stop with Ctrl+C.

Linux/macOS:
```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
engineering-copilot index
engineering-copilot serve
```

The default needs no model, API key or payment. It uses 1,024-dimensional deterministic hashing (a **lexical baseline**, not learned semantics), FAISS and exact extractive evidence.

## 2. Real learned embeddings and local LLM

Install and start Ollama separately. Pull a model pair appropriate to your hardware:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
$env:COPILOT_EMBEDDING = "ollama"
$env:COPILOT_EMBEDDING_MODEL = "nomic-embed-text"
$env:COPILOT_LLM = "ollama"
$env:COPILOT_LLM_MODEL = "llama3.2"
$env:COPILOT_DATA = "data/ollama"
engineering-copilot index
engineering-copilot ask "How can I diagnose a Kafka consumer group that's falling behind?"
engineering-copilot evaluate --output eval/results-ollama.json
engineering-copilot serve
```

On Bash use export NAME="value" instead. Keep settings consistent across shells. Changed embedding model/digest or chunk setup requires reindexing. Model downloads, RAM and latency depend on hardware. The live Ollama path has not been executed here; its generation HTTP contract was tested with a mock.

The LLM receives authorized passages and is prompted to select exact relevant quotes in structured JSON, not free-form assertions. Each quotation is verified against its chunk. A real but irrelevant quote can still be chosen: exact quotation is not semantic entailment.

## 3. Architecture

```mermaid
flowchart TD
    A[PDF / Markdown / HTML / text] --> B[LangChain Documents]
    B --> C[Fixed / recursive / semantic chunks]
    C --> D[Cached embeddings]
    D --> E[FAISS snapshot + JSON metadata]
    Q[User question] --> G[Access groups + metadata filters]
    E --> G
    G --> H[Vector similarity + BM25]
    H --> I[RRF fusion + coverage reranking]
    I --> J[Context budget + grounded prompt]
    J --> K[Extractive baseline or Ollama]
    K --> L[Validate quotations and citations]
    L --> M[Cited answer or explicit abstention]
```

- **Documents:** PDF pages retain page numbers; Markdown, HTML and text preserve headings where available. Document ID is stable by relative source path; chunk ID binds section, page, offsets and content. Examples: kafka.html / Consumer lag; network.pdf / Page 2.
- **Chunking:** fixed character windows; recursive paragraph/sentence/word boundaries; semantic adjacent-sentence cosine similarity with topic breaks bounded by chunk size. The benchmark tests 180/30 and 700/100 characters/overlap. Hash-provider semantic chunking is lexical similarity segmentation only.
- **Embeddings:** model output length defines vector dimension. The hashing baseline uses 1,024 dimensions; Ollama dimensions vary by model. Unit-normalized vector inner product equals cosine similarity, with cosine distance = 1 minus similarity. Shared lexical features link "Kafka consumer lag" and "Kafka consumer offsets"; learned embeddings can link "consumer falling behind" with lag without exact word overlap.
- **Retrieval:** FAISS exact inner-product nearest neighbors, BM25 rare keyword scoring, reciprocal rank fusion, then coverage-based reranking. Exact identifiers benefit from keywords, while learned vectors can help paraphrases.
- **Generation:** context budget, structured extraction, exact quotation verification, explicit abstention. Context budget uses conservative UTF-8 byte-length proxy (not tokenizer). Actual Ollama token counts are captured when returned.
- **Security:** document access and metadata filtering happen before retrieval. All chunks returned from retrieval and presented to the generator are authorized for the requested groups.

## 4. Repository structure

```text
corpus/                         Fictional documents in four formats
permissions.json                Explicit document ACLs
eval/questions.json             64 questions with expected source passages
eval/results.json               Measured default results and individual answers
eval/benchmark.json             Measured chunk/retrieval comparison
eval/persistence-check.json      Persistence verification receipt
scripts/benchmark.py             Reproducible benchmarks
src/engineering_copilot/
  settings.py
  loaders.py
  chunking.py
  embeddings.py
  store.py
  retrieval.py
  prompts.py
  generation.py
  service.py
  evaluation.py
  api.py
  cli.py
  web.html
tests/test_pipeline.py
.github/workflows/ci.yml
pyproject.toml
requirements-tested.txt
README.md
```

## 5. Index operations and permissions

Put authorized documents in corpus/ and declare permissions.json entries with slash-separated relative filenames. ["public"] allows anyone, ["sre"] requires SRE membership, missing entries deny everyone. Re-run index after adding, changing, deleting, or changing permissions. Byte fingerprints detect changes, unchanged chunks reuse their vectors, and deleted chunks disappear from the active index. A repeated unchanged run reuses the same snapshot. Use index --force to rebuild.

Snapshots use an integrity checksum, native FAISS binary, JSON metadata, and atomic CURRENT pointer. Only load trusted local indexes; do not accept arbitrary FAISS binaries. SQLite caches embeddings by provider/model identity and text hash.

The server assigns access groups from bearer tokens, not request JSON. Local CLI --group is a trusted filesystem-owner capability, not remote authentication.

```powershell
$env:COPILOT_API_TOKENS = '{"replace-with-long-random-token":["sre"]}'
engineering-copilot serve
```

Set the token in the UI or Authorization header. Never commit tokens. Access changes become effective on successful reindex. Old snapshots and cached vectors remain on disk: logical deletion is not physical erasure. Stop readers/writers before manually cleaning obsolete snapshots and cache. Protect data/ with OS access controls; use a single index writer. The app reads the active snapshot on each request. The prototype is not production-hardened; it lacks real SSO, TLS termination, rate limits, audit logs, encryption at rest, secure erasure and tenant isolation.

## 6. CLI/API examples

```powershell
engineering-copilot ask "How long is Kafka audit-events retention?" --source kafka.html --mode hybrid --top-k 5
engineering-copilot ask "What is the internal ledger recovery time objective?"
engineering-copilot ask "What is the internal ledger recovery time objective?" --group sre
engineering-copilot evaluate --output eval/results.json
python scripts/benchmark.py
pytest -q
```

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/ask -ContentType 'application/json' -Body '{"question":"What should I inspect for a load balancer returning HTTP 502?","mode":"hybrid","top_k":5}'
```

API returns answer, abstained, citations with exact quote/source/section/page/document/chunk IDs, authorized retrieved metadata, latency, token accounting, and snapshot generation.

| Setting | Default |
|---|---|
| COPILOT_CORPUS / COPILOT_DATA / COPILOT_ACL | corpus / data / permissions.json |
| COPILOT_EMBEDDING | hash (or ollama) |
| COPILOT_EMBEDDING_MODEL | nomic-embed-text |
| COPILOT_LLM | extractive (or ollama) |
| COPILOT_LLM_MODEL | llama3.2 |
| COPILOT_OLLAMA_URL | http://localhost:11434 |
| COPILOT_STRATEGY | recursive (or fixed, semantic) |
| COPILOT_CHUNK_SIZE / COPILOT_OVERLAP | 700 / 100 characters |
| COPILOT_TOP_K / COPILOT_CANDIDATE_K | 5 / 20 |
| COPILOT_MIN_COVERAGE | 0.55 |
| COPILOT_CONTEXT_BUDGET | 2200 byte proxy |
| COPILOT_LLM_CONTEXT / COPILOT_MAX_OUTPUT | 4096 / 400 model tokens |
| COPILOT_API_TOKENS | {} |

## 7. Evaluation and measured limitations

64 questions: 48 answerable (8 paraphrases), 16 unanswerable (including 4 unauthorized and 4 near-domain missing details). Gold labels specify source, section, page and evidence. This synthetic development set is not an independent holdout; the abstention heuristic was adjusted after observing near-domain failures.

Metric definitions:

- Recall@k: fraction of expected passages retrieved within k, verifies both source location and full expected normalized evidence, answerable cases only.
- Citation correctness: fraction of emitted citations matching labeled passage and quote.
- Extractive groundedness: exact quotes verified in persisted chunks and rendered answer; not a semantic entailment score.
- Answerable accuracy: fraction of answerable cases with a correct citation; abstention counts as a miss.
- Unanswerable abstention rate: fraction of unsupported cases correctly abstained.
- Mean/p95 latency: query embedding, retrieval and generation elapsed locally, excluding service startup, snapshot loading and API network overhead.
- Token usage: byte-length proxy for input/output; actual Ollama counts when returned. No true model tokens in offline generation.

Run python scripts/benchmark.py to compare three chunk strategies across two size/overlap configurations, three retrieval modes and top-k values 1, 3, and 5. Temporary indexes do not overwrite your working index.

The corpus is small; identical recall across chunk strategies does not imply they perform equally on real documents. Next steps: held-out engineer-labeled questions, live Ollama embeddings/generation, approved real runbooks, OCR for scanned PDFs, better parsing for complex layouts, cross-encoder reranking, multi-hop answers, proper model tokenizer, production SSO and load tests.