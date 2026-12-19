# devrag

[![CI](https://github.com/piterramon33/devrag/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/devrag/actions/workflows/ci.yml)

A retrieval-augmented generation (RAG) system for engineering teams. It indexes the four
places where engineering knowledge actually lives and answers questions with citations down
to the file and line:

| Source | What devrag extracts |
| --- | --- |
| **Technical documentation** | Sections, with the heading path kept on every chunk |
| **Code repositories** | Functions, classes and methods with exact line ranges |
| **Architecture diagrams** | Components and the relations between them, as text |
| **Incident reports** | Service, severity, date, root cause and resolution |

It is built for three jobs: answering questions in context, getting new engineers
productive, and shortening troubleshooting by connecting an error to the incident, runbook
and code that explain it.

It runs on a laptop with no services and no API key: one SQLite file holds the index, and
answers are extractive (the best-matching passages) until you add a Claude or Gemini API
key, at which point answers are written by the model from the retrieved sources.

## Quickstart

Requires Python 3.11 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/piterramon33/devrag.git
cd devrag
uv sync
uv run devrag ingest examples/corpus
uv run devrag ask "How do I roll back a bad checkout deploy?"
```

With pip instead: `python -m venv .venv`, activate it, `pip install -e .`, then run
`devrag ...` without the `uv run` prefix.

`examples/corpus` is an invented online shop: three small services, runbooks, an ADR, four
diagrams and five incident reports. The answer comes back with its sources:

```text
[1] corpus:docs/runbook-checkout-latency.md#L35-L39 - Mitigation (docs)
    If a deploy preceded the alert, roll back first: `acmectl rollback checkout-api`. ...

[2] corpus:incidents/2026-03-14-checkout-timeouts.md#L25-L32 - Timeline (incident)
    13:58 Deploy of Checkout API v2.31.0, which moved the PayGate call inside the order transaction. ...
    Root cause: Version 2.31.0 called PayGate while holding a database connection. ...
    Resolution: Rolled back to v2.30.4 with `acmectl rollback checkout-api`. ...

(mode: extractive, confidence: high)
```

## The three workflows

### Ask

```bash
devrag ask "Why were customers charged twice?"
devrag ask "What does Checkout API depend on?" --type diagram
devrag search "retryWithBackoff" --type code        # passages only, no answer
```

Filters work on every command: `--type docs|code|incident|diagram`, `--source NAME`,
`--service NAME`, `--path-prefix PATH`. On `troubleshoot` and `onboard`, `--type` limits
the brief to those sections.

### Troubleshoot

Paste an error, a log excerpt or a stack trace. devrag pulls out the exception names, error
codes, files and functions, then searches incidents, runbooks, code and diagrams separately
so one noisy source cannot crowd out the others.

```bash
devrag troubleshoot --file trace.txt
some-command 2>&1 | devrag troubleshoot
```

```text
Closest past incident: INC-1042: Checkout timeouts from database connection pool exhaustion (sev1, 2026-03-14) [1]
  Root cause: Version 2.31.0 called PayGate while holding a database connection. ...
  Resolution: Rolled back to v2.30.4 with `acmectl rollback checkout-api`. ...
Runbooks and docs to check:
  [5] corpus:docs/runbook-checkout-latency.md#L13-L15 - Symptoms
      Checkout API logs show `PoolTimeoutError: timed out waiting for a database connection`.
Code to inspect:
  [8] corpus:services/checkout-api/app.py#L15-L36 - create_order
  [9] corpus:services/checkout-api/db.py#L11-L12 - PoolTimeoutError
Architecture context:
  [13] corpus:architecture/system-context.mmd#L1-L39 - Acme Shop system context > Checkout API
```

An incident is called the "closest past incident" only if it mentions the same exception or
error code (or, when the problem names none, shares a meaningful part of its vocabulary).
Otherwise devrag says no past incident closely matches rather than presenting the nearest
neighbour as an answer.

### Onboard

```bash
devrag onboard "Notification Worker"
devrag onboard                      # the whole codebase
```

Produces a brief with what to read first, how the service fits into the architecture (taken
from the diagrams), its key code, and the incidents it has been involved in. When the topic
matches a service name, code and incidents are scoped to that service.

## How it works

```mermaid
flowchart LR
    SRC[Folder or git URL] --> DISC[Discover files]
    DISC --> CLS{Classify}
    CLS --> DOCS[Docs parser]
    CLS --> CODE[Code parser]
    CLS --> INC[Incident parser]
    CLS --> DIA[Diagram parser]
    DOCS --> EMB[Embed chunks]
    CODE --> EMB
    INC --> EMB
    DIA --> EMB
    EMB --> DB[(SQLite: FTS5 + vectors)]
    Q[Question or error] --> KW[Keyword search]
    Q --> VEC[Vector search]
    DB --> KW
    DB --> VEC
    KW --> RRF[Rank fusion]
    VEC --> RRF
    RRF --> ANS[Answer with citations]
```

### Ingestion, by source type

**Documentation** (`.md`, `.mdx`, `.rst`, `.adoc`, `.txt`). Split at headings, never inside
a fenced code block. Each chunk is prefixed with its heading path
(`Checkout latency runbook > Mitigation`) so it makes sense on its own. Mermaid and
PlantUML blocks inside Markdown are also indexed as diagrams.

**Code**. Python is parsed with `ast`: every function, class and method becomes a chunk
with exact line numbers, its decorators and the first line of its docstring. A class longer
than 80 lines is split into a header chunk and one chunk per method. JavaScript, TypeScript,
Go, Rust, Java, Kotlin, C#, Scala, Swift, Ruby, PHP, C/C++, shell, SQL, Terraform and
Protobuf use declaration patterns to find symbol boundaries. Anything else (YAML, JSON,
Dockerfiles) is indexed in overlapping line windows. Imports and constants between symbols
are kept as module-level chunks, so nothing in a file is dropped.

**Architecture diagrams**. Embedding diagram source text answers nothing, so diagrams are
parsed into a graph and rendered as sentences:

```text
Architecture diagram: Acme Shop system context (Mermaid flowchart) - component: Kafka
Kafka is part of Data stores
Kafka depends on (calls or sends to): Inventory Service, Notification Worker
Kafka is used by (called from): Checkout API
Relations:
- Checkout API -> Kafka: publishes OrderPlaced
- Kafka -> Inventory Service: orders.placed
```

A flowchart, component or draw.io diagram gives one overview chunk plus one chunk per
component, so "what depends on X?" retrieves X's neighbourhood. A sequence diagram stays
one chunk of numbered steps, because its value is the order.

| Format | Supported |
| --- | --- |
| Mermaid | `flowchart`/`graph` (shapes, edge labels, chains, `&`, subgraphs), `sequenceDiagram`, `stateDiagram`, `erDiagram` |
| PlantUML | Component and deployment diagrams (aliases, packages, arrow direction), sequence diagrams |
| draw.io | `.drawio`, `.dio`, `.drawio.xml`: plain or compressed pages, containers, edge labels |
| Images | PNG, JPEG, WebP, GIF, only with `--caption-images` (Claude or Gemini describes the image; needs an API key) |

Other Mermaid diagram types (class, C4, gantt and so on) are indexed as raw text.

**Incident reports**. A file is treated as an incident when it lives under `incidents/`,
`postmortems/` or `rca/`, has `type: incident` in its front matter, or is named like
`INC-123`. Fields are read from YAML front matter, from `**Severity:** SEV1` style lines, or
from JSON/YAML exports. Section headings are mapped onto summary, impact, timeline, root
cause, resolution and action items ("Mitigation", "Fix" and "Recovery" all count as the
resolution). The root cause and resolution are stored with the incident, so any answer that
lands on an incident can say what caused it and what fixed it.

Ingestion is incremental: unchanged files are skipped by content hash, and files deleted
from a folder are removed from the index. `.gitignore` and `.devragignore` are respected,
symlinks are not followed, and binary files and files over 1 MB are skipped.

```bash
devrag ingest ./docs ./services                   # folders (each becomes a source)
devrag ingest https://github.com/org/repo.git     # shallow clone, commit SHA stored
devrag ingest ./wiki --source handbook --type docs
devrag stats
devrag remove handbook
```

### Retrieval

Each query runs a BM25 keyword search (SQLite FTS5, with identifiers split so that
`retryWithBackoff` matches "retry with backoff") and a cosine vector search, fused with
reciprocal rank fusion. Three more signals are added:

- A chunk that *defines* a symbol named in the query, or the diagram chunk for a component
  named in the query, gets an extra vote. The definition of `PoolTimeoutError` outranks the
  places that mention it. The query must write the name like code (`PoolTimeoutError`,
  `DB_POOL_SIZE`, `retry_with_backoff`): a plain word such as "search" does not vote for a
  method called `search`, and naming a class does not vote for every one of its methods.
- In hybrid search, a chunk that holds at least two of the query's rare words (words found
  in at most 3 chunks) gets up to one more vote, in proportion to how many it holds. Without
  it, rank fusion let the only chunk saying "fraud", "score" and "risk" fall to 5th, behind
  chunks that share just "service" and "orders": keyword rank 1 and rank 3 count almost the
  same, and the hashing embedder does not weigh rare words more. A single rare word earns
  nothing, because in a small corpus it is often an ordinary word ("happens", "many").
- A match found only by vectors must clear a similarity floor. Without it every question
  gets an "answer", including questions the index knows nothing about. (A question that
  shares even one meaningful word with the corpus still returns passages; the answer is
  then marked `confidence: low`.)

At most three chunks per file are returned, so one long document cannot fill the results.

### Embeddings

The default embedder is feature hashing over words, word pairs and character trigrams. It
is deterministic, needs no download and works offline, which is why a fresh clone can index
and search immediately. It captures shared vocabulary, including partial word overlap, but
not meaning: it will not connect "slow" to "latency" on its own. The keyword index and the
structure-aware chunking carry most of the retrieval quality.

For semantic matching, install the `semantic` extra from your clone
(`uv sync --extra semantic`, or `pip install -e ".[semantic]"`) and set
`DEVRAG_EMBEDDER=fastembed` (or `fastembed:<model-name>`). An index is tied to the embedder
that built it; devrag refuses to mix them and tells you to re-ingest.

The default model is `BAAI/bge-small-en-v1.5`, about 65 MB, downloaded on first use. On the
sample corpus it scores the same as the default embedder on the evaluation set and ranks
reworded questions better: "my purchase screen just spins forever before failing" finds
the checkout timeout incident first. Indexing is slower (under three minutes for the sample
corpus on a laptop CPU, against seconds).

It is not a guaranteed gain. On devrag's own repository (58 files, 492 chunks), with 18
questions whose answers are known, it found the right file first for 10 of them against 11
with the default embedder, and within the top five for 16 with either. Indexing took 394
seconds against 45. Questions whose words differ from the code's ("which folders are
skipped" for `IGNORED_DIRS`) were missed by both. Try it on your own corpus with
`devrag eval` before switching.

Neural models give even unrelated text a fairly high similarity, so the noise floor is set
per model. For `bge-small-en-v1.5` it was measured on the sample corpus: the best match for
21 on-topic questions scored 0.61 to 0.88, for 10 off-topic ones 0.47 to 0.55, and the floor
for a match found only by vectors is 0.58. Other models get no floor, so every question
returns its nearest passages; measure your own corpus before relying on one.

### Generated answers (Claude or Gemini)

Two providers are supported. Install the extra for the one you use and set its key:

```bash
# Claude
uv sync --extra llm          # or: pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...

# Gemini
uv sync --extra gemini       # or: pip install -e ".[gemini]"
export GEMINI_API_KEY=...

devrag ask "Why did checkout time out in March, and what stops it happening again?"
```

With credentials present, the retrieved passages and your question are sent to the model,
which is instructed to answer only from those sources, cite them by number, and say so when
they do not contain the answer. `--no-llm` forces an extractive answer for one command.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEVRAG_LLM` | `auto` | `auto` uses whichever provider has a key in the environment (Claude if both do); `claude` or `gemini` always tries that one; `off` never calls a model |
| `DEVRAG_MODEL` | provider default | `claude-opus-5-5` for Claude, `gemini-3.8-flash` for Gemini. Any current model ID of the chosen provider |
| `DEVRAG_EFFORT` | `medium` | Claude only: `low`, `medium`, `high`, `xhigh` or `max` |
| `DEVRAG_REFUSAL_FALLBACK` | `true` | Claude only: if a safety classifier declines a request, let the API re-run it on a fallback model instead of returning nothing |
| `DEVRAG_GEMINI_TIMEOUT` | `300` | Gemini only: seconds to wait for a response before giving up |

If the model call fails (bad key, rate limit, quota, network, no response in time), the
command still returns the extractive answer and prints the reason as a warning. An
overloaded or failing Gemini model (HTTP 500, 502 or 503), or a connection dropped before
any reply, is retried twice, after 2 and 8 seconds, first.

What leaves your machine: nothing, unless a provider is enabled. Then each `ask`,
`troubleshoot` or `onboard` call sends the retrieved passages (up to about 28,000
characters) and your question or error text to that provider's API (Anthropic or Google).
`--caption-images` sends the image files being captioned. Free API tiers can come with
different data-use terms from paid ones, including use of your prompts to improve the
provider's products; read the terms before sending private code or incident reports.

## HTTP API

```bash
devrag serve --port 8000        # interactive docs at http://127.0.0.1:8000/docs
```

| Route | Body |
| --- | --- |
| `GET /health`, `GET /stats` | |
| `POST /search` | `{"query": "...", "k": 8, "types": ["code"], "mode": "hybrid"}` |
| `POST /ask` | `{"question": "...", "service": "checkout-api"}` |
| `POST /troubleshoot` | `{"text": "<error or stack trace>"}` |
| `POST /onboard` | `{"topic": "Notification Worker"}` |
| `POST /ingest` | `{"path": "/srv/corpus/docs", "source": "docs"}` |

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long is stock reserved before it is released?"}'
```

Every response carries its citations (`path`, `start_line`, `end_line`, `section`).

Two restrictions are deliberate. Set `DEVRAG_API_KEY` to require a key (as
`Authorization: Bearer <key>` or `X-API-Key`) on every route except `/health`; without it
the API is open, so keep it bound to localhost or behind your own gateway. `POST /ingest`
reads the server's filesystem, so it is disabled until `DEVRAG_API_INGEST_ROOTS` lists the
folders it may read, and it never fetches git URLs.

### Docker

```bash
docker build -t devrag .
docker run --rm -v devrag-data:/data -v "$PWD/examples/corpus:/corpus:ro" devrag ingest /corpus
docker run --rm -p 127.0.0.1:8000:8000 -v devrag-data:/data devrag
```

The last command publishes the API on localhost only. To expose it beyond the machine,
set a key as well: `-e DEVRAG_API_KEY=<a long random value>`.

The image includes both answer providers. Pass the key through from your environment
(`-e NAME` with no value), so it is not written into the `docker run` command itself:

```bash
export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY
docker run --rm -p 127.0.0.1:8000:8000 -v devrag-data:/data -e GEMINI_API_KEY devrag
```

CI builds the image, ingests the sample corpus in it, answers a question with the CLI, and
serves the API from it (health check, a request rejected without the API key, a search).

## Use it as a library

```python
from pathlib import Path
from devrag.config import Settings
from devrag.engine import DevRag
from devrag.models import SearchFilters, SourceType

with DevRag(Settings(db_path=Path("index.db"))) as rag:
    rag.ingest("examples/corpus")
    answer = rag.ask("What publishes the OrderPlaced event?")
    print(answer.text)
    for citation in answer.citations:
        print(citation.n, citation.hit.citation)
    hits = rag.search("connection pool", filters=SearchFilters([SourceType.INCIDENT]))
```

## Measuring retrieval quality

Retrieval is the part of a RAG system that gets worse silently: a chunking change can drop
the right passage out of the top results without any error. `devrag eval` turns that into a
number.

```bash
devrag eval examples/eval.yaml --min-hit-rate 0.9
```

```yaml
- question: How do I roll back a bad checkout deploy?
  expect: [runbook-checkout-latency.md]   # any of these path fragments counts
  type: docs                              # optional filter
```

It reports hit@1, hit@k and mean reciprocal rank, and exits non-zero below the threshold so
it can gate CI. On the 16 questions in `examples/eval.yaml` the default configuration
scores hit@5 of 100% and hit@1 of 88%. That is a regression check on a small, friendly
corpus, not a benchmark: write an eval file for your own content before trusting it.

## Limitations

- **The default embedder is lexical.** See [Embeddings](#embeddings). The `fastembed`
  backend has been run by hand on the sample corpus and on devrag's own repository (where it
  did not beat the default); the automated tests use a stand-in for it, because they must
  run without downloading a model. Its noise floor was calibrated on the small corpus only.
- **The rare-word vote was tuned on the sample corpus (124 chunks).** "Rare" is a fixed count
  (at most 3 chunks), so on a large index it fires less often, and under a narrow filter
  more words count as rare. It was checked against the 16 eval questions and 14 other
  questions in all three modes, with no change in their results. A question with only one
  distinctive word ("which service handles fraud") gets no help from it and can still rank
  that word's only chunk below chunks that share common words.
- **The Claude and Gemini integrations are tested against stubs.** The requests the clients
  build and the way they handle refusals, truncation and errors are covered by tests; no
  automated test calls a live API. By hand, `ask` and `troubleshoot` have been run against
  the live Gemini API (`gemini-3.8-flash`, free tier, sample corpus) and returned cited
  answers, most recently with the request time limit in place: 35 and 65 seconds. One
  earlier run lost its connection and fell back to the extractive answer, which is why a
  dropped connection is now retried. Image captioning has been run live once, on a test
  PNG of a made-up architecture (7 components, 6 labelled arrows, a note): `gemini-3.8-flash`
  was overloaded at the time, and `gemini-3.7-flash` wrote a description in 129 seconds that
  named all 11 things checked. A follow-up `ask` hit the 300-second limit and fell back to
  the extractive answer, which did include the diagram. The Claude client has not been run
  against a live API.
- **Only Python gets a real parser.** Other languages use regular expressions, which miss
  unusual declaration styles and nested definitions. Such code is still indexed, in wider
  chunks.
- **Diagram parsing covers the common syntax,** not every feature of Mermaid or PlantUML.
  Lines it cannot parse are skipped, not guessed.
- **Vector search is an exact scan** held in memory. It is fast into the tens of thousands
  of chunks; a corpus of millions needs an approximate index, which this does not have.
- **One writer at a time.** The index is a single SQLite file: fine for a team, not a
  multi-tenant service. There are no per-user permissions; anyone who can query the API can
  read everything that was indexed.
- **English first, Spanish second.** Questions drop English and Spanish function words
  ("how", "the", "cómo", "el") before keyword search. On a Spanish project with 18
  questions this raised the right file to first place for 14 instead of 12, with no change
  on the English corpora. The answer prompt and the hashing embedder's stopwords are English
  only (the embedder's list was left alone so existing indexes stay valid). Other languages
  index and search (text is handled as Unicode), with less precise keyword ranking.

## Development

```bash
uv sync --extra llm --extra gemini
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

CI runs the tests on Python 3.11 to 3.13 on Linux and on Python 3.13 on Windows, checks
retrieval quality on the sample corpus, and builds and runs the Docker image.

```text
src/devrag/
  ingest/        discovery, docs, code, incidents, diagrams, git
  store.py       SQLite schema, keyword and vector search
  retrieval.py   hybrid search and rank fusion
  answer.py      extractive and LLM answers, citations
  modes.py       troubleshoot and onboard
  llm.py         Claude and Gemini clients, image captioner
  api.py, cli.py, engine.py
```

## License

[MIT](LICENSE)
