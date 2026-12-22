# Calibrion Data Lab: library design

> **December 2026: this design is frozen.** The repository is now organised around
> studies: a method enters the package when a study has used it (see `README.md` and
> `studies/README.md`). What is described below exists and is tested, but is not being
> extended, and its planned parts (embedding checks, the LLM jury, `build`, the cloud
> backend) are not scheduled. The package was renamed from `calibrion` to
> `calibrion-datalab` (import `calibrion_datalab`); the name `calibrion` is kept for the
> platform's client. Examples below still use the old import name.

Status: draft v0, September 2026. This was the working design for the open-source
package. It describes what exists, what was planned, and where the open/paid seam sits.

## 1. Naming

- PyPI package: **`calibrion-datalab`**, import name `calibrion_datalab` (until December
  2026: `calibrion`). Product name: Calibrion Data Lab. Repository: `calibrion-datalab`.

## 2. Modules, operations, components

| Module | Operation | Component | Returns |
|---|---|---|---|
| `quality` | `ds.quality(checks=None)` | `Check` | `Report` |
| `repair` | `ds.repair(report, fixes=None)` | `Fix` | `Dataset`, `RepairLog` |
| `adapt` | `ds.adapt(query, examples, k, threshold)` | `Selector` | `Dataset` |
| `build` (planned) | `build.generate(source, spec, n)` | `Generator` | `Dataset` |

Backends: `local` (open, default), `cloud` (paid, later). Every operation takes
`backend=` and never knows which one it got.

`adapt` rather than `calibrate` in code, because "calibration" already means probability
calibration in ML.

## 3. Big picture

```mermaid
flowchart LR
    subgraph inputs [Inputs]
        HF[(Hugging Face dataset)]
        JSONL[(JSONL / CSV / Parquet)]
        RAW[(Raw sources: exports, docs)]
    end

    HF --> DS
    JSONL --> DS
    RAW --> BUILD

    DS[Dataset]
    DS -->|quality| REP[Report]
    REP -->|repair| DS2[Dataset']
    DS -->|adapt| DS3[Subset]
    BUILD[build.generate] --> DS4[Dataset]
    DS4 -.->|gated by| REP

    DS2 --> OUT
    DS3 --> OUT
    DS4 --> OUT
    OUT[(JSONL / HF Hub / Fireworks / Baseten)]
```

Everything flows through one object, `Dataset`. Each operation takes a `Dataset`
and returns either a `Report` or a new `Dataset`. Datasets are immutable: repair
returns a new one plus a log of what changed, so nothing is silently rewritten.

The methods on `Dataset` are two-line delegates. All logic lives in the module:
`ds.quality()` calls `calibrion.quality.run(ds)`, and both spellings are public. The
modules can grow without `Dataset` growing, the same way `DataFrame.plot()` delegates
to pandas' plotting package.

## 4. Core objects

```mermaid
classDiagram
    class Dataset {
        +rows: list[Row]
        +schema: Schema
        +name: str
        +from_jsonl(path)
        +from_hf(repo, split)
        +from_list(rows)
        +to_jsonl(path)
        +to_hf()
        +filter(pred) Dataset
        +sample(n) Dataset
        +quality(checks, backend) Report
        +repair(report, fixes, backend) tuple
        +adapt(query, examples, selector, k) Dataset
    }
    class Schema {
        +kind: sft | preference | chat | text
        +prompt / response / chosen / rejected / messages / text
        +detect(row) Schema
        +content_fields() list
    }
    class Report {
        +findings: list[Finding]
        +summaries: list[CheckSummary]
        +flagged_ids(min_severity) set
        +by_check() dict
        +to_json() / save() / load()
        +to_markdown()
    }
    class Finding {
        +check: str
        +row_id: str
        +severity: Severity
        +message: str
        +score: float
        +details: dict
    }
    class RepairLog {
        +changes: list[Change]
        +to_json()
    }
    class Change {
        +row_id
        +fix
        +action: drop | update
        +before / after
    }
    Dataset --> Schema
    Dataset ..> Report : quality()
    Report --> Finding
    Dataset ..> RepairLog : repair()
    RepairLog --> Change
```

Design rules for these objects:

- **`Dataset` is an Arrow table** via the Hugging Face `datasets` library, whatever
  the source: local JSONL, CSV, Parquet, a Python list, a pandas DataFrame, or a Hub
  repo. Large files are memory-mapped, not loaded. `datasets` is the one required
  dependency. pandas is an adapter (`to_pandas`, `from_pandas`), not the store.
- **Every row has a stable `_id`** (its original position, as a string). Findings,
  fixes, and logs reference rows by id, never by position, so reports stay valid
  after filtering and across reloads of the same file.
- **`Schema` is detected once and overridable.** Checks ask the schema "which field is
  the response" instead of guessing column names themselves.
- **`Report` and `RepairLog` are plain JSON.** They are the objects the hosted
  registry will consume later, so they must round-trip through `to_json`/`load`
  with no Python-only state.

## 5. Component abstractions

All component types share one base, `Component` (`name`, `applies_to`, `default`,
`skip_reason`, `run`), and all of them live in `component.py` so the abstractions
are readable in one file. Each module owns one `Registry`; built-ins are added
explicitly in the module's `__init__`, third parties call `CHECKS.add(MyCheck)`.
`Generator` joins `component.py` when `build` starts.

```mermaid
classDiagram
    class Component {
        <<abstract>>
        +name: str
        +applies_to: set of schema kinds
        +default: bool
        +skip_reason(ds) str
        +run(...)
    }
    class Check {
        +run(ds) Iterable~Finding~
    }
    class Fix {
        +consumes: set of check names
        +run(ds, report) tuple~Dataset, changes~
    }
    class Selector {
        +run(ds) list~float~
    }
    class Generator {
        <<planned>>
        +run(source, spec, n) Iterable~Row~
    }
    class Registry {
        +add(*classes)
        +get(name) Component
        +resolve(names_or_instances) list
    }
    class Backend {
        <<protocol>>
        +name: str
        +run(component, *args) Any
    }
    Component <|-- Check
    Component <|-- Fix
    Component <|-- Selector
    Component <|-- Generator
    Registry o-- Component
    Backend ..> Component : runs
```

Why these shapes:

- **Checks run on the whole dataset, not row by row.** Duplicate detection, outliers,
  and jury calibration all need to see every row. A per-row interface would force
  each check to re-implement batching.
- **Fixes consume findings, not raw data.** A fix declares which checks it acts on.
  This keeps repair honest: it only touches rows a check has flagged, and the log
  says which check justified each change.
- **Selectors return scores, not booleans.** Thresholding and top-k are done once in
  the operation, so every selector gets both for free.
- **Skips are declared, not discovered.** `applies_to` says which schema kinds a
  component handles; the runner skips the rest with a reason in the report. When
  the first component needs an LLM or embeddings, a `requires` attribute joins it
  and `skip_reason` grows one branch.
- **The `Backend` protocol is one method, `run(component, *args)`.** `LocalBackend`
  calls `component.run(*args)`. `CloudBackend` (not yet written) will send the
  component name, its configuration, and the data to the Calibrion API and return
  the same types. Orchestration (which checks, building the `Report`) stays in the
  module; the backend only executes. A fifth module needs no backend change.

## 6. The four modules in detail

### 6.1 `quality`

`quality(ds, checks=None, backend=None) -> Report`

`run` resolves names to `Check` instances, asks each for a `skip_reason`, hands the
rest to the backend one at a time, and assembles the `Report` from the findings.

Three tiers of checks, in cost order. The default set is tier 1 plus whatever tier 2
and 3 the environment supports.

Tier 1, deterministic, no dependencies. Ship first.

| Check | Flags | Status |
|---|---|---|
| `empty_field` | a content field is empty or whitespace | implemented |
| `exact_duplicate` | identical content to an earlier row | implemented |
| `prompt_equals_response` | response copies the prompt | implemented |
| `length_outlier` | content length beyond a robust z-score | implemented |
| `truncated_response` | response ends mid-sentence or in an open code fence | implemented |
| `near_duplicate` | MinHash similarity above threshold | planned |
| `language_mismatch` | prompt and response in different languages | planned |
| `pii` | emails, phones, keys, addresses | planned |
| `format_breakage` | invalid JSON in a JSON field, unbalanced chat roles, missing assistant turn | planned |
| `preference_identical` | chosen equals rejected | planned |
| `refusal` | response is a refusal to a benign prompt | planned |

Tier 2, embedding-based, `pip install calibrion[embeddings]`.

| Check | Flags | Status |
|---|---|---|
| `embedding_outlier` | row far from every cluster | planned |
| `prompt_response_mismatch` | low prompt/response similarity relative to dataset | planned |
| `cluster_summary` | not a flag; a report section describing what is in the data | planned |

Tier 3, LLM jury, `pip install calibrion[llm]`, user's own keys.

| Check | Flags | Status |
|---|---|---|
| `jury` | correctness, safety, helpfulness scores from N judges plus agreement | planned |
| `preference_validity` | jury believes rejected is better than chosen | planned |

The jury check is where the ongoing jury-agreement research lands. Its findings carry
per-judge scores and an agreement value so disagreement itself is a signal. Planned
constructor: `Jury(judges=[...], sample=500, threshold=0.5, min_agreement=0.6)`.

The report renders to markdown and JSON now, HTML later. The HTML report is the
shareable artefact and the main growth lever, so it gets real design attention once
the checks are in.

### 6.2 `repair`

`repair(ds, report, fixes=None, backend=None) -> (Dataset, RepairLog)`

| Fix | Acts on | Action | Status |
|---|---|---|---|
| `drop_flagged` | any check at or above a severity | drop row | implemented |
| `dedupe` | `exact_duplicate`, `near_duplicate` | drop later copies, keep first | implemented |
| `strip_whitespace` | `empty_field`, general | normalise whitespace | planned |
| `truncate_fix` | `truncated_response` | re-generate the ending with an LLM | planned |
| `rewrite_response` | jury findings | LLM rewrites the response against the rubric, keeps prompt | planned |
| `swap_preference` | `preference_validity` | swap chosen and rejected when the jury is confident | planned |
| `redact_pii` | `pii` | replace with placeholders | planned |

Every fix records a `Change` with before and after. The default is conservative:
drop is applied only for `ERROR` findings, and LLM rewrites are opt-in.

### 6.3 `adapt`

`adapt(ds, query=None, examples=None, selector=None, k=None, threshold=None) -> Dataset`

Selects the subset of a large dataset that matches a domain the user describes.

| Selector | Method | Status |
|---|---|---|
| `keyword` | term overlap with the query; baseline and fallback | implemented |
| `embedding` | cosine similarity to the query or to positive examples | planned |
| `classifier` | logistic regression on embeddings from a few labelled examples | planned |
| `llm` | jury judges in-domain versus out-of-domain on a sample, then trains `classifier` | planned |

The `llm` selector is the flagship: label a few hundred rows by jury, train the cheap
classifier, apply it to millions of rows. This is the "prune a huge HF dataset to
your needs" feature at a cost that scales with the sample, not the dataset.

### 6.4 `build`

`build.generate(source, spec, n, generator=None, gate=True) -> Dataset`

Turns raw material (a data export, a folder of docs, an existing dataset) into
training rows. It is a composition of the other three modules: generate, run
`quality`, run `repair`, return only what passes. This is the difference from the
free generators: output arrives with a quality report attached.

| Component | Role | Status |
|---|---|---|
| `Source.text_files` | folder of `.md`/`.txt` | planned |
| `Source.jsonl` | existing rows as seed material | planned |
| `Source.x_export`, `Source.slack_export` | platform exports | planned |
| `Generator.llm_sft` | prompt/response pairs grounded in a source chunk | planned |
| `Generator.llm_preference` | chosen/rejected pairs with jury-verified ordering | planned |
| `Generator.augment` | paraphrase or perturb an existing dataset | planned |

`build` is last in the build order because it inherits the other three modules.
Nothing of it is in the code yet; stubs that only raise were removed on purpose.

## 7. Cross-cutting

### 7.1 `llm`

Planned, arrives with the jury check. One small provider-agnostic client protocol:
`complete(prompt, system=None, **kw) -> str` and `batch(prompts)`, default
implementation over `litellm` so users bring any key. Checks and fixes depend on
the protocol, never on a provider SDK, which is what lets the cloud backend swap in
its own routing later. Concurrency lives in the client, not in each check.

### 7.2 `config`

Reads `~/.calibrion/config.toml` and `CALIBRION_*` environment variables. Today it
carries `backend` and reserves `api_key`, which nothing uses. This is the entire
footprint of the future `calibrion login`; nothing else in the package should
mention auth. LLM and embedding model settings join it with the components that
need them.

### 7.3 `cli`

`calibrion quality data.jsonl`, `calibrion repair data.jsonl --report r.json`,
`calibrion adapt data.jsonl --query "..."`. Thin wrappers over the operations so the
one-command demo works. Later `calibrion login` and `calibrion push` join here.

## 8. Open/paid seam

Nothing server-side lives in this repository: no users, sessions, database, or HTTP
API. Those belong to the cloud service, a separate deployment that the `CloudBackend`
talks to over HTTP. The existing Django backend in `calibrion-monorepo` (users,
organisations, permissions, invitations) is the natural home for it when the time
comes. The library's only preparation is the `Backend` protocol and plain-JSON
`Report`/`RepairLog` objects.

| Open (this repository) | Paid (later, not in this repository) |
|---|---|
| all checks, fixes, selectors, generators listed above | trained evaluator models served over HTTP |
| local backend | cloud backend: same operations on Calibrion compute |
| JSON and markdown reports | hosted registry: versions, diffs, scheduled re-audits |
| `config.py` reserving the key | `calibrion login`, plan gating (server side only) |
| opt-in anonymous findings telemetry (planned) | the corpus that telemetry builds, and the models trained on it |

Rule: anything one person runs on one dataset on a laptop is open. Anything that
needs Calibrion's models, compute, or a team is paid. The package never contains
plan checks.

## 9. Build order

1. Core objects, abstractions, local backend, tier 1 checks, drop and dedupe,
   keyword selector, markdown report, CLI. **This is what exists now, ~1000 lines.**
2. `embedding` selector and `embedding_outlier` check (first optional extra).
3. `llm` client, jury check, `preference_validity`, `rewrite_response`.
4. HTML report. First public dataset audits published with it.
5. `build`: `Generator` base, sources, `llm_sft` generator, gating.
6. Cloud backend and `login`, only once there is a cloud.

## 10. Non-goals for v0

- No server, no auth, no database.
- No training or fine-tuning inside the package. Export to Hugging Face, Fireworks,
  and Baseten formats is enough; the fine-tuning integrations are workshop content.
- No GUI. The HTML report is the only visual surface.
