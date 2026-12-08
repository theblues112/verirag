# VeriRAG V2.1

VeriRAG searches user-selected document collections in English, Vietnamese and mixed-language queries. It verifies generated claims against versioned source passages before rendering an answer.

## Run locally

Use Python 3.11 and start from the repository root.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [VeriRAG](http://127.0.0.1:8000) or [API documentation](http://127.0.0.1:8000/docs). In Knowledge Base, create a collection and upload a text-based PDF, DOCX, UTF-8 TXT or Markdown file. The file limit is 10 MiB. PDF pages with no extractable text are listed as warnings. Source navigation shows original text and format-specific locations. DOCX citations use block, paragraph or table row and cell numbers.

The default mock provider is extractive and intended for tests and demos. Set `VERIRAG_PROVIDER=openai` and `OPENAI_API_KEY` for live generation. The provider receives the question and selected passages when you ask a question. Translation expansion sends the query to the provider and falls back to the original if translation fails. Store credentials in your local environment. This single-user application is intended for localhost. Public deployment requires per-user authorization and quotas.

## OpenAI setup and evaluation

Keep `OPENAI_API_KEY` in the ignored `.env` file or your OS environment. Check with `git check-ignore .env`. Set `VERIRAG_LLM_MODEL` to a model enabled for the account. The example model ID is a starting point for configuration. Live answers require the independent multilingual NLI model. `GET /health` reports the selected provider and readiness.

V2.1 uses strict JSON Schema by default. For accounts using a model that supports JSON mode only, explicitly set `VERIRAG_LLM_SCHEMA=json`; local schema and citation validation still apply. The application allows one schema repair, one verifier-driven correction, and at most four logical provider calls per request. `VERIRAG_LLM_MAX_RETRIES` separately bounds transient transport retries. Live evaluation disables transport retries to enforce its exact run cap. The response includes measured provider token usage and timing for translation, generation, verification, and correction.

```powershell
python -m scripts.evaluate_v21 --output results/v21-offline.json
# Use the following commands only after authorizing the external call cap.
python -m scripts.evaluate_v21 --live --suite credential --max-calls 1 --output results/v21-credential.json
python -m scripts.evaluate_v21 --live --suite smoke --mode dense --max-calls <authorized-cap> --output results/v21-smoke.json
python -m scripts.evaluate_v21 --live --suite benchmark --mode dense --max-calls <authorized-cap>
```

The live benchmark runs the smoke checks before the held-out comparison. It pairs mock and live generation on the same evidence, records the initial live draft for the verification comparison, and measures sparse translation expansion separately. External calls in the benchmark use the checked-in fixtures. Literal answer match is a lexical proxy. Semantic answers and citation adequacy require independent review. To estimate cost, supply `--price-schedule` with a verified JSON schedule containing `as_of`, `source`, and `models` keyed by exact returned model ID. Each model entry uses USD per million tokens for `input`, `cached_input`, and `output`. Missing price or usage data leaves the estimate unavailable.

| Implementation area | Files |
| --- | --- |
| Structured generation, translation, request budgets, retries, usage | `src/generation/__init__.py`, `src/schemas.py` |
| Verification gate, correction, source revision check | `src/pipeline.py`, `src/storage.py` |
| Original query and translation timing | `src/retrieval/ranking.py` |
| Provider readiness and answer trace | `api/main.py`, `frontend/` |
| Regression and opt-in evaluation | `tests/test_llm_v21.py`, `scripts/evaluate_v21.py` |

BGE-M3, BGE-reranker-v2-m3 and mDeBERTa NLI are the default checkpoints. The example environment pins revisions. CPU startup may take a few minutes. Set `VERIRAG_CPU_INT8=1` to use dynamic 8-bit linear layers before building a collection, and use the same precision setting to read its dense index. Set `VERIRAG_LOAD_MODELS=0` for sparse retrieval and deterministic verification. Reindex after changing the embedding model or precision. Corpus data and SQLite files live under ignored `data/local/` by default. `VERIRAG_DATABASE` overrides the path.

## Architecture and V1 migration

V2.2 adds conservative multilingual normalization for scoped numerical claims. See the [verification design and offline replay](docs/verification-v22.md).

V2.3 adds interval entailment for numerical bounds and selected narrative quantities. See the [constraint rules and offline validation](docs/verification-v23.md).

The audited baseline was commit `c10313d`. All 18 original tests passed before migration. V1 already provided BM25, multilingual FAISS, RRF, reranking, typed generation, independent NLI, evaluation, and PDF navigation. Scope, schemas, ingestion, aliases, source lookup and factual rules depended on the academic corpus. Lifecycle, generic loaders and a cross-domain language-pair benchmark were absent.

| V2 requirement | Migration and validation |
| --- | --- |
| ING-01–03 | Add registry, structural blocks, source locators and a SQLite collection store. Publish document, mapping and FAISS changes in one transaction. Test all formats, deduplication, failed indexing, restart, deletion and reindex. |
| RET-01–03 | Reuse BM25, FAISS, multilingual model loading and RRF. Preserve original questions, filter documents before scoring, and separate optional expansion from the original-query baseline. Measure by query and evidence language. |
| VER-01–03 | Use a generic provider prompt, verify current citation membership, compare exact scoped quantities, and apply multilingual NLI to remaining assertions. Keep independent decisions, conflicts, abstention and one broader retrieval retry. |
| API and UI | Scope search, verification and source routes by collection. Add Knowledge Base management and source navigation across formats. |
| Evaluation and release | Keep curriculum corpus A under `examples/curriculum`, add frozen cross-domain development and held-out data, run the existing regressions and publish actual local reports. Tagging requires release review. |

Retrieval uses original EN, VI or mixed queries for dense search and reranking. Optional dictionary expansion reads a trusted local JSON term-to-translation map from `VERIRAG_DICTIONARY`. Translation and dictionary variants use normalized weighted RRF in the sparse branch. Source language is advisory. Source identifiers include the document version, so reindexing makes earlier citations stale.

The verifier compares explicit simple quantities with matching subject, scope and compatible units. Multi-premise inferences are handled conservatively. NLI is evidence-relative. V2 defaults to a threshold of 0.90 after a ten-case multilingual development check. Configure it with `VERIRAG_V2_NLI_THRESHOLD`. Scoped structured and sentence-level comparisons can surface additional sources in the selected document set. More general semantic conflict discovery, complex policy and table structure, and OCR are areas for further work.

The VinUniversity curriculum remains the [V1 example and regression fixture](examples/curriculum/README.md). The V2 server starts with an empty database and has no academic corpus requirement.

## Evaluation

```powershell
python -m pytest -q
python -m scripts.calibrate_v2
python -m scripts.evaluate_v2 --sparse-only --fixture data/benchmarks/v2-development.json --output results/v2-development.json
python -m scripts.evaluate_v2 --fixture data/benchmarks/v2-heldout.json
```

The held-out set has 60 retrieval queries across nine language pairs and 20 information needs, plus separate unanswerable cases. Verification uses held-out source-linked claims with correct, wrong and absent citations. The development set has 20 different question groups. Fixture hashes are recorded in `data/benchmarks/v2-sha256.txt`. Reports record dataset and corpus hashes, rankings, model versions, language-pair and domain metrics, failure cases, and timed stages. Authored parallel queries provide offline weighted-expansion comparisons. The evaluation tab reads the measured local `results/v2.json` file.

Most data are synthetic. The held-out travel excerpt comes from Vietnamese Wikivoyage contributors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Original Vietnamese source](https://vi.wikivoyage.org/wiki/Hu%E1%BA%BF).

See the recorded run for the evaluated sample sizes. The benchmark measures cross-lingual retrieval and evidence-relative verification under controlled conditions. Broader real-world corpora and live provider evaluation are needed for release confidence.

### V2.4 experimental results

The [V2.4 evaluation](docs/evaluation-v24.md) records the frozen multilingual retrieval benchmark, paired generation experiment, and offline verification ablations. Dense retrieval returned the gold document first for all 60 answerable cases. In the live audit, verification and bounded correction yielded 46 complete, correct answers, with no unsupported claims among the 46 answers. The shared unverified draft achieved 58 complete, correct answers and emitted one unsupported claim and one ambiguous claim.

The full verifier classified all 103 offline diagnostic cases correctly. Disabling bilingual factual mapping introduced nine false rejections and one false support. Disabling constraint reasoning introduced 16 false rejections. All 132 regression tests passed. Live false abstention remains a release blocker.

### V2.5 verification recovery

V2.5 adds guarded recovery for multilingual factual paraphrases and uses dense retrieval by default in the tested configuration. All four retrieval modes remain selectable. Strict answering remains the default. Assisted review lists unresolved claims separately with sources for inspection. See the [offline replay and new evaluation cases](docs/evaluation-v25.md).

### V2.6 authentic multilingual evaluation

The [authentic document evaluation](docs/evaluation-v26.md) compares the V2.5 baseline on 120 frozen test questions over 27 public source documents and snapshots. Dense retrieval led at Recall@5 with 68.4% and found every required passage in 10 of 39 multi-passage queries. In the live audit, standard RAG answered 61 of 113 answerable cases strictly correctly, compared with 33 after verification and bounded correction. Citation support precision rose from 77.8% to 89.1%. False abstention, incomplete cross-document retrieval, and missed conflicts remain release blockers.

### V2.7 verification reliability

V2.7 rechecks changed citation sets, guards explicit entity and reporting-period alignment, and distinguishes evidence expansion from scoped regeneration. See the [V2.7 diagnosis and offline evaluation](docs/evaluation-v27.md).

### V2.8 evidence-first experiment

The Ask form can run an optional evidence-first architecture that validates extracted facts and original source spans before drafting and independently checking an answer. V2.7 remains the default. See the [experimental design and portfolio demonstration](docs/evaluation-v28.md).
