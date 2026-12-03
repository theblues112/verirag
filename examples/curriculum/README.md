# VeriRAG

VeriRAG is a Vietnamese–English research prototype for questions about VinUniversity's BSCS curriculum for cohort 2024–2028, academic year 2024–2025. It retrieves curriculum evidence and verifies individual claims before rendering an answer. Contact VinUniversity for official academic advice and clarification of conflicting records.

## Setup

Use Python 3.11. The application uses the 37-page VinUniversity BSCS Curriculum Framework, program 7480101, Decision 477/2024/QĐ-VUNI. Obtain an authorized local copy and place it at `data/raw/curriculum.pdf`. The PDF, extracted corpus, model indexes, and raw experiment outputs are excluded from Git. The source document is available from [VinUniversity](https://policy.vinuni.edu.vn/wp-content/uploads/2025/04/20240905_CurriculumFrameowork_BSCS_Cohort-5_AY24-25_vF.pdf).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
$env:HF_HOME = Join-Path (Get-Location) '.cache/huggingface'
python -m scripts.ingest --tokenizer BAAI/bge-m3
python -m scripts.index
python -m pytest -q
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [the local app](http://127.0.0.1:8000) or [the API docs](http://127.0.0.1:8000/docs). Model weights download on first use. Once cached, set `HF_HUB_OFFLINE=1` for offline startup. Set `VERIRAG_LOAD_MODELS=0` to use sparse retrieval and deterministic verification without loading the models. Check `/health` for component readiness.

On CPU, `VERIRAG_CPU_INT8=1` enables dynamic 8-bit linear layers for the multilingual embedding model and reranker. Set it before building the index and keep it consistent when serving or evaluating. Initial startup can take a few minutes while the models load. `VERIRAG_RERANK_DEPTH` controls how many fused candidates are rescored.

The default `mock` provider answers a narrow set of course credit and hour questions for offline testing. For general generation, set `VERIRAG_PROVIDER=openai`, set `OPENAI_API_KEY`, and choose `VERIRAG_LLM_MODEL` in your local environment. This sends the question and selected passages to the configured OpenAI model. Keep keys out of Git.

## Evidence and verification

Ingestion keeps raw page text and coordinates, builds course and credit rows, extracts scoped semester records, and preserves prerequisite wording and policy footnotes. Page 11 is a flowchart and is excluded from retrieval. The manifest records the PDF and output checksums. The structured corpus and fixed-window baseline are stored as JSONL. An optional tokenizer override is available for controlled experiments. Use the BGE tokenizer in the setup above to reproduce the token-based baseline.

Retrieval supports BM25, dense FAISS, reciprocal rank fusion, and fusion with multilingual reranking. Sparse retrieval uses a versioned Vietnamese alias dictionary. Dense retrieval and reranking use the original query. VeriCode's reusable sparse and fusion modules are included with their MIT license.

Verification checks citation IDs against their supplied context, compares supported structured claims against source observations, then evaluates residual claims with multilingual NLI. Contradictions and scope-compatible source conflicts appear in the verification trace. Course identities and numeric values can differ between the table and descriptions. The verifier preserves those differences and abstains when evidence is inadequate. Model scores are threshold signals, not calibrated probabilities of factual correctness.

| Route | What it returns |
| --- | --- |
| `GET /health` | Corpus, index, model, provider, and PDF readiness |
| `GET /documents` | Curriculum scope and source metadata |
| `POST /search` | Ranked evidence and per-stage timings for one retrieval mode |
| `POST /compare` | Rankings for all four modes |
| `POST /ask` | Answer, claim decisions, citations, and timings |
| `POST /verify` | Independent decision for a claim, with optional evidence IDs |
| `GET /documents/{id}/pages/{page}` | PNG of the validated local source page |
| `GET /evaluation/results` | Latest saved evaluation, including case results |

## Evaluation

The frozen benchmark contains 20 development and 30 held-out question groups, plus 74 claim–evidence cases. It includes English, Vietnamese, and mixed queries, conflicting records, wrong citations, wrong units, and unanswerable questions. The checked-in benchmark manifest records the source and label checksums.

```powershell
python -m scripts.evaluate --split dev --output results/dev.json
python -m scripts.evaluate --split test
```

Use `--sparse-only` for an offline run without dense, reranker, or NLI models. To inspect fixed-window retrieval, run `python -m scripts.index --variant baseline` then add `--compare-chunking` to evaluation. That comparison reports page-level overlap for both corpus variants. Regular retrieval metrics use individual evidence chunks. The evaluation saves rankings, per-case outcomes, draft comparisons, and warmed median and P95 timings. To re-create the frozen labels deliberately, run `python -m scripts.freeze_benchmark` against the ingested source and review any resulting diff.

The source corpus is primarily English. These experiments cover English, Vietnamese, and mixed queries retrieving English evidence.
