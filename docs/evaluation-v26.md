# VeriRAG V2.6 authentic multilingual evaluation

## Baseline and corpus

The evaluation runs V2.5 commit `d2ef7eb` at its existing 0.90 NLI threshold. No production code, V2.4 or V2.5 artifacts, or historic benchmark labels changed. All 187 regression tests passed, including the checks for 25 preserved hard negatives. [Regression log](../results/v26-regression.txt)

The [source manifest](../data/benchmarks/v26-manifest.json) records 27 publisher documents and document snapshots from six domains. Sources include university curricula, corporate reports and announcements, technical documentation, peer-reviewed research, public administrative material, and organizational policies. English, Vietnamese, and bilingual publisher text remain in the corpus. One administrative entry is the official decision register record, rather than the bulk text of the decree. Corporate and university PDFs use selected source pages identified in the manifest. HTML pages use extracted main-content passages. The first 64 extracted passages per source form the retrieval corpus. These are authentic-document excerpts and exclude most full-document layouts, lengthy annexes, images and scanned material. [Source URL inventory](../data/benchmarks/v26-sources.tsv)

Original source bytes are cached locally and excluded from distribution. The manifest binds each source download and extracted passage sequence by SHA-256. The [frozen test](../data/benchmarks/v26-test.json) binds the manifest and preserves publisher version, passage ID, section, original PDF page where applicable, and passage hash for each gold citation. Sources are indexed using the standard text ingestion and chunking path. Ranked chunk IDs map back to their originating passages. A source that changes on the public web must be recovered from a matching archived snapshot before reproducing these results.

The 27 snapshots contributed 1,378 indexed passages, producing 1,393 chunks. Twenty-one sources were eligible for frozen test retrieval after excluding six development sources. [Model revisions, dependencies and index configuration](../results/v26-configuration.json)

## Benchmark and protocol

The [development benchmark](../data/benchmarks/v26-dev.json) contains 30 questions across 10 information needs. The test contains 120 questions across 40 information needs. Each need has English, Vietnamese and code-switched wording in the same split. No related development source group contributes a test label or enters the eligible retrieval set. The labels were authored by a single bilingual curator before inference. There was no independent review. Translations within an information need are correlated. The test checksum was frozen before evaluation. [Checksum](../data/benchmarks/v26-test.sha256)

Gold answers specify required factual claims and their supporting passages. Test categories cover single facts, numerical comparisons and constraints, conditions, multi-fact and cross-document questions, a discrepancy between FPT publications, and unanswerable questions. The FPT case asks how two primary announcements differ on FY2024 profit before tax. It does not assign a cause to the VND 1 billion difference. [FPT results announcement](https://fpt.com/vi/tin-tuc/2024-lan-dau-cong-bo-chien-luoc-ai-ban-xe-so-xanh-fpt-tang-truong-loi-nhuan-tren-20-phan-tram) · [FPT AGM announcement](https://fpt.com/vi/tin-tuc/fpt-dat-muc-tieu-tang-truong-20-phan-tram-doanh-thu-va-21-phan-tram-lntt-nam-2025)

The 120 questions include 30 single-fact, 27 multi-fact, 21 numerical, 18 cross-document, 15 conditional, six unanswerable and three discrepancy questions. The nine language cells contain 9–16 questions each. Several cells contain English–Vietnamese bilingual publisher material with monolingual passages. Here “mixed document” refers to the source as a whole.

Retrieval uses the first ten returned chunks, deduplicated by source passage. Recall is the fraction of each question's gold passages retrieved, averaged over answerable questions. Evidence completeness requires retrieving every gold passage for a question with multiple passages. MRR uses the first relevant passage in the returned ten; unanswerable cases are excluded from rank scores. For cross-document questions the language-pair column uses the designated primary evidence language, and individual passages retain their original document classifications. Plain queries are used across all four modes. Latency includes the normal per-query runtime and is host-specific. The rerank depth is inherited from the baseline.

Verifier ablations use frozen source-linked gold claims and additional labeled paraphrases and negatives. Disabling multilingual normalization here removes bilingual lexical subject mapping and canonical recovery. The existing multilingual NLI model remains available in that condition. Disabling numerical constraints preserves exact-number comparison. The other variants disable one recovery path or the NLI model. Gold claims authored in English skew the claim mix, and claim-level verifier results cannot stand in for end-to-end answer quality.

## Offline results

All four retrieval modes completed all 120 questions without execution errors. The ranking denominator is 114 answerable questions. The evidence-completeness denominator is 39 questions with multiple gold passages.

| Retrieval mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@5 | All passages @5 | Median / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 20.2% | 41.7% | 50.9% | 0.349 | 0.334 | 3/39 | 0.79 / 2.13 s |
| Dense | 38.2% | 68.4% | 76.3% | 0.585 | 0.574 | 10/39 | 1.03 / 1.67 s |
| Hybrid RRF | 30.7% | 55.3% | 74.6% | 0.495 | 0.459 | 6/39 | 1.64 / 2.93 s |
| Hybrid with reranker | 46.1% | 55.3% | 55.3% | 0.591 | 0.540 | 6/39 | 12.53 / 21.31 s |

The configured rerank depth of five limits the list to five candidates, explaining why Recall@10 equals Recall@5. It improved early ranking over hybrid RRF. Dense led on Recall@5, Recall@10, NDCG@5 and multi-passage completeness at five. A paired group bootstrap over 38 answerable information needs gives a 95% interval of 56.1–79.8% for dense Recall@5 and 4.4–21.9 percentage points for its gain over hybrid RRF. These intervals describe this fixture. Information needs sharing source material may remain correlated.

BM25's English→Vietnamese Recall@5 was 3.6%, versus 67.9% for dense retrieval. Vietnamese→English was 0% for BM25 and 56.2% for dense. Across the 18 cross-document queries, dense retrieved every gold passage within five ranks on zero cases, and each other mode did so on one. Dense remains the provisional default for this configuration, with separate evaluation required for cases that depend on multiple sources. Retrieval returned candidates for unanswerable questions, so ranking alone cannot establish unanswerable detection.

[Case-level retrieval and subgroup tables](../results/v26-retrieval.json) · [Metrics CSV](../results/v26-metrics.csv) · [Paired intervals](../results/v26-recall-intervals.json) · [Comparison chart](../results/v26-comparison.png) · [Case-level failure analysis](../results/v26-failures.json)

### Verification ablations

| Configuration | Accuracy | Macro F1 | Faithful claims supported | False supports |
| --- | ---: | ---: | ---: | ---: |
| Full verifier | 55.7% | 0.402 | 32/60 | 0/10 |
| Without NLI | 10.0% | 0.048 | 1/60 | 0/10 |
| Without multilingual normalization | 55.7% | 0.402 | 32/60 | 0/10 |
| Without numerical constraints | 55.7% | 0.402 | 32/60 | 0/10 |
| Without quantity recovery | 55.7% | 0.402 | 32/60 | 0/10 |
| Without temporal recovery | 55.7% | 0.402 | 32/60 | 0/10 |
| Without sentence-level recovery | 55.7% | 0.402 | 32/60 | 0/10 |

The full verifier achieved 100% observed support precision, 53.3% support recall, and 69.6% support F1. The labeled non-support sample contains only ten cases. Zero observed false supports on that sample leaves substantial uncertainty. NLI accounts for the measurable support gain in this corpus, which is dominated by authentic prose and paraphrased facts. The unchanged results for the other ablations show no detectable incremental effect with these particular labels. [Per-case verdicts and confusion matrices](../results/v26-ablation.json)

### Verifier failures

- FPT's two announcements publish 11,071 and 11,070 billion VND of FY2024 pre-tax profit. The verifier returned insufficient evidence because scoped measurement normalization failed. It did not flag the documented discrepancy.
- The English version of Vinamilk's annual report supports the Vietnamese paraphrase of its VND 5,664 billion net export revenue. The verifier returned insufficient evidence at quantitative scope alignment. The USD alteration was rejected as contradicted. The frozen label was insufficient because the cited source establishes a different currency.
- The Vietnamese government register identifies the date of Decision 749 as 3 June 2020. The English date paraphrase and the changed-year claim both returned insufficient evidence. The frozen labels called for support and contradiction respectively.
- The English paraphrase of DNTU's 122-credit requirement reached NLI and remained insufficient. The source is a bilingual curriculum table. Original source identity, page and passage are recorded for each failure.

In retrieval case `test-16-en`, dense retrieval found the Hong Duc language requirement first, while the DNTU 122-credit passage fell outside the top five. The result contains related DNTU passages, so a document-level hit would hide this gap. In `test-50-en`, dense retrieved both FPT announcements within four passage ranks, while the independently evaluated discrepancy claim still did not receive a conflict verdict. These cases separate passage retrieval from verifier behavior.

## Live answering

The authorized run attempted all 120 frozen cases and yielded 119 auditable cases, including six unanswerable questions. The code-switched Wikimedia synthesis case `test-46-mixed` produced no usable initial draft. Its provider request returned HTTP 200, and the application reported that the provider was unavailable. The trace did not preserve the precise output failure. No retry was sent. The failure is excluded from paired percentages and counts as a non-success in full-suite coverage.

The three conditions use the same initial draft, with a single correction allowed in the third condition. One bilingual reviewer judged gold fact coverage and original cited passages without using the gate status as the reference label. The rubric credits passages contributing to a jointly sufficient citation set, and marks unresolved judgments separately. Any unsupported or uncertain emitted claim or citation prevents full strict credit. The review is single-rater, with no independent second review. [Live traces](../results/v26-live.json) · [Manual judgments](../results/v26-live-labels.json) · [Per-case metrics](../results/v26-live-audit.json)

| Metric | Standard RAG | Verified initial | Verified + correction |
| --- | ---: | ---: | ---: |
| Strictly correct, answerable cases | 61/113 (54.0%) | 28/113 (24.8%) | 33/113 (29.2%) |
| Average gold-fact completeness | 75.7% | 33.2% | 40.3% |
| Average citation completeness | 72.6% | 29.6% | 35.8% |
| Citation support precision | 77.8% | 90.6% | 89.1% |
| Unsupported emitted claims | 11/170 (6.5%) | 7/77 (9.1%) | 12/126 (9.5%) |
| Uncertain emitted claims | 9 | 2 | 6 |
| False abstention | 15/113 (13.3%) | 61/113 (54.0%) | 51/113 (45.1%) |
| Unanswerable detection | 5/6 | 6/6 | 6/6 |
| Strictly correct FPT discrepancy answers | 2/3 | 0/3 | 0/3 |

Verification accepted 72 of 150 independently supported initial-draft claims among 161 decisive judgments. Its acceptance precision, recall and F1 were 96%, 48%, and 64%. That comparison uses the draft's original citation set. Output citation precision and unsupported rates use the citations that survived the gate. Some accepted claims lost the passage that supported them. Correction added six strict successes and removed one, for a net gain of five. Its strict correctness gap versus standard RAG was 24.8 percentage points, with a paired 95% group-bootstrap interval of roughly 9.9 to 39.5 points lower. The interval reflects question-group variability and excludes uncertainty from single-rater judgment. [Comparison chart](../results/v26-live-comparison.png) · [Paired live intervals](../results/v26-live-intervals.json)

**Assisted review.** The pipeline separately surfaced 128 unresolved claims across 66 cases. The audit found 109 supported by their review sources, 11 unsupported and eight uncertain. These claims did not contribute to verified-answer metrics. The presence of unsupported claims makes human review necessary.

**Representative failures.** DNTU's 122-credit question was answered with Hong Duc's 128-credit figure. NLI accepted that wrong-entity answer in one initial draft and accepted it again in an English correction. All three first-semester credit split paraphrases contained the correct 16 compulsory and three elective credits, yet were rejected. Standard RAG answered the FPT discrepancy correctly in English and Vietnamese. Neither verified condition flagged a conflict in any of its three variants. On an unanswerable prompt, a draft substituted a cement product name for the unavailable batch number. Verification withheld it.

### Live latency and API usage

Full verified answering measured **7.36 s median and 22.13 s P95** across 119 completed pipelines. Median/P95 stage timings were 1.31/2.54 s for retrieval, 3.24/7.22 s for generation, and 2.97/14.17 s for verification. Correction time overlaps other stages. Standard RAG and verified initial were projections of the shared run, so separate end-to-end timings are unavailable.

The previously tested `gpt-4.1-mini-2025-04-14` snapshot passed the availability probe and served every request. The run used 211 attempts with no retries, including one probe, 120 initial drafts and 90 corrections. All returned HTTP 200. OpenAI reported 409,415 input and 22,404 output tokens, with zero cached input. The estimated total was **$0.1996124** at published rates. The provider bill was unavailable. All four authorized ceilings were respected. [Request and token ledger](../results/v26-request-ledger.json) · [OpenAI model and pricing](https://developers.openai.com/api/docs/models/gpt-4.1-mini)

**Release assessment.** Keep dense retrieval as the provisional default. The measured loss in completeness, the false abstentions, the wrong-entity acceptance and the missed source discrepancy block general release of verified answering on authentic documents. Prioritize entity and citation-scope alignment and evidence coverage across documents. Measure improvements on new independently adjudicated cases.

## Reproduction

Use `python -m scripts.fetch_v26` with Python, Beautiful Soup and PyMuPDF to acquire source bytes and reproduce the local extraction. Preserve the frozen benchmark and manifest. Run `python -m scripts.evaluate_v26` in the application environment with the cached local embedding, reranker and NLI models. Run `python -m scripts.report_v26` with Matplotlib to export comparison artifacts. The freeze utility creates the initial corpus and fixture binding and refuses to overwrite an existing test checksum.

This workspace also has a local SQLite backup of the indexed corpus. The runner's optional `--reuse-index` verifies it against the frozen corpus and configured embedding model before use. The backup contains source text and stays in the ignored results directory.

Regenerate the saved live audit and chart with `python -m scripts.audit_v26 --chart`. The live runner requires a separately authorized invocation for any new experiment and refuses to overwrite a ledger with prior attempts.
