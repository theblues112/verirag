# VeriRAG V2.4 experimental evaluation

## Frozen baseline

The evaluation uses V2.3 commit `e430c5198c78e94baba717c158d0c1f988d2e267`. The frozen held-out fixture SHA-256 is `3b2cd50b27675e672812302f7b5a02029f5d9036144f666c469c13beec336011`. The [configuration](../results/v24-configuration.json) records the model revisions, dependencies, 0.90 NLI threshold and index manifest. The [regression report](../results/v24-regression.txt) records 132 passing tests with four dependency warnings. In the [preserved-case replay](../results/v24-preserved-replay.txt), both recorded bounded drafts passed, both repaired cross-language claims remained supported, and all 25 hard negatives stayed rejected. The evaluation introduced no runtime or fixture changes.

## Method

The held-out fixture contains 60 answerable cases spanning nine query–document language pairs and three unanswerable cases. Retrieval evaluates the first chunk from the gold document. Recall and ranking metrics exclude unanswerable cases, whose raw rankings are preserved. Hybrid reranking uses the configured depth of five, limiting its returned list even when ten results are requested. Translated BM25 is a supplemental experiment.

A runs the existing extractive mock pipeline. B projects the initial live draft as returned claims, C keeps only claims independently supported in that same draft, and D runs the bounded correction workflow. D supplies the single shared initial draft for B and C. The B and C charges are allocations from that shared run. Separate end-to-end latencies are unavailable. The raw draft preserves the original citation identifiers and verification traces.

## Retrieval results

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | NDCG@5 | Median / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 75.0% | 80.0% | 91.7% | 0.788 | 0.779 | 12 / 26 ms |
| Dense | 100% | 100% | 100% | 1.000 | 1.000 | 1,601 / 4,563 ms |
| Hybrid RRF | 81.7% | 96.7% | 100% | 0.876 | 0.895 | 1,879 / 5,062 ms |
| Hybrid with reranking | 96.7% | 96.7% | 96.7% | 0.967 | 0.967 | 4,633 / 8,437 ms |
| BM25 with live translation | 65.0% | 88.3% | 98.3% | 0.742 | 0.768 | 1,182 / 1,639 ms |

The table below shows Recall@1 by query → document language. The [retrieval JSON](../results/v24-retrieval.json) and [summary CSV](../results/v24-summary.csv) include Recall@5, Recall@10, MRR, NDCG@5, median and P95 for every pair.

| Pair | Queries | BM25 | Dense | Hybrid | Reranked |
| --- | ---: | ---: | ---: | ---: | ---: |
| English → English | 7 | 100% | 100% | 100% | 100% |
| English → Vietnamese | 7 | 0% | 100% | 0% | 85.7% |
| English → Mixed | 6 | 83.3% | 100% | 100% | 100% |
| Vietnamese → English | 7 | 28.6% | 100% | 57.1% | 100% |
| Vietnamese → Vietnamese | 7 | 100% | 100% | 100% | 100% |
| Vietnamese → Mixed | 6 | 83.3% | 100% | 83.3% | 83.3% |
| Mixed → English | 7 | 85.7% | 100% | 100% | 100% |
| Mixed → Vietnamese | 7 | 100% | 100% | 100% | 100% |
| Mixed → Mixed | 6 | 100% | 100% | 100% | 100% |

Each unanswerable question still returned ten candidates in the first three modes and five with reranking. The four answer conditions all abstained on those questions. The corpus is small and controlled, so perfect dense recall does not establish real-world recall.

Live expansion improved BM25 Recall@5 from 80.0% to 88.3% and reduced Recall@1 from 75.0% to 65.0%. It used the original query alone in `17-vi` and `19-vi` after the translation stage reported unavailability despite HTTP 200. Both fallback queries found the gold source first. `16-vi` produced a translated variant but still missed the relevant “Retention period của audit logs là 90 ngày” document in the first ten results.

## Generation results

All four conditions completed 63 cases and abstained on all three unanswerable questions. A bilingual review compared the outputs with their cited sources and questions, with ambiguous cases recorded separately. Each answerable question requests a single fact, so strictly correct answers also meet the completeness criterion. The audit has one reviewer, no inter-rater agreement measurement, and no blinding. [Per-claim audit](../results/v24-claim-audit.json)

| Condition | Strict complete and correct / 60 | Literal gold match | Unsupported / emitted | Ambiguous / emitted | False abstention | Abstention accuracy | Median / P95 | Estimated API cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Extractive mock | 21 | 35.0% | 0/21 | 0/21 | 65.0% | 38.1% | 2.35 / 6.27 s | $0 |
| B · Live draft | 58 | 66.7% | 1/60 | 1/60 | 0% | 100% | Unavailable | $0.0192936 shared |
| C · Live draft + verification | 41 | 50.0% | 0/41 | 0/41 | 31.7% | 69.8% | Unavailable | $0.0192936 shared |
| D · Live + verification + correction | 46 | 58.3% | 0/46 | 0/46 | 23.3% | 77.8% | 5.75 / 14.07 s | $0.0279284 |

Every emitted claim had one citation to the gold document. Strict citation support precision was 58/60 for B and 100% for A, C and D. All emitted claims carried citations, and supported answer-and-citation coverage over the 60 answerable cases was 21, 58, 41 and 46, respectively. The literal match metric often misses Vietnamese translations and equivalent wording.

C filtered 19 of 60 initial claims. The audit identified one clear unsupported duration, one ambiguous retention formulation and 17 faithful claims in those rejections. D used 23 additional correction requests, recovered five of the 19 answerable C abstentions and still abstained on 14 of 60 answerable cases. The observed unsupported-claim reduction is one claim in this sample. The false-abstention increase is larger and limits release readiness.

The offline verification suite combines held-out citation pairs and diagnostic cases. It includes the 25 previously recorded hard negatives, the two repaired cross-language cases and bounded constraints. The [ablation JSON](../results/v24-verification-ablation.json) includes the held-out-only split, full confusion matrices and per-claim outcomes.

## Offline verification results

| Variant | Accuracy | Macro precision | Macro recall | Macro F1 | False supports | False rejections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Citation integrity alone | 55.34% | 36.14% | 33.06% | 0.276 | 46 | 0 |
| Multilingual NLI alone | 71.84% | 43.04% | 52.24% | 0.448 | 11 | 13 |
| Deterministic rules and integrity | 100% | 100% | 100% | 1.000 | 0 | 0 |
| Without bilingual mapping | 88.35% | 70.37% | 52.25% | 0.567 | 1 | 9 |
| Without constraint reasoning | 84.47% | 94.87% | 89.19% | 0.902 | 0 | 16 |
| Complete verification | 100% | 100% | 100% | 1.000 | 0 | 0 |

The complete verifier classified 37 supported, three contradicted, 62 insufficient and one conflicting case correctly. The diagnostic mix favors patterns that the deterministic verifier already covers. The tie with the rules-only pipeline leaves NLI's incremental value on other prose unmeasured.

On the 60 frozen citation pairs alone, the complete verifier was correct on every case. This split contains only supported and insufficient labels. Its four-label macro F1 of 0.50 averages zeroes for the two absent labels.

## API usage and timings

The credential probe and every subsequent response used `gpt-4.1-mini-2025-04-14`. All 147 requests returned HTTP 200. The run completed within both limits with no retries. OpenAI reported 59,018 input tokens, zero cached input tokens and 6,621 output tokens. At $0.40 per million uncached input tokens, $0.10 per million cached input tokens and $1.60 per million output tokens, the total estimated API cost was **$0.0342008**. An invoice charge was unavailable. [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-4.1-mini)

| Request category | Attempts | API median / P95 | Estimated cost |
| --- | ---: | ---: | ---: |
| Credential probe | 1 | 2.905 / 2.905 s | $0.0000464 |
| Initial drafts and bounded correction | 86 | 1.497 / 2.234 s | $0.0279284 |
| Translation | 60 | 1.117 / 1.579 s | $0.0062260 |

### Diagnostic failure examples

- Case 61 changed “18 percent in the second quarter” to “19 phần trăm” for the same operating margin and quarter. Integrity alone accepted the citation, NLI returned `INSUFFICIENT`, and the full verifier returned `CONTRADICTED`.
- Case 62 cited the same second-quarter evidence for “Biên lợi nhuận hoạt động quý ba là 18 phần trăm.” NLI accepted the claim. The full verifier returned `INSUFFICIENT` because the quarter differed.
- Case 64 cited the same operating-margin evidence for “Biên lợi nhuận ròng quý hai là 18 phần trăm.” NLI accepted the claim and the full verifier returned `INSUFFICIENT` because net margin and operating margin are different attributes.
- Case 67 paired “Chi phí là 3 triệu EUR” with “Cost is USD 3 million.” Both the complete verifier and the gold label returned `INSUFFICIENT`. The NLI-only variant returned `CONTRADICTED`.
- Case 103 paired the Q2 2024 cost of USD 3 million with the applicable Vietnamese statement “Chi phí quý hai năm 2024 là 4 triệu USD.” The complete verifier returned `CONFLICTING`. Removing bilingual mapping produced `SUPPORTED`.

### Live failure examples

- `01-mixed` correctly restated “Operating margin is 18 percent in 2025” as “Operating margin của năm 2025 là 18 percent.” The cited evidence was correct. Scope alignment returned `INSUFFICIENT` and the corrected workflow abstained.
- `04-vi` cited “The ceramics workshop begins at noon” for “Lớp làm gốm bắt đầu lúc 12 giờ trưa.” The claim is a faithful restatement. The verifier could not align the time expression and D abstained.
- `08-en` first converted “được giao trong vòng hai ngày” (delivered within two days) into “takes two days.” The verifier correctly rejected the unsupported exact duration. The correction then produced “Parcel delivery from Da Nang to Hue is completed within two days.” The verifier rejected the correction because it could not establish the same scoped measurement. The replayed wording “A parcel sent from Da Nang to Hue is delivered within two days” still passes. The Vietnamese and code-switched questions for the same document both produced supported claims.
- `10-en` cited “Khối lượng của kiện hàng là 8 kg” for “The package weighs 8 kg.” The verifier returned `INSUFFICIENT` on the correct translation and D abstained.
- BM25 missed the gold document outside its first ten results for `11-en`, which asked when the library is closed. The source states “Thư viện nghỉ vào thứ Hai hằng tuần.” Dense retrieval put that document first. This is a retrieval failure from the sparse baseline and was outside the chosen generation path.
- The live sample contains no observed incorrect citations or conflicts. The offline wrong-citation and applicable-conflict cases above test those mechanisms. The available cases cannot estimate live conflict error rates.

## Release recommendations

1. Resolve faithful-claim rejection before releasing verified answering as the default. Start with the observed bound, time and scope-alignment cases. Validate the changes on new bilingual and code-switched claims, while retaining strict quantities, units and applicability checks.
2. Add independently adjudicated adversarial distractors, conflicting sources and multi-fact questions. The current one-fact corpus is useful for regressions and has limited power to estimate production hallucination, citation and completeness rates.
3. Recheck target-hardware latency and select the release model only after confirming its availability. Pin versions and preserve the paired-draft design for repeat evaluation.

## Reproduction and artifacts

Run the regression suite with `python -m pytest -q`. Generate offline ablations with `python -m scripts.ablate_v24` using the preserved `results/v23-replay.json` artifact. The live runner records attempts before transmission, disables retries, and requires explicit caps. For a separately authorized repeat in a clean results directory, use `python -m scripts.evaluate_v24 --live --max-calls 250 --max-usd 1` with the ignored local credential and cached model weights. Generate the summary and chart with `python -m scripts.report_v24` in an environment with Matplotlib.

- [Retrieval rankings and metrics](../results/v24-retrieval.json)
- [Generation outputs and trace](../results/v24-generation.json)
- [Request ledger](../results/v24-request-ledger.json)
- [Machine-readable summary](../results/v24-summary.csv)
- [Comparison chart](../results/v24-comparison.png)
