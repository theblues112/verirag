# VeriRAG V2.7 evidence coverage and verification reliability

## Baseline and diagnosis

The production baseline was commit `d2ef7eb`, with the local V2.6 evaluation assets and results retained separately. V2.6's 120 frozen questions were inspected and are development diagnostics for V2.7. No runtime threshold tuning was done against them. The local multilingual NLI threshold remains 0.90.

| Failure category | Recorded example | Evidence from the trace |
| --- | --- | --- |
| Retrieval incompleteness | `test-16-en`, university comparison | Dense top five included Hong Duc's proficiency passage but missed DNTU's total-credit passage. |
| Wrong-entity retrieval and false support | `test-11-en`, `test-11-mixed` | The draft attributed Hong Duc's 128 credits to DNTU. The English correction and mixed initial answer passed NLI using the wrong university's evidence. |
| Generation and metric mismatch | `test-17-vi` | Correction substituted international net revenue for export revenue. The source distinguishes those metrics. |
| Claim framing and false rejection | `test-12` variants | One faithful sentence carried the total and two credit subdivisions. The verifier rejected all three. The saved drafts do not establish whether a simpler regeneration would be accepted. |
| Citation-set degradation | Live initial draft audit | The gate accepted some claims with a useful original citation set, then emitted a subset that lacked the supporting passage. |
| Missed conflict | `test-50` variants | Sources supplied two different reported FY2024 profit figures. The verifier could not align the quantities in their narrative scopes and flagged no conflict. |
| Unusable structured response | `test-46-mixed` | The ledger confirms HTTP 200 and no initial draft. It does not record finish reason, refusal, JSON error or which binding requirement failed. The original cause cannot be recovered from that trace. |

Retrieval coverage, claim wording, entity scope, and final citation selection fail at distinct stages. Higher semantic entailment scores cannot prove entity identity, and document-level hits can hide missing passages.

## Architecture changes

The verifier keeps the V2.5 deterministic and semantic stages. When they return support with changed citation IDs, V2.7 checks the identical claim against the exact retained set. It withholds support if the set fails or changes again. A narrowly split conjunction can retain the union of independently sufficient citations. Each conjunct still passes the same verifier. Conditions, causal clauses, and comparisons are outside that splitting rule.

Explicit names and model identifiers provide a guard against ungrounded semantic support. Clear reporting-period conflicts between the request and claim also block support. Exact scoped contradictions still use the established deterministic path. Unresolved entity or period alignment produces insufficient evidence. Explicit names, simple initialisms and transliterated forms are recognized. The guard cannot resolve arbitrary pronouns, unrecorded aliases, renamed entities or versions from numeric agreement alone.

The OpenAI adapter records sanitized finish, schema and binding failure codes, including unbound citations, and retains the initial structured failure if a repair fails. It excludes the provider's raw response from these error messages. Corrections stop on explicit conflict or an out-of-scope abstention. Other incomplete answers choose one evidence-expansion pass or one regeneration over the same evidence. The existing OpenAI schema-repair limit is separate. The four retrieval modes and strict/assisted answer interfaces remain available.

## Offline protocols

- **Paired replay.** Reverify the identical saved V2.6 drafts and contexts on 36 selected question variants. Use the original bilingual audit labels and keep execution failures separate. This replays recorded corrections even when the new policy would choose a different action. It cannot measure what a new correction would generate.
- **Gold-evidence oracle.** Replace the initial draft's evidence with the annotated gold passages while retaining its exact wording. This diagnostic estimates how existing claims fare with correct evidence. It cannot repair generation mistakes or estimate a model's correctness under oracle retrieval. A future live oracle would send the same frozen prompt and compare gold passages against production retrieval under separate authorization.
- **Retrieval.** Compare saved dense depth five and ten with new depth 20 searches, document-diverse top five, named-entity promotion within the depth-20 pool, and a simple bilingual conjunction split with interleaved dense results. Evaluate complete evidence on the 18 recorded cross-document and three discrepancy queries. These are development experiments and do not change production ranking.
- **Extraction.** Compare complete deterministic parse coverage with source-offset quantity-span candidates on the diagnostic gold passages. Recognizing a numeric span does not determine its entity, attribute, polarity, constraint, or applicability. The experimental extractor cannot authorize claims.
- **Fresh subset.** Nine source-linked claims use three source groups absent from V2.6. A single curator labeled them without seeing verifier predictions. The subset has no independent second review and contains repeated passages. Treat it as a small source-disjoint check. [PostgreSQL documentation](https://www.postgresql.org/docs/17/sql-vacuum.html) · [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.5.5) · [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Retrieval diagnosis

| Candidate strategy | All 21 variants complete | Cross-document complete / 18 | FPT discrepancy complete / 3 |
| --- | ---: | ---: | ---: |
| Saved dense top five | 3 | 0 | 3 |
| Saved dense top ten | 5 | 2 | 3 |
| Dense top 20 | 11 | 8 | 3 |
| Document-diverse top five | 0 | 0 | 0 |
| Entity-promoted top five | 3 | 0 | 3 |
| Split-query top five | 5 | 5 | 0 |

Widening retrieval recovered both required passages in eight cross-document variants, before application evidence packing. The simple split captured five cross-document variants at five candidates but displaced necessary evidence in every FPT variant. Document diversity promoted irrelevant sources. These diagnostics justify further testing of depth and cautious decomposition. They do not justify turning on either promotion rule globally. Composite diagnostic latency was 2.22 s median and 4.84 s P95 across the 21 queries, including the extra searches where a split applied. It is not per-strategy production latency.

## Extraction and NLI diagnostics

On seven selected authentic source passages, the complete deterministic parser returned no fact. The alternative span finder located attribute candidates in seven, quantities in five, subjects in three, periods in four, and condition markers in three. It preserves original-text offsets and leaves relations between the candidate spans unresolved. For example, recognizing the two profit numbers does not link them to exactly the same subject, reporting basis, and source version. [Source span diagnostics](../results/v27-extraction-spans.json)

On the V2.6 development split only, nine reference claims were paired with their gold passage and with an unrelated-domain control. Raw NLI entailment accepted 5/9, 4/9 and 2/9 supported pairs at 0.85, 0.90 and 0.95. No setting accepted a control. These easy controls cannot characterize false support on hard negatives. The production threshold remains 0.90.

## Paired replay results

The targeted sample includes 36 question variants and the existing unusable-response case. The table uses 35 auditable variants, including 32 answerable and three unanswerable. The subset overrepresents known failures and cannot be compared directly with the earlier full-run percentages.

| Metric | V2.6 recorded | V2.7 replay |
| --- | ---: | ---: |
| Strict answer correctness after saved correction | 3/32 | 3/32 |
| Gold-fact completeness | 29.7% | 29.7% |
| Citation completeness | 20.3% | 20.3% |
| Citation support precision | 32/43 (74.4%) | 32/40 (80.0%) |
| Unsupported emitted claims | 11/41 (26.8%) | 8/38 (21.1%) |
| False abstention | 14/32 (43.8%) | 17/32 (53.1%) |
| Unanswerable questions abstained | 3/3 | 3/3 |
| Discrepancy conflicts flagged | 0/3 | 0/3 |
| Initial verification acceptance precision | 14/17 (82.4%) | 14/15 (93.3%) |
| Initial verification acceptance recall | 14/45 (31.1%) | 14/45 (31.1%) |

The entity guard stopped both unsupported DNTU responses and the repeated wrong-entity claim in the Vietnamese university comparison. No strict successes were added. Eight unsupported final claims remain, and the FPT examples still need reliable scoped extraction. The candidate verifier's measured runtime over saved claims was 1.03 s median and 9.50 s P95, with cached NLI pairs. This is diagnostic verifier time. Fresh end-to-end latency is unavailable.

### Gold-evidence oracle

Across 57 saved initial claims with question-level gold evidence, the verifier supported 16 with their original citations and nine with the oracle substitution. Seven passed both. The replacement omitted some legitimate auxiliary evidence. Two claims were accepted only under substitution. The ViSoBERT/VnCoreNLP case recovered the correct NER claim. The EndpointSlice claim still received support from a passage about Service API, illustrating a semantic false support even with gold question-level evidence. Gold substitution therefore separates some evidence failures from verification failures, and it does not establish oracle answer accuracy. [Per-claim replay and oracle](../results/v27-offline.json)

### Recorded correction outcomes by candidate route

| Candidate route | Cases | Historical correction attempts | Strict gains / regressions | Historical API median / P95 | Historical estimated cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scoped regeneration | 11 | 11 | 2 / 0 | 2.29 / 4.04 s | $0.0122740 |
| Evidence expansion | 21 | 20 | 0 / 0 | 1.88 / 3.72 s | $0.0238620 |
| Already complete | 3 | 0 | 0 / 0 | Unavailable | $0 |

These are V2.6 requests grouped by the route V2.7 would have chosen. They do not measure the effectiveness or cost of running the new routing policy.

## Validation and remaining limitations

All 202 tests passed, including the original 187 and all 25 preserved hard negatives. The nine post-implementation source-disjoint claims produced seven exact verdicts under both versions, with no false supports across three non-support labels. Both versions missed the English RFC paraphrase and overclassified the PostgreSQL overreach as contradiction. The frozen V2.6 checksum remained unchanged. No paid API requests were made. [Regression log](../results/v27-regression.txt) · [Fresh fixture](../data/benchmarks/v27-fresh.json)

Keep V2.7 as a correctness safeguard and research baseline. The measured gain is fewer unsupported claims in a failure-focused replay, with increased abstention and unchanged strict accuracy. Broader named-entity resolution, source-aware metric extraction, and bounded evidence packing across documents remain necessary. The narrow conjunction rule covers some jointly supported statements. It leaves comparisons, shared conditions and implicit references unresolved. The fresh subset is too small for release confidence. Reproduce the local experiments with `python -m scripts.evaluate_v27` and `python -m scripts.inspect_v27_spans` using the saved V2.6 artifacts and cached index.
