# V2.5 semantic verification recovery

## Root cause in V2.4

The V2.4 claim audit identified 17 faithful initial claims that verification rejected. Dense retrieval supplied the correct source for each. The primary failure was conflation of an unresolved surface match with the end of verification. The quantitative path expected one narrow sentence structure, then returned early when parsing or field alignment was inconclusive. The qualitative path used an NLI threshold of 0.90 on the original passage. Three faithful paraphrases fell short there. None of the initial 17 failures began at citation validation or answer aggregation. Aggregation contributed downstream by dropping every unresolved claim from strict output.

| Diagnostic case | Primary issue | Additional issue |
| --- | --- | --- |
| 01-mixed | Temporal scope | Code-switched year linker |
| 02-mixed | Entity and attribute alignment | Vietnamese possessive order |
| 03-vi | Constraint interpretation | Returns policy expressed as a permitted action |
| 03-mixed | Scope and applicability | Adds the store referent from the question |
| 04-en | Semantic entailment | Pottery and ceramics wording |
| 04-vi | Temporal normalization | Noon expressed as 12 giờ trưa plus translated entity |
| 04-mixed | Temporal normalization | Code-switched clock-time paraphrase |
| 07-vi | Predicate equivalence | Recommendation expressed as a direct action |
| 07-mixed | Predicate equivalence | Suitability qualifier and mixed word order |
| 10-en | Predicate equivalence | Narrative weight verb versus mass attribute |
| 13-en | Semantic entailment | Full Vietnamese-to-English narrative paraphrase |
| 16-en | Predicate equivalence | Retention expressed as a passive duration |
| 16-mixed | Predicate equivalence | Code-switched possession construction |
| 17-en | Semantic entailment | Mixed-language prose and named calendar date |
| 19-en | Entity and attribute alignment | Reversed possessive structure |
| 19-vi | Predicate equivalence | Recurrence expressed as an action frequency |
| 19-mixed | Entity and attribute alignment | Code-switched entity and possession |

The separate `08-en` initial draft gave an unsupported exact duration. Its faithful correction retained the original upper bound but changed the narrative delivery construction, which prevented scope alignment. The ambiguous `16-vi` draft described an exact retention period as “trong vòng 90 ngày.” It was excluded from faithful-claim recovery.

## Implementation

Strict verification runs the original gate first. Recovery sees current, authorized citations only and cannot replace a contradiction or conflict. It normalizes a limited set of multilingual phrase equivalents, possessive structures, narrative measurements and clock or calendar forms. Quantity recovery reuses interval entailment and scoped comparison. Entity text that cannot be aligned remains unresolved. Clock and calendar recovery requires whole-statement equality after normalization, and recognizes competing times in the same statement frame. Qualitative sentence recovery evaluates original raw sentences using the unchanged NLI threshold in both directions, with guards against isolating conditional or quantitative statements.

Strict answering remains the default. Assisted review exposes a separate list of unresolved claims with the sources to inspect. These claims do not enter the answer, its verified citations, or its coverage score. Contradicted and conflicting claims, atomicity failures and invalid citations are excluded from this list. Multilingual dense is the provisional default for this configuration. All four retrieval modes remain selectable.

## Evaluation protocol

The replay reads the committed V2.4 drafts, source text and citations. Both verifiers process the same saved input and may only use corrections already recorded. Replay latency is local verification-stage time, measured sequentially on the same host. No API requests or new live drafts were needed. The additional cases are labeled directly against their sources before scoring and kept in a separate fixture. The labels have one author and no independent second review. Initial test failures led to fixes in possessive and date normalization, so the fixture is a development evaluation. An untouched, independently reviewed set remains necessary for a release estimate.

Run `python -m pytest -q`, `python -m scripts.evaluate_v25` and `python -m scripts.evaluate_v25 --holdout-only` with the cached NLI model. The post-implementation fixture uses new source/claim pairs. Labels were written without seeing the verifier outputs and the results are reported as scored. The JSON outputs record case-level decisions, timings, and ablations for quantity, temporal and sentence recovery.

## Measured results

| Saved live replay | V2.4 | V2.5 |
| --- | ---: | ---: |
| Verified initial answers | 41/60 | 49/60 |
| Verified answers after saved correction | 46/60 | 52/60 |
| False abstention after saved correction | 23.3% | 13.3% |
| Initial claim support precision | 100% | 100% |
| Initial claim support recall | 70.7% | 84.5% |
| Initial claim support F1 | 82.8% | 91.6% |
| Initial abstentions with a claim available for assisted review | 19 | 11 |
| Initial verifier latency, median/P95 | 1.08/10.38 s | 1.15/9.67 s |

All three unanswerable questions remained unanswered. Eight of the 17 faithful initial rejections recovered. The unsupported exact delivery duration and ambiguous retention statement remained unresolved. The faithful bounded English correction in `08-en` is now supported. The remaining faithful initial misses cover returns language, workshop terminology, recommendation language, full narrative translation, and the concert expiry phrasing. The 187 passing regressions include the original 132 and direct checks of the 25 preserved hard negatives under an overconfident NLI stub. [Paired decisions and ablations](../results/v25-offline.json) · [Regression log](../results/v25-regression.txt)

| Suite | Cases | V2.4 accuracy | Quantity only | Time only | Sentence only | V2.5 accuracy | False supports V2.4 → V2.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved initial claims | 60 | 71.7% | 85.0% | 71.7% | 71.7% | 85.0% | 0 → 0 |
| New development cases | 23 | 52.2% | 87.0% | 65.2% | 52.2% | 100% | 1 → 0 |
| Post-implementation cases | 14 | 71.4% | 100% | 71.4% | 71.4% | 100% | 1 → 0 |
| Preserved hard negatives | 25 | 100% | 100% | 100% | 100% | 100% | 0 → 0 |

On the 14 post-implementation cases, support precision increased from 75% to 100%, recall from 50% to 100%, and F1 from 60% to 100%. The six supported and eight non-support cases are too few to estimate production error rates. The bilingual conflict moved from NLI support to a scoped conflict after two incompatible values were aligned. Sentence-level NLI contributed no measured lift on these samples. Its behavior is covered by a targeted regression that requires entailment in both directions. [Post-implementation decisions and ablations](../results/v25-holdout.json)

## Limitations

Recovery is conservative for unknown predicates, entity aliases, translated recommendation language, and implicit applicability. Temporal recovery covers explicit clock and calendar forms, with no timezone conversion or relative-date resolution. The qualitative retry is limited to short sets of raw sentences without recognized scope-sensitive language. It still depends on model calibration. The replay uses the provider outputs that already exist and cannot measure how many correction requests a new live run would send, or the resulting end-to-end latency and spend. Dense retrieval is provisional for the controlled corpus, with authentic document evaluation pending.

For context, the saved V2.4 full-answer traces report retrieval at 2.70/6.81 seconds median/P95, generation at 1.89/3.37, verification at 1.23/5.65 and correction at 0.00/6.03. Correction timing contains other stages on second passes. These values describe the original live benchmark. The V2.5 replay times measure only verifier execution.
