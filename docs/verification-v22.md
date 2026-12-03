# V2.2 cross-language verification refinement

## Root cause

The initial V2.1 live run ranked the gold English passage first for S02 and S03. The generated Vietnamese and mixed-language claims both retained the 18% figure and the second-quarter qualifier. Citation integrity admitted the cited evidence to the structured verifier. The structured branch then returned `INSUFFICIENT` before invoking NLI.

The old parser recognized the claims' level predicate and percentage. Its scope model supported a year suffix but had no quarter field, so both Vietnamese quarter expressions stayed inside the subject string. The cited sentence used a directional endpoint, “increased to,” and a spelled-out quarter. The old parser had no rule for either construction. Consequently there was no parsed cited quantity to compare and no equivalent attribute or period to align. The primary failure was asymmetric factual extraction and normalization. Neither retrieval rank nor the 0.90 NLI decision threshold caused the rejection.

An offline probe of the existing multilingual NLI model found entailment of about 0.999 for the valid translated claim and about 0.998 for a same-number claim substituting **net profit margin**. That close negative rules out treating the model score or a matched number as proof of numerical support.

## Implementation

`src/verification/facts.py` parses conservative, single-measurement English, Vietnamese and mixed-language statements. It keeps the original sentence and separates the metric or entity, decimal value, unit dimension, period, population or condition, direction, and negation. A small compositional bilingual vocabulary normalizes exact terminology. Modifiers such as net, gross and operating stay distinct. Names outside the vocabulary remain part of the metric key.

The parser supports compatible unit conversions, common currency codes, decimal comma or point, basic number words, named and numbered quarters, years and unambiguous dates. Bare dollar symbols stay separate from explicit USD. A quarter without a year stays separate from a quarter in an explicit year. Endpoints, changes, percentage points and percentages are distinct. An affirmative final level can support a level stated for the same period. The reverse cannot establish the direction of change.

`src/verification/__init__.py` applies deterministic comparison only when metric identity, unit, period and applicability align. It checks cited support before searching for conflicting aligned observations. Structured responses retain the original statements in an additive normalization trace. Unknown or stale citations still fail at the integrity gate. Irrelevant citations cannot borrow support from other passages.

The existing multilingual NLI mechanism and its threshold are unchanged for eligible narrative claims. An ambiguous quantitative or causal paraphrase with no safe alignment abstains unless the cited passage explicitly states it. This limits false support at the cost of coverage on unfamiliar measurement phrasing.

## Offline results

| Case | V2.1 recorded decision | V2.2 replay decision |
| --- | --- | --- |
| S02 Vietnamese claim, English evidence | `INSUFFICIENT` | `SUPPORTED`, scoped deterministic match |
| S03 mixed-language claim, English evidence | `INSUFFICIENT` | `SUPPORTED`, scoped deterministic match |

The replay uses the recorded claim text and the exact frozen English gold passage. The original failed traces contain no accepted evidence IDs. The replay restores the gold chunk ID from S01, which successfully cited the same fixture. The script validates the fixture checksum against both the recorded run and the frozen manifest.

All **86 tests passed**, including the previous 44 regression tests. A separate comparison used 25 hard negatives with a deliberately overconfident NLI stub. V2.1 produced ten false supports on that stress set. V2.2 produced zero false supports and all 25 expected outcomes. This comparison tests the verification guard and does not estimate real-model false-positive rates. The frozen benchmark was unchanged. No paid API requests were made.

An offline replay of all nine recorded bilingual cases using the installed NLI checkpoint moved from seven supported claims to eight. S04 changed from supported to insufficient. Its English draft stated that delivery takes two days, while the Vietnamese passage promised delivery within two days. The new guard abstains on that exact-duration paraphrase. A live revalidation should check whether generation preserves the delivery bound.

```powershell
python -m pytest -q
python -m scripts.replay_v22
```

The case-by-case artifacts are `results/v22-replay.json`, `results/v22-hard-negatives.json`, and `results/v22-neighbor-replay.json`.

## Release recommendation

Targeted live revalidation used 4 of 6 authorized requests and zero transport retries. Both S02 and S03 passed with the expected citation on their first request. In S04 the initial draft and one correction both preserved “within two days” and cited the correct Vietnamese passage, but the verifier abstained because it could not align the narrative measurement. The responses came from `gpt-4.1-mini-2025-04-14` and reported 1,960 input and 249 output tokens. The per-case trace is in `results/v22-live-revalidation.json`.

Close the bounded narrative verification gap before running the full benchmark. The two original numerical failures are fixed. The live follow-up shows that the current guard can still reject an accurately translated limit in narrative prose.

The normalizer deliberately abstains on unfamiliar metric names, ambiguous punctuation or currencies, implied years, complex scopes and rates without a supported conversion. It has limited coverage for narrative measurements and does not perform open-ended entity resolution or causal inference. More varied multilingual documents are needed to measure the precision–coverage tradeoff.
