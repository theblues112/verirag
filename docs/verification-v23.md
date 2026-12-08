# V2.3 numerical constraint verification

## Root cause

In V2.2 live revalidation, both S04 drafts said that a parcel sent from Da Nang to Hue is delivered **within two days**. Both used the correct citation ID, `fixture-001:1:1`. Its Vietnamese passage states the same bound using *trong vòng hai ngày*. Citation integrity passed. The factual parser required an explicit measurement predicate such as “is” followed by a quantity or “increased to” followed by a quantity. The passive delivery predicates and the inclusive bound never produced a structured fact. The quantitative safety guard therefore returned `INSUFFICIENT` before NLI could score either draft.

The V2.1 English draft was different. It stated that delivery takes two days. A promise of delivery within two days establishes an upper bound and leaves the exact duration unknown.

## Implementation

- `src/verification/constraints.py` represents exact values, one-sided bounds, ranges and approximate centers. For non-approximate comparisons the evidence interval must be contained in the claim interval. Open and closed endpoints remain distinct. For example, an upper bound of five can support an upper bound of six, but it cannot establish either an exact five or a strict bound below five.
- `src/verification/facts.py` parses explicit English, Vietnamese and code-switched constraints in measurements and selected passive narrative events. It preserves the original sentence, entity, event or attribute, canonical unit, direction, period, negation and conditions. Routes keep origin and destination as separate ordered slots. Accentless aliases must match both slots. Competing accented spellings in the available evidence block an ambiguous alias match. The implementation contains no route-specific names.
- The existing verifier checks citation integrity before comparing facts. It preserves the independent NLI path and threshold for eligible narrative claims. Unrecognized constraint syntax cannot pass through to NLI on the strength of a matched number. The normalization trace includes the original text and parsed constraint for aligned evidence.

“At most” and “within” are inclusive upper bounds. “Under” and “more than” are strict. Explicit “from X to Y” ranges are closed. For “between” and dash ranges, the comparison uses the outer envelope for evidence and requires an interior value when such wording appears in the claim. Approximate quantities retain their stated center. The verifier does not invent a tolerance or use an approximate observation to prove an exact value.

## Offline validation

| Replay | V2.2 | V2.3 |
| --- | --- | --- |
| Two recorded S04 bounded drafts | 0 supported, 2 insufficient | 2 supported, 0 insufficient |
| Nine recorded V2.1 language-pair claims | 8 supported, 1 insufficient | 8 supported, 1 insufficient |
| 25 preserved hard negatives | 0 false supports | 0 false supports |

S02 and S03 remain supported. The single abstention among the nine historical claims is the original S04 exact-duration draft. The two bounded drafts are a separate replay of the V2.2 live attempt and its correction. The hard-negative replay uses a deliberately overconfident NLI stub to test the guard. It does not estimate a population error rate.

**132 tests passed**, including all 86 existing tests. The frozen benchmark files are unchanged. The replay uses the local NLI checkpoint for the nine-case comparison and makes zero paid API requests.

```powershell
python -m pytest -q
python -m scripts.replay_v23
```

The replay requires the saved V2.1 and V2.2 run artifacts in `results/`. It writes `results/v23-replay.json` with checksums, case-by-case decisions, original texts and cited IDs.

## Limitations and release readiness

The grammar handles explicit, single-valued statements and selected narrative constructions. It abstains on unfamiliar narrative syntax, ambiguous separators and unresolved scope. It does not convert calendar days to hours or infer approximations, business calendars, currency exchange, or logical complements of arbitrary negated ranges. Entity aliases are limited to conservative lexical and spelling matches.

The targeted S04 live revalidation passed on its first request. The verified answer preserved “within two days” and cited `fixture-001:1:1`. The run used one of two authorized requests, with zero retries and no correction. The provider reported 474 input tokens and 62 output tokens, and end-to-end latency was 5.49 seconds. See `results/v23-live-revalidation.json`.

The targeted gate is now met. The full paid benchmark can proceed after separate budget approval.
