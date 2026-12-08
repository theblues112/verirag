# VeriRAG V2.8 evidence-first experiment

## Architecture

V2.7 remains the default. The Ask form and endpoint also accept `architecture: "evidence_first"`. That mode requires a structured provider. It uses one extraction request and at most one synthesis request. Extraction produces hypotheses with an entity, relation, optional quantity and operator, temporal and applicable scope, negation, modality, and a proposed exact source quote. The local validator attaches current document versions and character offsets. It then checks the rendered assertion against both the original passage and the quoted span. A unique quote only anchors the check. An independently supported proposition is still required.

Synthesis can cite validated record identifiers only. The verifier checks the resulting claim against the referenced records and the original passages, then checks that retained records and citations still support it. A recognized explicit source conflict remains visible. The deterministic arithmetic path handles absolute differences across two explicitly requested years in the same exact, unconditional series. It refuses bounded, incompatible, or missing operands and rechecks the original operands before emitting a computed claim. The ordinary path preserves V2.7 post-generation verification and assisted review.

In production the experimental path preserves retrieval mode and caller-supplied depth. It packs up to five passages for a simple query or eight when it detects a comparison or conjunction, subject to the existing context token limit. It does not globally promote sources for diversity or named-entity matches. The oracle override is an internal runner argument and is unavailable in the HTTP request schema.

## Fresh fixture and paired comparison

The frozen fixture has 22 questions and 12 authentic excerpts across four source groups absent from the V2.6 and V2.7 evaluation fixtures. It includes English, Vietnamese and mixed query wording, multi-source facts, wrong-entity questions, and discrepancies explained by Go version or Cargo profile scope. It does not include genuine same-scope contradictory publisher statements. Its single bilingual curator recorded the labels before offline inference. Independent annotation review remains unavailable. [Frozen questions](../data/benchmarks/v28-fresh.json) · [Checksum](../data/benchmarks/v28-fresh.sha256)

| Evidence arm | Standard draft | Same draft after V2.7 verification | Evidence-first |
| --- | --- | --- | --- |
| Identical retrieved context | A | C | E |
| Identical gold context | B | D | F |

The paired comparison disables correction and repair to isolate architecture and share each initial standard draft with its verified projection. A/B preserve the structured draft before independent verification. E/F each use a fresh extraction followed by constrained synthesis where valid records survive. The same pinned model, request output ceiling and V2.7 local threshold apply across conditions. Oracle cases without gold evidence abstain without a provider request in that arm. Gold inputs can diagnose generation and verification headroom and must not be used for production retrieval.

For live scoring, a reviewer should assess each proposed field against the source span and required facts, recording missing, unsupported, and ambiguous fields separately. Then score answer completeness and strict correctness against all required gold facts. Score citation support on emitted citations and verification precision and recall against the manual claim labels. Report unsupported claim counts, abstention on answerable cases, and attribution of version or profile differences. Keep extraction, final verification, and generation errors separate. Report median/P95 and consumed tokens per arm. The current offline phase contains no live judgments or paid latency.

## Deployment and portfolio demonstration

Follow the [localhost setup](../README.md#run-locally). Keep the service bound to `127.0.0.1` and credentials in the ignored environment file. V2.7 is selectable in the Ask form. In a separately authorized provider session, choose **Evidence-first experiment**, ask a scoped question, and expand **Validated evidence records** to inspect original quotes and offsets. For a credential-free demonstration, run `python -m pytest -q tests/test_v28_evidence_first.py`. The scripted provider exercises the real pipeline with a supported upper bound, a qualitative Vietnamese claim, fabricated quotes, wrong entities, and an attempted exact-value rewrite.

Run `python -m scripts.evaluate_v28` with cached local models to regenerate the offline retrieval comparison. This command makes no provider calls. The guarded fresh-generation command is `python -m scripts.evaluate_v28 --authorized-live`, which requires separate user authorization. It counts the model probe, disables retries, checks token and cost reserves before each transmission, and refuses to overwrite a ledger containing prior attempts.

## Proposed live authorization

Use `gpt-4.1-mini-2025-04-14` for comparability, subject to an availability probe. The model is listed as deprecated. Stop on probe failure and record the result. Proposed ceilings are **133 attempted requests**, **800,000 input tokens**, **133,000 output tokens**, and **$0.60 estimated spending**. The token ceilings imply at most **$0.5328** at published uncached input and output prices. The count covers one probe and up to six calls per question. [OpenAI model and pricing](https://developers.openai.com/api/docs/models/gpt-4.1-mini) · [Request ledger](../results/v28-request-ledger.json)

## Offline results and release decision

| Complete evidence | Dense @5 | Dense @10 | Dense @20 | Adaptive pack (5–8) |
| --- | ---: | ---: | ---: | ---: |
| Answerable questions | 20/20 | 20/20 | 20/20 | 20/20 |
| Multi-passage questions | 7/7 | 7/7 | 7/7 | 7/7 |

Dense depth-20 requests took 1.27 s median and 3.17 s P95 on the local host. With only 12 source passages, depth 20 can return the entire index. The top-five ceiling on this curated excerpt fixture leaves no observed benefit from adaptive packing. It does not resolve the V2.6 cross-document coverage problem. The sources are English excerpts, with multilingual test questions, so natural Vietnamese source generalization remains unmeasured. [Case-level retrieval](../results/v28-offline-retrieval.json) · [Model and index configuration](../results/v28-configuration.json)

All 213 regressions passed, including the original 202 and all 25 historical hard negatives. Eleven new tests exercise quote binding, bound preservation, attempt counts, conservative arithmetic, Vietnamese qualitative extraction and final record binding. These are scripted control checks. They do not measure model extraction field accuracy. The ledger contains zero paid attempts. [Regression log](../results/v28-regression.txt)

Keep V2.7 as the default. The six-arm live comparison and audited architecture recommendation need separate authorization. The scripted controls and saturated retrieval fixture leave the comparative effect on strict correctness, factual completeness, unsupported claim rates and latency unknown.
