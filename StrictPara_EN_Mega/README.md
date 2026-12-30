# StrictPara-EN-Mega: 590K Per-Row Audited English Semantic Equivalence Corpus

`StrictPara-EN-Mega` is a large-scale, **100% per-row machine-audited** English paraphrase equivalence and adversarial hard-negative corpus built purely from human-authored and human-graph-closure sources. It surpasses the largest previously released open-source human-annotated English paraphrase corpora in **both total audited pairs (`590,312` vs `GLUE-QQP` `404,276`, `PAWS` `108,463`, `MRPC` `5,801`) and strictly verified positive equivalence pairs (`169,820` vs `QQP` `149,263` un-audited positives)**, while enforcing **0 / 0 / 0** cross-split sentence leakage and preserving explicit multi-scale (`Short <-> Long`) clusters and PAWS word-order adversaries.

---

## 1. Benchmark Scale Comparison

| Corpus | Total Labeled Pairs | Verified / Labeled Positives | Cross-Split Zero Overlap | Every Row Symbolically + Bidir-NLI Audited |
| --- | ---: | ---: | :---: | :---: |
| GLUE-MRPC | `5,801` | `~3,900` | No | No |
| PAWS (Wiki + QQP Human-Labeled) | `108,463` | `~42,000` | Partial | No |
| TaPaCo (EN Crowdsourced Clusters) | `~158k` sents | Unfiltered clusters | No | No |
| GLUE-QQP (Largest Raw Human Corpus) | `404,276` | `149,263` *(~30–40% noisy)* | No | No |
| **StrictPara-EN-Mega (Ours)** | **`590,312`** | **`169,820`** (`164,349` Gold `>=0.85`) | **Yes (`0 / 0 / 0`)** | **Yes (`100.0%`)** |

---

## 2. Core Construction Principles (构造原则)

1. **Pure Human Provenance (Zero LLM Synthetic Generation)**: Every sentence originates from human-written corpora (`GLUE-QQP`, `TaPaCo-EN`, `PAWS-Wiki`, `PAWS-QQP`, `facebook/asset`, `GLUE-MRPC`) or audited 2-hop transitive edges inside verified gold clusters—eliminating synthetic LLM phrasing collapse or hallucinated facts.
2. **Bidirectional Equivalence Semantics (Not One-Way Entailment)**: Two sentences $s_1, s_2$ are semantically equivalent ($s_1 \sim s_2$) **only if** $s_1 \Rightarrow s_2$ AND $s_2 \Rightarrow s_1$ simultaneously with negligible contradiction, rejecting one-way scope drift (e.g., `"How do capacitors work?"` vs `"How do capacitors work practically?"`, where $P_{\text{bwd}}=0.9610$ but $P_{\text{fwd}}=0.1514$).
3. **Structure Over Surface Bag-of-Words**: Standard unigram-Jaccard copy filters wrongly discard `PAWS` syntactic rewrites that permute identical vocabulary (`"A caused B"` vs `"B was caused by A"`). Our non-copy gate combines unigram and bigram divergence (`token_jaccard > 0.88 and bigram_jaccard > 0.82`), retaining true syntactic and word-order paraphrases while still rejecting verbatim duplicates.
4. **Two-Sided Cleaning & Quarantine (No Blind Label Flipping)**:
   - Raw positives failing symbolic or bidirectional NLI checks are explicitly verified as **`discovered_fp_hard_neg`** (`141,852+` newly surfaced adversarial/asymmetric negatives!).
   - Raw negatives with unexpectedly high entailment (`min_entail >= 0.70`) or pairs in the ambiguous boundary (`0.35 < min_entail < 0.80`) are **quarantined out** of the dataset rather than heuristically flipped.
5. **Multi-Scale & Multi-Domain Coverage (`Short <-> Long` + Declarative + Adversarial)**: Combines QQP interrogative clusters, `TaPaCo-EN` declarative sentences, `ASSET` multi-scale Wikipedia compressions/expansions, `MRPC` news prose, and `PAWS` word-order hard pairs.
6. **Zero-Leakage Disjoint Connected-Component Partitioning**: No proposition cluster and no normalized sentence key ever spans across `train`, `val`, and `test`.

---

## 3. Three-Stage Construction & Audit Pipeline ([build_strictpara_mega.py](file:///E:/HNU/科研/Semantic_Peeling_Research/build_strictpara_mega.py), [rebalance_and_expand_mega.py](file:///E:/HNU/科研/Semantic_Peeling_Research/rebalance_and_expand_mega.py))

1. **Stage 1 — Deterministic Symbolic & Surface Integrity Audit (`100%` of `751,037` total mined pairs)**:
   - Minimum length $\ge 4$ alphanumeric words, max length $\le 110$ words, canonical lowercase key non-identity.
   - Near-copy elimination (`token_jaccard > 0.88 and bigram_jaccard > 0.82`).
   - Structured symbolic audit flags recorded on every row (`symbolic_audit`):
     - `num_match`: exact multiset equality of numeric/unit tokens.
     - `neg_match`: exact equality of negation cues (`not`, `never`, `no`, `without`, `neither`, `nor`, `none`, `*n't`).
     - `entity_match`: mid-sentence capitalized proper-noun preservation (allowing controlled subset compression on `facebook/asset` simplifications).
2. **Stage 2 — Per-Row Bidirectional Neural NLI Audit (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `bfloat16`)**:
   - Every candidate pair runs both $(s_1 \to s_2)$ and $(s_2 \to s_1)$, recording exact softmax probabilities (`nli_fwd_entail`, `nli_bwd_entail`, `nli_min_entail`, `nli_max_contra`).
   - **Strict Positive (`label = 1`)**: `raw_label == 1` AND `symbolic_pass_pos == True` AND `nli_min_entail >= 0.80` AND `nli_max_contra <= 0.05`:
     - `gold_085` (`164,349` pairs, `96.8%`): `nli_min_entail >= 0.85`
     - `silver_080` (`5,471` pairs, `3.2%`): `0.80 <= nli_min_entail < 0.85`
   - **Verified Negative / Hard Negative (`label = 0`)**:
     - `verified_neg` / `verified_hard_neg` (from `raw_label == 0` confirmed `nli_min_entail < 0.65`)
     - `discovered_fp_hard_neg` (from `raw_label == 1` rejected by Stage 1/2 with `nli_max_contra >= 0.50` or `nli_min_entail <= 0.30` or symbolic failure + `nli_min_entail < 0.70`).
   - **2-Hop Gold-Cluster Transitive Expansion**: Inside verified `gold_085` clusters, `30,532` missing distance-2 human pairs were mined and passed through the exact same Stage 1 + Stage 2 NLI audit (`+21,188` strict positives, `+697` verified hard negatives).
3. **Stage 3 — Connected-Component Zero-Leakage Split Isolation**:
   - Positive equivalence components (`77,641` clusters) are split atomically across `train / val / test` (pinning standard test benchmarks such as `paws_wiki_test`, `mrpc_test`, and `asset_test` to `test`).
   - Negative pair endpoints are assigned immutably and any negative edge bridging two splits (`22,546` pairs) is dropped, guaranteeing exact `train ∩ val = ∅`, `train ∩ test = ∅`, and `val ∩ test = ∅` (`0 / 0 / 0` sentence overlap).

---

## 4. Verified Dataset Statistics ([dataset_mega_stats.json](file:///E:/HNU/科研/Semantic_Peeling_Research/StrictPara_EN_Mega/dataset_mega_stats.json))

| Split | Total Pairs | Audited Positives (`Gold >= 0.85`) | Cross-Length Positives (`>=1.4x, >=4w`) | Audited Negatives |
| --- | ---: | ---: | ---: | ---: |
| `train.jsonl` | `463,309` | `133,894` (`129,754`) | `4,986` | `329,415` |
| `val.jsonl` | `54,332` | `9,393` (`9,031`) | `380` | `44,939` |
| `test.jsonl` | `72,671` | `26,533` (`25,564`) | `1,352` | `46,138` |
| **Total** | **`590,312`** | **`169,820` (`164,349`)** | **`6,718`** | **`420,492`** |

- **Verified Positive Connected Components**: `77,641` clusters
- **Multi-Length Clusters (`>=3` variants, `len_ratio >= 1.40`, `>=4w` span)**: `2,257` clusters ([multi_length_clusters.jsonl](file:///E:/HNU/科研/Semantic_Peeling_Research/StrictPara_EN_Mega/multi_length_clusters.jsonl))
- **Dedicated Held-Out Suites**: [cross_length_test.jsonl](file:///E:/HNU/科研/Semantic_Peeling_Research/StrictPara_EN_Mega/cross_length_test.jsonl) (`1,352` `Short <-> Long` pairs) and [paws_adversarial_test.jsonl](file:///E:/HNU/科研/Semantic_Peeling_Research/StrictPara_EN_Mega/paws_adversarial_test.jsonl)
- **Domain Breakdown (Positives)**: `tapaco_en` (`72,554`), `qqp_train + qqp_val + qqp_transitive` (`36,332`), `verified_closure_2hop` (`21,188`), `asset` (`23,685`), `paws_wiki + paws_qqp_swap` (`15,734`), `mrpc` (`327`).
- **Domain Breakdown (Negatives)**: QQP raw negatives (`234,076`), **newly audited QQP false-positive hard negatives (`96,279`)**, **newly audited TaPaCo false-positive negatives (`29,798`)**, PAWS Wiki/QQP adversarial negatives (`35,680`), ASSET/MRPC/Closure discovered negatives (`24,659`).
