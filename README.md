# Distributional Thought Modeling: Viewpoint-Conditioned Residual Semantic Peeling (DTM-RSPD)

Official code, exact verification logs, independent dataset audits, and compiled LaTeX manuscript for:

> **Distributional Thought Modeling: Viewpoint-Conditioned Residual Semantic Peeling with Provable Marginal Conservation**

This repository maintains **strictly the latest verified artifacts supporting the manuscript** for external reviewer inspection and reproduction.

---

## Key Verified Results

1. **Exact Discrete & Neural Bridge Conservation (`dtm_rspd_v1/`, `dtm_rspd_neural_bridge.py`)**
   - Discrete exact EM + causal prefix tree (`dtm_rspd_v1/verify.py`): `mean_tv = 0.00834`, `max_gate_error = 3.33e-16`, `max_covariance_error = 1.18e-16`, `max_balance_error = 1.11e-16`, collision `0.2807 -> 0.2495` (`-11.1%`), prefix-depth identification accuracy `88.13% -> 90.97% -> 98.33% -> 99.93%` (`T = 1, 2, 4, 8`).
   - Continuous neural bridge on `MultiFact-Para` (`dtm_rspd_neural_bridge_results.json`): fixed `t=3` matched-length probe reaches `100.00%` exact-4 vs.\ `18.21%` (Uniform-Timer) and `44.44%` (Mi/Tu Coverage); marginal `TV = 0.0211`; exact collision `0.0499 -> 0.0412` (`-17.44%`); empirical sample collision `0.0800 -> 0.0419` (`-47.6%`).

2. **Pure-BART Controlled Evaluation on `StrictPara_EN_Mega` (`eval_paper_final.py`)**
   - All models train identically on `facebook/bart-base` (`2 epochs x 24,000` non-copy pairs, effective batch size `24`, `seed=2026`, zero external BGE encoder contamination): `BART-Std` (`139.42M`), `BART+Coverage` (`140.01M`), `BART+Timer` (`151.87M`), and `DTM-RSPD` (`151.87M`).
   - **Exp 1 (Matched-Length 5-Fact Probing)**: `Continuous DTM-RSPD R_t` achieves `97.53%` joint exact-5 accuracy (`99.51%` factor acc, `0.9997` AUROC, `100.0%` at fixed `t=5`), beating `Uniform-Timer` (`12.96%`) and identical-capacity `BART+Timer` (`74.54%`).
   - **Exp 2 (Surgical Causal Slot Intervention, 2/12 slots edited)**:
     - `Original`: `100.0%` source location, `94.79%` other-fact retention.
     - `Delete Place (k=2)`: source location drops to **`4.17%`** while other-fact retention improves to **`97.92%`**.
     - `Restore Place`: returns cleanly to `100.0%`.
     - `Swap Place (k=2)`: source `0.00%`, swapped target location **`100.0%`**, other-fact retention **`96.88%`**.
     - `Random Off-Target Control (k=2)`: source stays `100.0%`, other-fact retention drops to `81.25%`.
   - **Exp 3 (Controlled Pareto Curves & Viewpoint Causality)**: Under Common Random Numbers (CRN), complementary viewpoint flip rate climbs monotonically (`0.00% -> 14.06% -> 18.75% -> 26.56%` for `lambda = 0.00, 0.45, 0.75, 0.92`). `DTM-RSPD` avoids `BART-Std`'s long-sentence copy collapse (`17.50%` vs.\ `0.00%–1.25%` non-copy valid yield) and consistently outperforms identical-bottleneck `BART+Timer`.

3. **Independent Non-DeBERTa Audit of `StrictPara-EN-Mega` (`strictpara_mega_independent_audit.json`)**
   - Total pairs: `590,312` (`463,309` train / `54,332` val / `72,671` test; `169,820` positives / `420,492` hard negatives across `77,641` clusters).
   - Explicit provenance split: `423,734 / 51,071 / 63,792` human-authored rows (`QQP`, `TaPaCo`, `ASSET`, `MRPC`, verified 2-hop closures) and `39,575 / 3,261 / 8,879` controlled human-annotated `PAWS` rows.
   - Stratified `N=1,200` non-NLI cross-audit: `BGE-base-en-v1.5` label ROC-AUC `0.8361` (`0.9459` gold positives vs.\ `0.7056` verified negatives vs.\ `0.3347` unrelated mean); `RoBERTa` BERTScore F1 ROC-AUC `0.7632`. Near-duplicate check (`2,000` test vs.\ `20,000` train): `0` exact overlaps, `0.85%` pairs with `BGE cos >= 0.94`, `0.20%` with token Jaccard `>= 0.85`.

---

## Repository Structure

```text
├── dtm_rspd_v1/                       # Exact finite discrete DTM-RSPD EM + prefix-tree verifier
├── dtm_rspd_neural_bridge.py          # Continuous neural bridge on MultiFact-Para + exact checks
├── dtm_rspd_neural_bridge_results.json
├── dtm_rspd_data.py                   # Self-contained MegaNonCopyDataset & evaluation helpers
├── dtm_rspd_bart.py                   # Pure-BART Competitive Slot-Softmax + Doob lookahead model
├── train_dtm_rspd_english.py          # Unified Pure-BART training (BART-Std/Coverage/Timer/DTM-RSPD)
├── paper_final_train_summary.json     # Final training metrics & checkpoint metadata
├── eval_paper_final.py                # Exp 1 (Matched Probe), Exp 2 (Causal Slots), Exp 3 (Pareto & CRN)
├── paper_final_eval_results.json      # Complete observed Exp 1–3 JSON results
├── generate_paper_figures.py          # Publication figure generator from verified JSON outputs
├── build_strictpara_mega.py           # StrictPara-EN-Mega construction & 3-stage audit pipeline
├── rebalance_and_expand_mega.py       # Split balancing & closure expansion
├── audit_mega_independent.py        # Non-DeBERTa cross-auditor & near-duplicate scanner
├── strictpara_mega_independent_audit.json
├── StrictPara_EN_Mega/                # Sharded dataset (train_shards/ + val/test/audit CSV)
├── checkpoints/paper_final/*/meta.json
├── paper/                             # Manuscript (main.tex, references.bib, main.pdf, figures/)
├── README.md
└── AUDIT_GUIDE.md
```

---

## Reproducing Results

1. **Unpack `StrictPara_EN_Mega/train.jsonl`**:
   ```bash
   python StrictPara_EN_Mega/unpack_train.py
   ```
2. **Verify Exact Discrete & Continuous Bridge Laws**:
   ```bash
   python dtm_rspd_v1/verify.py
   python dtm_rspd_neural_bridge.py
   ```
3. **Train Pure-BART Models & Run Full Reviewer Suite**:
   ```bash
   python train_dtm_rspd_english.py --models bart_std bart_coverage bart_timer dtm_rspd --epochs 2 --samples_per_epoch 24000 --batch_size 8 --grad_accum 3 --stage2_steps 1200 --seed 2026
   python eval_paper_final.py
   python audit_mega_independent.py
   python generate_paper_figures.py
   ```
