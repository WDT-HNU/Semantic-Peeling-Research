# External Reviewer Audit Guide

This guide maps every claim, theorem, table, and figure in the manuscript (`paper/main.tex`) directly to the exact scripts and machine-readable JSON outputs in this repository.

## 1. Exact Theoretical Identities (`dtm_rspd_v1/`, `dtm_rspd_neural_bridge.py`)
- **Command**: `python dtm_rspd_v1/verify.py`
- **Artifacts**: `dtm_rspd_v1/results.json`, `dtm_rspd_neural_bridge_results.json`
- **What to check**:
  - `max_gate_error = 3.33e-16`, `max_covariance_error = 1.18e-16`, `max_balance_error = 1.11e-16`
  - `mean_tv = 0.00834` (discrete EM), `exact_marginal_conservation_tv = 0.0211` (continuous bridge)
  - Collision reduction: `0.2807 -> 0.2495` (`dtm_rspd_v1`), `0.0499 -> 0.0412` (`MultiFact-Para` exact), `0.0800 -> 0.0419` (empirical)

## 2. Pure-BART Controlled Experiments (`train_dtm_rspd_english.py`, `eval_paper_final.py`)
- **Model metadata**: `checkpoints/paper_final/*/meta.json` and `paper_final_train_summary.json`
- **Observed results**: `paper_final_eval_results.json`
  - `exp1_matched_length_probe`: compare `Uniform-Timer`, `BART+Timer R_t`, `Continuous DTM-RSPD R_t`, `BART+Coverage`, and `BART-Std Hidden` across all prefixes and matched fixed prefix `t=5`.
  - `exp2_causal_intervention`: verify `original`, `delete_place`, `restore_place`, `swap_place`, and `random_ctrl` (`24` trials per condition across `4` unseen 5-fact sentences $\times$ `6` seeds). Inspect exact generated sentences in `sample_outputs`.
  - `exp3_pareto_and_viewpoints`: inspect temperature/guidance sweeps (`bart_std_T0.55..1.15`, `bart_coverage_T0.75..0.95`, `bart_timer_T0.75..0.95`, `dtm_rspd_lam0.00..0.92`) and CRN viewpoint flip rates (`paired_pos_neg_distinct_rate`).

## 3. Dataset Provenance & Independent Non-DeBERTa Audit (`audit_mega_independent.py`)
- **Observed results**: `strictpara_mega_independent_audit.json`, `StrictPara_EN_Mega/dataset_mega_stats.json`
- **Human audit export**: `StrictPara_EN_Mega/human_audit_sample_300.csv` (`300` stratified rows sampled across provenance tiers for direct manual inspection).
- **Split reconstruction**: `StrictPara_EN_Mega/train_shards/` reconstructs byte-identical `train.jsonl` via `python StrictPara_EN_Mega/unpack_train.py`.
