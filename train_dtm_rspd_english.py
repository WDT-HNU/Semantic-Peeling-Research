"""Train Pure-BART Continuous DTM-RSPD and Controlled Iso-Backbone Baselines on StrictPara_EN_Mega.

All models share the exact `facebook/bart-base` (139.4M) backbone, tokenizer, and identical
MegaNonCopyDataset curriculum (seed=2026) under `checkpoints/paper_final/`:
  - bart_std      : Vanilla BART-base Seq2Seq (139.4M)
  - bart_coverage : BART-base + Attention Coverage (Tu et al. 2016 / Mi et al. 2016)
  - bart_timer    : Blind linear-progress timer ablation (Reviewer Timer Control)
  - dtm_rspd      : Pure-BART Continuous DTM-RSPD (Stage 1 Conservation+CE+Contrastive + Stage 2 Bilinear Doob Lookahead)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

os.environ.pop("HF_ENDPOINT", None)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

from dtm_rspd_bart import BARTCoverageBaseline, ContinuousDTMRSPDBart, sample_orthonormal_planes, shift_tokens_right
from dtm_rspd_data import BucketLengthBatchSampler, MegaNonCopyDataset


def prefix_area_tensors(b_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact past antisymmetric area tensor A_past (B,L,d,d), delta_t (B,L,d), and A_total (B,d,d)."""
    B, L, d = b_seq.shape
    a_seq = torch.zeros_like(b_seq)
    a_seq[:, 1:] = (b_seq[:, 1:] - b_seq[:, :-1]) * mask[:, 1:].unsqueeze(-1)
    delta_t = torch.cumsum(a_seq, dim=1)
    A_past = torch.zeros(B, L, d, d, device=b_seq.device, dtype=b_seq.dtype)
    cur_A = torch.zeros(B, d, d, device=b_seq.device, dtype=b_seq.dtype)
    for t in range(1, L):
        prev_d = delta_t[:, t - 1]
        at = a_seq[:, t]
        cur_A = cur_A + 0.5 * (prev_d.unsqueeze(-1) * at.unsqueeze(-2) - at.unsqueeze(-1) * prev_d.unsqueeze(-2))
        A_past[:, t] = cur_A
    last_idx = mask.sum(dim=1).long().clamp(min=1) - 1
    A_total = A_past[torch.arange(B, device=b_seq.device), last_idx]
    return A_past, delta_t, A_total


def compute_masked_bow_nll(
    model: ContinuousDTMRSPDBart,
    state_seq: torch.Tensor,
    tgt_ids: torch.Tensor,
    tgt_lens: torch.Tensor,
    is_suffix: bool,
) -> torch.Tensor:
    """Memory-efficient multi-positive log-softmax NLL over prefix (<t) or suffix (>=t) tokens."""
    B, L, _ = state_seq.shape
    valid_cuts = [t for t in range(1, L - 1) if (tgt_lens > t + 1).any()]
    if not valid_cuts:
        return state_seq.new_zeros(())
    chosen = valid_cuts if len(valid_cuts) <= 4 else random.sample(valid_cuts, 4)
    # Project ONLY the 4 sampled positions to 50k vocab (saves >15x VRAM vs full sequence)
    sub_logits = model.bow_logits(state_seq[:, chosen, :], is_suffix=is_suffix)
    logp = F.log_softmax(sub_logits.float(), dim=-1)  # (B, C, V)
    losses = []
    for ci, t in enumerate(chosen):
        for i in range(B):
            li = int(tgt_lens[i].item())
            if t >= li - 1:
                continue
            toks = tgt_ids[i, t : li - 1] if is_suffix else tgt_ids[i, 1:t]
            if toks.numel() > 0:
                losses.append(-logp[i, ci, toks].mean())
    if not losses:
        return state_seq.new_zeros(())
    return torch.stack(losses).mean()


def save_checkpoint(model: nn.Module, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    tmp = out_dir / "model.tmp"
    with tmp.open("wb") as f:
        torch.save(state, f)
    tmp.replace(out_dir / "model.pt")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def train_single_model(
    root: Path,
    variant: str,
    epochs: int = 3,
    samples_per_epoch: int = 32000,
    batch_size: int = 12,
    grad_accum: int = 2,
    stage2_steps: int = 1200,
    seed: int = 2026,
    stage2_only: bool = False,
) -> dict:
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained("facebook/bart-base", local_files_only=True)

    train_ds = MegaNonCopyDataset(root / "StrictPara_EN_Mega" / "train.jsonl", total_samples=samples_per_epoch, seed=seed)

    def collate_fn(batch):
        es = tok([b[0] for b in batch], padding=True, truncation=True, max_length=96, return_tensors="pt")
        et = tok([b[1] for b in batch], padding=True, truncation=True, max_length=96, return_tensors="pt")
        ena = tok([b[2] for b in batch], padding=True, truncation=True, max_length=96, return_tensors="pt")
        enb = tok([b[3] for b in batch], padding=True, truncation=True, max_length=96, return_tensors="pt")
        return es, et, ena, enb

    loader = DataLoader(
        train_ds,
        batch_sampler=BucketLengthBatchSampler(train_ds, batch_size=batch_size, seed=seed),
        collate_fn=collate_fn,
    )

    if variant == "bart_std":
        model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base", local_files_only=True, use_kernels=False).to(device)
    elif variant == "bart_coverage":
        model = BARTCoverageBaseline("facebook/bart-base").to(device)
    elif variant == "bart_timer":
        model = ContinuousDTMRSPDBart(
            "facebook/bart-base", d_sem=256, k_mem=12, area_rank=12, base_tau=0.05, s_scale=1.0, timer_ablation=True, bottleneck_only=True
        ).to(device)
    elif variant == "dtm_rspd":
        model = ContinuousDTMRSPDBart(
            "facebook/bart-base", d_sem=256, k_mem=12, area_rank=12, base_tau=0.05, s_scale=1.0, timer_ablation=False, bottleneck_only=True
        ).to(device)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Training {variant} | params={total_params/1e6:.2f}M (trainable={trainable_params/1e6:.2f}M) | epochs={epochs} ===", flush=True)

    # Stage 1 Optimizer (differential LR: 5e-5 pretrained BART vs 2.5e-4 new bottleneck/listener modules)
    bart_ids = {id(p) for p in model.bart.parameters()} if hasattr(model, "bart") else {id(p) for p in model.parameters()}
    p_bart = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and id(p) in bart_ids and not n.startswith("fut_area_net.") and not n.startswith("tau_net.")
    ]
    p_new = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and id(p) not in bart_ids and not n.startswith("fut_area_net.") and not n.startswith("tau_net.")
    ]
    stage1_params = p_bart + p_new
    if p_new:
        opt = torch.optim.AdamW([{"params": p_bart, "lr": 5e-5}, {"params": p_new, "lr": 2.5e-4}], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(p_bart, lr=5e-5, weight_decay=0.01)
    total_opt_steps = max(1, (len(loader) * epochs) // grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.06 * total_opt_steps), num_training_steps=total_opt_steps)

    out_dir = root / "checkpoints" / "paper_final" / variant
    last_metrics = {}

    if stage2_only and (out_dir / "model.pt").exists():
        print(f"[{variant}] Loading existing Stage 1 weights from {out_dir / 'model.pt'} for Stage 2...", flush=True)
        model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True))
        epochs_to_run = 0
    else:
        epochs_to_run = epochs

    for ep in range(1, epochs_to_run + 1):
        train_ds.set_epoch(ep)
        model.train()
        opt.zero_grad(set_to_none=True)

        for step, (es, et, ena, enb) in enumerate(loader, 1):
            s_ids, s_m = es["input_ids"].to(device), es["attention_mask"].to(device)
            t_ids, t_m = et["input_ids"].to(device), et["attention_mask"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                if variant == "bart_std":
                    labels = t_ids.clone()
                    labels[t_m == 0] = -100
                    loss_ce = model(input_ids=s_ids, attention_mask=s_m, labels=labels).loss
                    loss_main = loss_ce / grad_accum
                    log_extra = ""
                elif variant == "bart_coverage":
                    out = model.forward_with_coverage(s_ids, s_m, t_ids, t_m)
                    loss_ce = F.cross_entropy(out["logits"].reshape(-1, out["logits"].size(-1)), out["labels"].reshape(-1), ignore_index=-100)
                    loss_main = (loss_ce + 0.15 * out["loss_cov"]) / grad_accum
                    log_extra = f" cov={out['loss_cov'].item():.4f}"
                else:
                    out = model.forward_train(s_ids, s_m, t_ids, t_m)
                    loss_ce = F.cross_entropy(out["logits"].reshape(-1, out["logits"].size(-1)), out["labels"].reshape(-1), ignore_index=-100)

                    # Contrastive thought equivalence InfoNCE (phi_src <-> phi_tgt)
                    p_s = F.normalize(out["phi_src"], dim=-1)
                    p_t = F.normalize(out["phi_tgt"], dim=-1)
                    sim = (p_s @ p_t.t()) / 0.08
                    lbl = torch.arange(p_s.size(0), device=device)
                    loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))
                    loss_pos = F.mse_loss(out["phi_src"], out["phi_tgt"])

                    if variant == "bart_timer":
                        # Slot specialization diversity on bottleneck slots
                        s_norm = F.normalize(out["enc_mem"], dim=-1)
                        sim_s = torch.bmm(s_norm, s_norm.transpose(1, 2))
                        eye_s = torch.eye(model.k_mem, device=device).unsqueeze(0)
                        loss_slot_div = ((sim_s * (1.0 - eye_s)) ** 2).mean()
                        loss_main = (loss_ce + 0.30 * loss_nce + 0.30 * loss_pos + 0.10 * loss_slot_div) / grad_accum
                        log_extra = f" nce={loss_nce.item():.4f}"
                    else:
                        s_norm = F.normalize(out["enc_mem"], dim=-1)
                        sim_s = torch.bmm(s_norm, s_norm.transpose(1, 2))
                        eye_s = torch.eye(model.k_mem, device=device).unsqueeze(0)
                        loss_slot_div = ((sim_s * (1.0 - eye_s)) ** 2).mean()
                        # Prefix-Suffix Semantic Conservation: B(h_t) + S(y_{>=t}) == phi(M)
                        dec_lens = out["dec_lens"]
                        B_bs, L = out["dec_in"].shape
                        valid_cut = torch.zeros(B_bs, L, device=device)
                        term_mask = torch.zeros(B_bs, L, device=device)
                        for i in range(B_bs):
                            li = int(dec_lens[i].item())
                            if li > 1:
                                valid_cut[i, : li - 1] = 1.0
                            term_mask[i, max(0, li - 1)] = 1.0

                        tgt_ids_clean = t_ids
                        s_seq = model.suffix_embeds(tgt_ids_clean, dec_lens)
                        target_m = out["phi_tgt"].detach()
                        b_seq = out["b_seq"]

                        loss_cons = (((b_seq + s_seq - target_m.unsqueeze(1)) ** 2).mean(dim=-1) * valid_cut).sum() / valid_cut.sum().clamp(min=1.0)
                        loss_term = (((b_seq - target_m.unsqueeze(1)) ** 2).mean(dim=-1) * term_mask).sum() / term_mask.sum().clamp(min=1.0)
                        loss_start = (b_seq[:, 0] ** 2).mean()

                        pref_bow_l = compute_masked_bow_nll(model, b_seq, tgt_ids_clean, dec_lens, is_suffix=False)
                        suf_bow_l = compute_masked_bow_nll(model, s_seq, tgt_ids_clean, dec_lens, is_suffix=True)

                        loss_main = (
                            loss_ce
                            + 0.30 * loss_nce
                            + 0.30 * loss_pos
                            + 0.10 * loss_slot_div
                            + 0.60 * loss_cons
                            + 0.40 * loss_term
                            + 0.20 * loss_start
                            + 0.08 * (pref_bow_l + suf_bow_l)
                        ) / grad_accum
                        log_extra = f" nce={loss_nce.item():.4f} cons={loss_cons.item():.4f}"

            if torch.isfinite(loss_main):
                loss_main.backward()

            # Hard negative separation every 3 steps for thought encoder variants
            if variant in ("bart_timer", "dtm_rspd") and step % 3 == 0:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    na_phi, _ = model.encode_thought(ena["input_ids"].to(device), ena["attention_mask"].to(device))
                    nb_phi, _ = model.encode_thought(enb["input_ids"].to(device), enb["attention_mask"].to(device))
                    hn_cos = (F.normalize(na_phi, dim=-1) * F.normalize(nb_phi, dim=-1)).sum(dim=-1)
                    loss_hn = 0.35 * F.relu(hn_cos - 0.30).mean() / grad_accum
                if torch.isfinite(loss_hn):
                    loss_hn.backward()

            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(stage1_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if step % 500 == 0 or step == len(loader):
                print(f"[{variant} S1 Ep {ep}/{epochs} Step {step}/{len(loader)}] ce={loss_ce.item():.4f}{log_extra} t={time.time()-t0:.1f}s", flush=True)
                last_metrics = {"ce": float(loss_ce.item()), "elapsed_s": round(time.time() - t0, 1)}

        save_checkpoint(model, out_dir, {"variant": variant, "epoch": ep, "total_params": total_params, **last_metrics})

    # Stage 2: Train Bilinear Antisymmetric Area Doob Lookahead for dtm_rspd ONLY
    if variant == "dtm_rspd" and stage2_steps > 0:
        # Auto-calibrate s_scale on trained Stage 1 B(h_t) so std(s_scale * u^T A v) ~ 0.15 across random planes!
        model.eval()
        train_ds.set_epoch(epochs + 1)
        cal_iter = iter(loader)
        raw_s_samples = []
        with torch.no_grad():
            for _ in range(min(24, len(loader))):
                try:
                    _, et_cal, _, _ = next(cal_iter)
                except StopIteration:
                    break
                tc_ids, tc_m = et_cal["input_ids"].to(device), et_cal["attention_mask"].to(device)
                lbl_c = tc_ids.clone()
                lbl_c[tc_m == 0] = -100
                dec_c = shift_tokens_right(lbl_c, model.pad_token_id, model.decoder_start_token_id)
                b_c, _ = model.prefix_beliefs(dec_c)
                _, _, A_c = prefix_area_tensors(b_c.float(), tc_m.float())
                uc, vc = sample_orthonormal_planes(tc_ids.size(0), model.d_sem, device)
                sc = torch.einsum("bd,bde,be->b", uc, A_c, vc)
                raw_s_samples.append(sc)
        if raw_s_samples:
            all_sc = torch.cat(raw_s_samples, dim=0)
            sigma_s = max(1e-5, float(all_sc.std().item()))
            cal_scale = min(500.0, max(1.0, 0.15 / sigma_s))
            model.s_scale.fill_(cal_scale)
            print(f"[dtm_rspd Calibration] raw sigma_s={sigma_s:.6f} -> registered s_scale={cal_scale:.2f}", flush=True)

        print(f"\n[dtm_rspd Stage 2] Training Bilinear Doob Lookahead for {stage2_steps} steps...", flush=True)
        for p in model.parameters():
            p.requires_grad_(False)
        s2_params = list(model.fut_area_net.parameters()) + list(model.tau_net.parameters())
        for p in s2_params:
            p.requires_grad_(True)
        opt_s2 = torch.optim.AdamW(s2_params, lr=1.5e-3, weight_decay=1e-4)

        train_ds.set_epoch(epochs + 1)
        s2_iter = iter(loader)
        model.eval()
        model.fut_area_net.train()
        model.tau_net.train()

        for s2_step in range(1, stage2_steps + 1):
            try:
                es, et, _, _ = next(s2_iter)
            except StopIteration:
                train_ds.set_epoch(epochs + 1 + s2_step)
                s2_iter = iter(loader)
                es, et, _, _ = next(s2_iter)

            s_ids, s_m = es["input_ids"].to(device), es["attention_mask"].to(device)
            t_ids, t_m = et["input_ids"].to(device), et["attention_mask"].to(device)
            # Keep small batch slice (<= 6) for dense d_sem x d_sem area & Top-32 Doob backup
            s_ids, s_m = s_ids[:6], s_m[:6]
            t_ids, t_m = t_ids[:6], t_m[:6]
            B_r, L_r = t_ids.shape

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                phi_src, enc_src = model.encode_thought(s_ids, s_m)
                labels = t_ids.clone()
                labels[t_m == 0] = -100
                dec_in = shift_tokens_right(labels, model.pad_token_id, model.decoder_start_token_id)
                b_seq, h_pref = model.prefix_beliefs(dec_in)
                b_seq = b_seq.float()
                h_pref = h_pref.float()
                phi_f = phi_src.float()

                mask = t_m.float()
                is_term = torch.zeros_like(mask)
                lens = mask.sum(dim=1).long()
                for i in range(B_r):
                    is_term[i, max(0, int(lens[i].item()) - 1)] = 1.0

                A_past, delta_t, A_total = prefix_area_tensors(b_seq, mask)
                r_all = phi_f.unsqueeze(1) - b_seq
                A_cross = 0.5 * (delta_t.unsqueeze(-1) * r_all.unsqueeze(-2) - r_all.unsqueeze(-1) * delta_t.unsqueeze(-2))
                A_rem_target = A_total.unsqueeze(1) - A_past - A_cross

                # Base decoder probabilities P_0(w | h_t, R_t)
                dec_mask = torch.ones(B_r, model.k_mem, device=device, dtype=s_m.dtype) if model.bottleneck_only else s_m
                dec_out = model.bart.model.decoder(
                    input_ids=dec_in,
                    encoder_hidden_states=enc_src,
                    encoder_attention_mask=dec_mask,
                ).last_hidden_state.float()
                gate = model.res_gate(torch.cat([dec_out, r_all], dim=-1).to(enc_src.dtype)).float()
                dec_mod = dec_out.to(enc_src.dtype) + gate.to(enc_src.dtype) * model.res_to_dec(r_all.to(enc_src.dtype))
                logits0 = (model.bart.lm_head(dec_mod) + model.bart.final_logits_bias).float()
                top_logits, top_ids = torch.topk(logits0[:, :-1], 24, dim=-1)
                p0_top = F.softmax(top_logits, dim=-1)  # (B, L-1, 24)

            P_fac, Q_fac, tau_eff = model.predict_fut_area_factors(h_pref, r_all)
            A_fut_pred = torch.einsum("blrd,blre->blde", P_fac, Q_fac)
            A_fut_pred = 0.5 * (A_fut_pred - A_fut_pred.transpose(-1, -2)) * (1.0 - is_term).unsqueeze(-1).unsqueeze(-1)

            valid_step = mask[:, :-1]
            # Mean per-entry MSE scaled gently by d_sem (~0.05-0.3 range) so Doob Bellman loss is balanced
            loss_tens = (((A_fut_pred[:, :-1] - A_rem_target[:, :-1]) ** 2).mean(dim=(-1, -2)) * valid_step).sum() / valid_step.sum().clamp(min=1.0)
            loss_tens = loss_tens * float(model.d_sem)

            # Random orthogonal plane Doob Bellman consistency on Top-24 candidates
            u_raw, v_raw = sample_orthonormal_planes(B_r, model.d_sem, device)
            s_total = model.s_scale * torch.einsum("bd,bde,be->b", u_raw, A_total, v_raw)
            s_past_all = torch.einsum("bd,blde,be->bl", u_raw, A_past, v_raw)
            s_hat_all, _ = model.predict_s_hat_from_state(
                s_past_all,
                delta_t,
                r_all,
                h_pref,
                u_raw.unsqueeze(1).expand(B_r, L_r, -1),
                v_raw.unsqueeze(1).expand(B_r, L_r, -1),
                is_terminal=is_term,
            )
            c_z_hat = s_hat_all[:, 0]  # per-thought predicted root mean -> H(h_0) == 0 identically!
            tau_masked = model.base_tau + (tau_eff - model.base_tau) * (1.0 - is_term)
            H_pred = torch.tanh((s_hat_all - c_z_hat.unsqueeze(1)) / tau_masked)

            # Sample up to 24 active prefix steps for exact 1-step Top-24 Doob Bellman backup
            b_idx, t_idx = torch.where(valid_step > 0)
            if b_idx.numel() > 24:
                perm = torch.randperm(b_idx.numel(), device=device)[:24]
                b_idx, t_idx = b_idx[perm], t_idx[perm]
            loss_doob = loss_tens.new_zeros(())
            if b_idx.numel() > 0:
                N_p = b_idx.numel()
                cand_ids = top_ids[b_idx, t_idx]  # (N_p, 24)
                with torch.no_grad():
                    cand_emb = model.bart.model.shared(cand_ids) * model.embed_scale
                    cand_x = F.gelu(model.pref_in(cand_emb.float())).reshape(N_p * 24, 1, -1)
                    h_cur = h_pref[b_idx, t_idx]  # (N_p, 256)
                    h_exp = h_cur.unsqueeze(1).expand(-1, 24, -1).reshape(1, N_p * 24, -1).contiguous()
                    _, h_after = model.prefix_gru(cand_x, h_exp)
                    h_after = h_after.squeeze(0).reshape(N_p, 24, -1)
                    b_cur = b_seq[b_idx, t_idx].unsqueeze(1)
                    b_after = model.belief_head(h_after)
                    a_step = b_after - b_cur
                    d_prev = delta_t[b_idx, t_idx].unsqueeze(1)
                    d_after = d_prev + a_step
                    r_after = phi_f[b_idx].unsqueeze(1) - b_after
                    u_p = u_raw[b_idx].unsqueeze(1)
                    v_p = v_raw[b_idx].unsqueeze(1)
                    s_past_next = s_past_all[b_idx, t_idx].unsqueeze(1) + 0.5 * (
                        (d_prev * u_p).sum(-1) * (a_step * v_p).sum(-1)
                        - (d_prev * v_p).sum(-1) * (a_step * u_p).sum(-1)
                    )
                    is_eos_next = (cand_ids == model.eos_token_id).float()

                s_next, tau_next = model.predict_s_hat_from_state(
                    s_past_next,
                    d_after,
                    r_after,
                    h_after,
                    u_p.expand(N_p, 24, -1),
                    v_p.expand(N_p, 24, -1),
                    is_terminal=is_eos_next,
                )
                tau_next = model.base_tau + (tau_next - model.base_tau) * (1.0 - is_eos_next)
                H_children = torch.tanh((s_next - c_z_hat[b_idx].unsqueeze(1)) / tau_next)
                p0_flat = p0_top[b_idx, t_idx]
                doob_rhs = (p0_flat * H_children).sum(dim=-1)
                H_lhs = H_pred[b_idx, t_idx]
                loss_doob = F.mse_loss(H_lhs, doob_rhs)

            # Trajectory terminal Monte Carlo target using empirical root-centered tau
            # Compare against actual batch mean (or c_z_hat) so batch variance drives non-zero viewpoint contrast!
            g_traj = torch.tanh((s_total - c_z_hat) / model.base_tau)
            # Root centering penalty: c_z_hat (predicted at h_0) should match average s_total for zero-mean Doob root!
            loss_root = ((c_z_hat - s_total.mean()) ** 2).mean()
            loss_mc = (((H_pred[:, :-1] - g_traj.unsqueeze(1)) ** 2) * valid_step).sum() / valid_step.sum().clamp(min=1.0)
            g_std_val = float(g_traj.std().item()) if g_traj.numel() > 1 else 0.0

            loss_s2 = 1.0 * loss_tens + 0.5 * loss_mc + 2.0 * loss_doob + 1.0 * loss_root
            if torch.isfinite(loss_s2):
                opt_s2.zero_grad(set_to_none=True)
                loss_s2.backward()
                torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
                opt_s2.step()

            if s2_step % 300 == 0 or s2_step == stage2_steps:
                print(
                    f"[dtm_rspd S2 Step {s2_step}/{stage2_steps}] tens={loss_tens.item():.4f} "
                    f"mc={loss_mc.item():.4f} doob={loss_doob.item():.4f} g_std={g_std_val:.3f} t={time.time()-t0:.1f}s",
                    flush=True,
                )
                last_metrics.update({"s2_tens": float(loss_tens.item()), "s2_doob": float(loss_doob.item()), "s2_g_std": round(g_std_val, 4), "elapsed_s": round(time.time() - t0, 1)})

        save_checkpoint(model, out_dir, {"variant": variant, "epoch": epochs, "stage2_steps": stage2_steps, "total_params": total_params, **last_metrics})

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"variant": variant, "total_params": total_params, "trainable_params": trainable_params, **last_metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bart_std", "bart_coverage", "bart_timer", "dtm_rspd"],
        choices=["bart_std", "bart_coverage", "bart_timer", "dtm_rspd"],
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples_per_epoch", type=int, default=32000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=3)
    parser.add_argument("--stage2_steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--stage2_only", action="store_true", help="Skip Stage 1 if checkpoint exists and train Stage 2")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-minute sanity run across all models")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.samples_per_epoch = 120
        args.stage2_steps = 20

    root = Path(__file__).parent
    summary = {}
    for variant in args.models:
        summary[variant] = train_single_model(
            root,
            variant=variant,
            epochs=args.epochs,
            samples_per_epoch=args.samples_per_epoch,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            stage2_steps=args.stage2_steps,
            seed=args.seed,
            stage2_only=args.stage2_only,
        )
    out_path = root / ("smoke_train_summary.json" if args.smoke else "paper_final_train_summary.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
