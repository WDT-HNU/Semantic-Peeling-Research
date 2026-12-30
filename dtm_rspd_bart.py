"""Pure-BART Continuous DTM-RSPD and Controlled Iso-Backbone Baselines.

Zero external BGE encoder mixing: all models share the exact `facebook/bart-base` (139.4M)
backbone, tokenizer, and training data budget on StrictPara_EN_Mega.

Models implemented:
  1. ContinuousDTMRSPDBart:
     - Thought encoder E(x) -> phi(M) in R^{d_sem} via pooled BART Encoder (contrastive + PAWS hard-neg).
     - Strictly CAUSAL prefix listener B(h_t) in R^{d_sem} (reads ONLY generated target tokens y_{<=t},
       never peeking at source/M!) + training-only suffix listener S(y_{>t}) enforcing
       Prefix-Suffix Semantic Conservation: B(h_t) + S(y_{>t}) = phi(M) with self-supervised BoW isolation.
     - Generative residual coupling: BART decoder receives R_t = phi(M) - B(h_t) via residual gate.
     - Plane-free Bilinear Antisymmetric Area Lookahead (A_fut(h_t, R_t), tau_eff) with Top-K
       Doob-martingale reweighting P_+- (w | h_t, M, z) for complementary viewpoint generation.
  2. BARTCoverageBaseline:
     - Identical `facebook/bart-base` fine-tuned with explicit attention coverage vector
       c_t = sum_{j<t} alpha_j (Tu et al. 2016 / Mi et al. 2016) + coverage penalty.
  3. BARTTimerBaseline:
     - Identical architecture to ContinuousDTMRSPDBart except B(h_t) is replaced by a blind
       linear progress timer (t / T_est) * phi(M) to serve as the Reviewer Timer Control.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM


def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int) -> torch.Tensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted.masked_fill_(shifted == -100, pad_token_id)
    return shifted


def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def sample_orthonormal_planes(batch_size: int, d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.randn(batch_size, d, 2, device=device)
    u = F.normalize(raw[:, :, 0], dim=-1)
    proj = (raw[:, :, 1] * u).sum(dim=-1, keepdim=True) * u
    v = F.normalize(raw[:, :, 1] - proj, dim=-1)
    return u, v


class ContinuousDTMRSPDBart(nn.Module):
    """Pure-BART Continuous DTM-RSPD with Prefix-Suffix Conservation and Bilinear Doob Lookahead."""

    def __init__(
        self,
        bart_name: str = "facebook/bart-base",
        d_sem: int = 256,
        k_mem: int = 12,
        area_rank: int = 12,
        base_tau: float = 0.05,
        s_scale: float = 1.0,
        timer_ablation: bool = False,
        bottleneck_only: bool = True,
    ) -> None:
        super().__init__()
        self.bart = AutoModelForSeq2SeqLM.from_pretrained(bart_name, local_files_only=True, use_kernels=False)
        d_model = self.bart.config.d_model  # 768
        vocab_size = self.bart.config.vocab_size  # 50265
        self.d_model = d_model
        self.d_sem = d_sem
        self.k_mem = k_mem
        self.area_rank = area_rank
        self.base_tau = base_tau
        self.timer_ablation = timer_ablation
        self.bottleneck_only = bottleneck_only
        self.register_buffer("s_scale", torch.tensor(float(s_scale), dtype=torch.float32))
        self.pad_token_id = self.bart.config.pad_token_id
        self.decoder_start_token_id = self.bart.config.decoder_start_token_id
        self.eos_token_id = self.bart.config.eos_token_id
        self.embed_scale = math.sqrt(d_model) if getattr(self.bart.config, "scale_embedding", False) else 1.0

        # 1. Competitive Slot-Softmax Thought Bottleneck E(X) -> S in R^{k_mem x d_model}, phi(M) in R^{d_sem}
        #    Initialized from smooth positional pooling in native BART encoder coordinates, refined via
        #    competitive softmax OVER SLOTS (Locatello et al. 2020) so tokens partition cleanly across slots.
        self.slot_norm_in = nn.LayerNorm(d_model)
        self.slot_norm_s = nn.LayerNorm(d_model)
        self.slot_q = nn.Linear(d_model, d_model)
        self.slot_k = nn.Linear(d_model, d_model)
        self.slot_v = nn.Linear(d_model, d_model)
        self.slot_gru = nn.GRUCell(d_model, d_model)
        self.slot_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.slot_out_norm = nn.LayerNorm(d_model)
        self.slot_alpha = nn.Parameter(torch.tensor(0.25))
        self.thought_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_sem),
        )

        # 2. Strictly CAUSAL prefix listener B(h_t) reading ONLY target prefix tokens y_{<=t}
        #    Single-layer GRU ensures h_seq[:, t] is the exact Markovian state for 1-step Doob backup.
        self.pref_in = nn.Linear(d_model, 256)
        self.prefix_gru = nn.GRU(256, 256, num_layers=1, batch_first=True)
        self.belief_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, d_sem),
        )

        # 3. Training-only suffix listener S(y_{>t}) for Prefix-Suffix Conservation B(h_t)+S(y_{>t})=phi(M)
        self.suf_in = nn.Linear(d_model, 256)
        self.suffix_gru = nn.GRU(256, 256, num_layers=1, batch_first=True)
        self.suffix_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, d_sem),
        )
        # Parameter-efficient tied BoW projection onto frozen BART embedding table (~0.15M params vs 19.3M)
        self.pref_bow_proj = nn.Linear(d_sem, d_model)
        self.suf_bow_proj = nn.Linear(d_sem, d_model)

        # 4. Generative residual conditioning: maps R_t = phi(M) - B(h_t) into BART decoder output space
        self.res_to_dec = nn.Sequential(
            nn.Linear(d_sem, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.res_gate = nn.Sequential(
            nn.Linear(d_model + d_sem, 1),
            nn.Sigmoid(),
        )

        # 5. Bilinear Antisymmetric Area Lookahead (plane-free future tensor A_fut(h_t, R_t) + tau_eff)
        self.fut_area_net = nn.Sequential(
            nn.Linear(256 + d_sem, 256),
            nn.GELU(),
            nn.Linear(256, 2 * area_rank * d_sem),
        )
        nn.init.normal_(self.fut_area_net[-1].weight, std=0.01)
        nn.init.zeros_(self.fut_area_net[-1].bias)
        self.tau_net = nn.Sequential(
            nn.Linear(256 + d_sem, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def slots_to_phi(self, slots: torch.Tensor) -> torch.Tensor:
        pooled = slots.mean(dim=1)
        return F.normalize(self.thought_proj(pooled), dim=-1) * math.sqrt(self.d_sem / 16.0)

    def encode_thought(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_out = self.bart.model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        B, L, D = enc_out.shape
        K = self.k_mem

        # Smooth Gaussian-window initialization directly in native BART encoder coordinates
        lens = attention_mask.sum(dim=1).float().clamp(min=1.0)
        t_pos = torch.arange(L, device=enc_out.device, dtype=torch.float32).view(1, 1, L) / lens.view(B, 1, 1)
        s_pos = ((torch.arange(K, device=enc_out.device, dtype=torch.float32).view(1, K, 1) + 0.5) / float(K))
        sigma = max(0.05, 1.0 / float(K))
        win = torch.exp(-0.5 * ((t_pos - s_pos) / sigma) ** 2) * attention_mask.unsqueeze(1).float()
        win = win / win.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        slots_init = torch.bmm(win.to(enc_out.dtype), enc_out)  # (B, K, D)

        # 2-step competitive Slot Attention (softmax OVER SLOTS dimension)
        inputs_n = self.slot_norm_in(enc_out)
        k_proj = self.slot_k(inputs_n)  # (B, L, D)
        v_proj = self.slot_v(inputs_n)  # (B, L, D)
        slots_r = slots_init
        last_attn = win  # (B, K, L)
        scale = math.sqrt(D)
        src_m_f = attention_mask.unsqueeze(1).float()  # (B, 1, L)
        for _ in range(2):
            q_proj = self.slot_q(self.slot_norm_s(slots_r))  # (B, K, D)
            # Score (B, K, L) -> softmax over K (dim=1) so tokens compete across slots!
            logits = torch.bmm(q_proj, k_proj.transpose(1, 2)) / scale
            attn = F.softmax(logits.float(), dim=1) * src_m_f  # (B, K, L)
            last_attn = attn
            attn_norm = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            updates = torch.bmm(attn_norm.to(v_proj.dtype), v_proj)
            slots_next = self.slot_gru(updates.reshape(B * K, D), slots_r.reshape(B * K, D)).reshape(B, K, D)
            slots_r = slots_next + self.slot_mlp(self.slot_norm_s(slots_next))

        slots = slots_init + torch.tanh(self.slot_alpha) * self.slot_out_norm(slots_r - slots_init)
        phi = self.slots_to_phi(slots)
        mem = slots if self.bottleneck_only else enc_out
        if return_attn:
            alpha_w = torch.abs(torch.tanh(self.slot_alpha)).detach()
            eff_attn = (1.0 - alpha_w) * win + alpha_w * last_attn
            return phi, mem, eff_attn
        return phi, mem

    def prefix_beliefs(self, dec_input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal prefix listener over target decoder inputs dec_input_ids (starts with decoder_start_token_id)."""
        with torch.no_grad():
            emb = self.bart.model.shared(dec_input_ids) * self.embed_scale
        x = F.gelu(self.pref_in(emb))
        h_seq, _ = self.prefix_gru(x)
        b_seq = self.belief_head(h_seq)
        return b_seq, h_seq

    def bow_logits(self, vec: torch.Tensor, is_suffix: bool = False) -> torch.Tensor:
        proj = self.suf_bow_proj(vec) if is_suffix else self.pref_bow_proj(vec)
        return F.linear(proj, self.bart.model.shared.weight.detach())

    def suffix_embeds(self, tgt_ids: torch.Tensor, tgt_lens: torch.Tensor) -> torch.Tensor:
        """Vectorized reversed suffix GRU encoding y_{>=t} (unemitted suffix tokens at decoder step t)."""
        B, L = tgt_ids.shape
        rev_ids = torch.full_like(tgt_ids, self.pad_token_id)
        for i in range(B):
            li = int(tgt_lens[i].item())
            rev_ids[i, :li] = torch.flip(tgt_ids[i, :li], dims=[0])
        with torch.no_grad():
            emb = self.bart.model.shared(rev_ids) * self.embed_scale
        x_rev = F.gelu(self.suf_in(emb))
        h_rev, _ = self.suffix_gru(x_rev)
        s_rev = self.suffix_head(h_rev)

        t_grid = torch.arange(L, device=tgt_ids.device).unsqueeze(0)
        valid = t_grid < tgt_lens.unsqueeze(1)
        gather_idx = (tgt_lens.unsqueeze(1) - 1 - t_grid).clamp(min=0)
        out = s_rev.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, self.d_sem))
        return out * valid.unsqueeze(-1).to(out.dtype)

    def forward_train(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        phi_src, enc_src = self.encode_thought(src_ids, src_mask)
        phi_tgt, _ = self.encode_thought(tgt_ids, tgt_mask)

        # Prepare decoder inputs & clean length
        labels = tgt_ids.clone()
        labels[tgt_mask == 0] = -100
        dec_in = shift_tokens_right(labels, self.pad_token_id, self.decoder_start_token_id)
        dec_lens = tgt_mask.sum(dim=1).long()  # includes trailing </s>

        b_seq, h_pref = self.prefix_beliefs(dec_in)
        B, L = dec_in.shape

        if self.timer_ablation:
            # Reviewer control: blind linear progress timer replacing prefix semantic listener
            t_idx = torch.arange(L, device=dec_in.device, dtype=phi_tgt.dtype).unsqueeze(0)
            frac = (t_idx / dec_lens.clamp(min=2).unsqueeze(1).to(phi_tgt.dtype)).clamp(0.0, 1.0)
            b_used = frac.unsqueeze(-1) * phi_src.unsqueeze(1)
            r_seq = phi_src.unsqueeze(1) - b_used
        else:
            b_used = b_seq
            r_seq = phi_src.unsqueeze(1) - b_used

        if self.bottleneck_only:
            dec_mask = torch.ones(B, self.k_mem, device=dec_in.device, dtype=src_mask.dtype)
        else:
            dec_mask = src_mask

        dec_out = self.bart.model.decoder(
            input_ids=dec_in,
            encoder_hidden_states=enc_src,
            encoder_attention_mask=dec_mask,
        ).last_hidden_state

        # Residual-gated conditioning before LM head so decoder directly relies on R_t
        gate = self.res_gate(torch.cat([dec_out, r_seq], dim=-1))
        dec_mod = dec_out + gate * self.res_to_dec(r_seq)
        logits = self.bart.lm_head(dec_mod) + self.bart.final_logits_bias

        # Return attention weights inside forward_train dict for optional entropy/diversity regularizer
        res_dict = {
            "logits": logits,
            "labels": labels,
            "dec_in": dec_in,
            "dec_lens": dec_lens,
            "phi_src": phi_src,
            "phi_tgt": phi_tgt,
            "b_seq": b_seq,
            "h_pref": h_pref,
            "r_seq": r_seq,
            "gate": gate,
            "enc_mem": enc_src,
        }
        return res_dict

    def decode_base_step(
        self,
        dec_in_step: torch.Tensor,
        enc_src: torch.Tensor,
        src_mask: torch.Tensor,
        r_t: torch.Tensor,
        past_key_values=None,
    ):
        dec_mask = torch.ones(enc_src.size(0), self.k_mem, device=enc_src.device, dtype=src_mask.dtype) if self.bottleneck_only else src_mask
        dec_res = self.bart.model.decoder(
            input_ids=dec_in_step,
            encoder_hidden_states=enc_src,
            encoder_attention_mask=dec_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        dec_out = dec_res.last_hidden_state[:, -1, :]
        gate = self.res_gate(torch.cat([dec_out, r_t], dim=-1))
        dec_mod = dec_out + gate * self.res_to_dec(r_t)
        logits = self.bart.lm_head(dec_mod) + self.bart.final_logits_bias
        return logits, dec_res.past_key_values

    def predict_fut_area_factors(self, h_pref: torch.Tensor, r_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([h_pref, r_state], dim=-1)
        pq = self.fut_area_net(inp).view(*h_pref.shape[:-1], 2, self.area_rank, self.d_sem)
        # Keep tau strictly bounded in [base_tau, base_tau + 0.12] so viewpoint gate never saturates to flat 0
        tau_eff = self.base_tau + 0.12 * torch.sigmoid(self.tau_net(inp)).squeeze(-1)
        return pq[..., 0, :, :], pq[..., 1, :, :], tau_eff

    def predict_s_hat_from_state(
        self,
        s_past: torch.Tensor,
        delta_t: torch.Tensor,
        r_state: torch.Tensor,
        h_pref: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        is_terminal: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        du = (delta_t * u).sum(dim=-1)
        dv = (delta_t * v).sum(dim=-1)
        ru = (r_state * u).sum(dim=-1)
        rv = (r_state * v).sum(dim=-1)
        s_cross = 0.5 * (du * rv - dv * ru)
        P_fac, Q_fac, tau_eff = self.predict_fut_area_factors(h_pref, r_state)
        pu = (P_fac * u.unsqueeze(-2)).sum(dim=-1)
        pv = (P_fac * v.unsqueeze(-2)).sum(dim=-1)
        qu = (Q_fac * u.unsqueeze(-2)).sum(dim=-1)
        qv = (Q_fac * v.unsqueeze(-2)).sum(dim=-1)
        s_fut = (pu * qv - pv * qu).sum(dim=-1) * (1.0 - is_terminal)
        return self.s_scale * (s_past + s_cross + s_fut), tau_eff

    @torch.no_grad()
    def generate_paired_views(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        tokenizer,
        lam: float = 0.75,
        top_k_cand: int = 32,
        temperature: float = 0.85,
        max_new_tokens: int = 96,
        seed: int = 42,
        crn: bool = False,
    ) -> dict[str, list[str]]:
        """Generate paired complementary realizations (+z, -z) for a batch of source sentences."""
        self.eval()
        device = src_ids.device
        B = src_ids.size(0)
        phi_src, enc_src = self.encode_thought(src_ids, src_mask)
        gen_plane = torch.Generator(device=device).manual_seed(seed)
        raw = torch.randn(B, self.d_sem, 2, generator=gen_plane, device=device)
        u = F.normalize(raw[:, :, 0], dim=-1)
        v = F.normalize(raw[:, :, 1] - (raw[:, :, 1] * u).sum(dim=-1, keepdim=True) * u, dim=-1)

        def decode_sign(sign: int) -> list[str]:
            step_seed = seed + 99991 if crn else seed + 99991 + (sign + 2) * 1009
            step_gen = torch.Generator(device=device).manual_seed(step_seed)
            cur_tok = torch.full((B, 1), self.decoder_start_token_id, dtype=torch.long, device=device)
            past_kv = None
            h_pref = None
            seqs = [[] for _ in range(B)]
            finished = torch.zeros(B, dtype=torch.bool, device=device)

            # Initialize prefix listener at </s>/<bos> decoder start
            emb0 = self.bart.model.shared(cur_tok) * self.embed_scale
            _, h_pref = self.prefix_gru(F.gelu(self.pref_in(emb0)), h_pref)  # (2, B, 256)
            b_cur = self.belief_head(h_pref[-1])
            b_zero = b_cur.clone()
            delta_cur = torch.zeros_like(b_cur)
            s_past_cur = torch.zeros(B, device=device, dtype=b_cur.dtype)
            c_z = None
            if sign != 0:
                s_root, _ = self.predict_s_hat_from_state(
                    s_past_cur, delta_cur, phi_src - b_cur, h_pref[-1], u, v, is_terminal=0.0
                )
                c_z = s_root

            for step_idx in range(max_new_tokens):
                r_t = phi_src - b_cur
                logits, past_kv = self.decode_base_step(cur_tok, enc_src, src_mask, r_t, past_kv)
                if step_idx == 0:
                    logits[:, self.eos_token_id] = -1e4
                logits = logits / max(1e-3, temperature)
                top_logits, top_ids = torch.topk(logits, top_k_cand, dim=-1)
                p0_top = F.softmax(top_logits.float(), dim=-1)

                if sign == 0 or lam <= 0.0:
                    probs = p0_top
                else:
                    s_cur, tau_cur = self.predict_s_hat_from_state(
                        s_past_cur, delta_cur, r_t, h_pref[-1], u, v, is_terminal=0.0
                    )
                    H_cur = torch.tanh((s_cur - c_z) / tau_cur)  # (B,)

                    # Evaluate prefix_gru 1-step forward on Top-K candidate tokens
                    cand_emb = self.bart.model.shared(top_ids) * self.embed_scale
                    cand_x = F.gelu(self.pref_in(cand_emb)).reshape(B * top_k_cand, 1, -1)
                    h_exp = h_pref.unsqueeze(2).expand(1, B, top_k_cand, -1).reshape(1, B * top_k_cand, -1).contiguous()
                    _, h_next = self.prefix_gru(cand_x, h_exp)
                    h_next_top = h_next[-1].reshape(B, top_k_cand, -1)
                    b_after = self.belief_head(h_next_top)
                    a_step = b_after - b_cur.unsqueeze(1)
                    d_after = delta_cur.unsqueeze(1) + a_step
                    r_after = phi_src.unsqueeze(1) - b_after
                    s_past_next = s_past_cur.unsqueeze(1) + 0.5 * (
                        (delta_cur * u).sum(-1, keepdim=True) * (a_step * v.unsqueeze(1)).sum(-1)
                        - (delta_cur * v).sum(-1, keepdim=True) * (a_step * u.unsqueeze(1)).sum(-1)
                    )
                    is_eos_next = (top_ids == self.eos_token_id).float()
                    s_next, tau_next = self.predict_s_hat_from_state(
                        s_past_next,
                        d_after,
                        r_after,
                        h_next_top,
                        u.unsqueeze(1).expand(B, top_k_cand, -1),
                        v.unsqueeze(1).expand(B, top_k_cand, -1),
                        is_terminal=is_eos_next,
                    )
                    tau_next = self.base_tau + (tau_next - self.base_tau) * (1.0 - is_eos_next)
                    H_next = torch.tanh((s_next - c_z.unsqueeze(1)) / tau_next)
                    ratio = torch.clamp(
                        (1.0 + sign * lam * H_next) / torch.clamp(1.0 + sign * lam * H_cur.unsqueeze(1), min=0.05),
                        min=1e-4,
                    )
                    probs = p0_top * ratio
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                chosen_local = torch.multinomial(probs, 1, generator=step_gen).squeeze(-1)
                nxt_tok = top_ids.gather(1, chosen_local.unsqueeze(1)).squeeze(1)

                for i in range(B):
                    if not finished[i]:
                        tid = int(nxt_tok[i].item())
                        if tid == self.eos_token_id:
                            finished[i] = True
                        else:
                            seqs[i].append(tid)
                if finished.all():
                    break

                cur_tok = nxt_tok.unsqueeze(1)
                emb_nxt = self.bart.model.shared(cur_tok) * self.embed_scale
                _, h_pref = self.prefix_gru(F.gelu(self.pref_in(emb_nxt)), h_pref)
                b_nxt = self.belief_head(h_pref[-1])
                a_chosen = b_nxt - b_cur
                if sign != 0:
                    s_past_cur = s_past_cur + 0.5 * (
                        (delta_cur * u).sum(-1) * (a_chosen * v).sum(-1)
                        - (delta_cur * v).sum(-1) * (a_chosen * u).sum(-1)
                    )
                delta_cur = b_nxt - b_zero
                b_cur = b_nxt

            return [tokenizer.decode(s, skip_special_tokens=True).strip() for s in seqs]

        return {"pos": decode_sign(+1), "neg": decode_sign(-1), "base": decode_sign(0)}


class BARTCoverageBaseline(nn.Module):
    """Tu et al. (2016) / Mi et al. (2016) Attention Coverage Baseline on identical `facebook/bart-base`."""

    def __init__(self, bart_name: str = "facebook/bart-base") -> None:
        super().__init__()
        self.bart = AutoModelForSeq2SeqLM.from_pretrained(
            bart_name, local_files_only=True, use_kernels=False, attn_implementation="eager"
        )
        d_model = self.bart.config.d_model
        self.pad_token_id = self.bart.config.pad_token_id
        self.decoder_start_token_id = self.bart.config.decoder_start_token_id
        self.cov_proj = nn.Linear(d_model, d_model)
        self.cov_gate = nn.Linear(d_model * 2, 1)

    def forward_with_coverage(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        enc_src = self.bart.model.encoder(input_ids=src_ids, attention_mask=src_mask).last_hidden_state
        labels = tgt_ids.clone()
        labels[tgt_mask == 0] = -100
        dec_in = shift_tokens_right(labels, self.pad_token_id, self.decoder_start_token_id)

        dec_res = self.bart.model.decoder(
            input_ids=dec_in,
            encoder_hidden_states=enc_src,
            encoder_attention_mask=src_mask,
            output_attentions=True,
        )
        dec_out = dec_res.last_hidden_state
        # Average cross-attention over last decoder layer's heads -> (B, Lt, Ls)
        cross_attn = dec_res.cross_attentions[-1].mean(dim=1)
        cum_cov = torch.cumsum(cross_attn, dim=1) - cross_attn  # coverage BEFORE current step t
        # Remaining source coverage vector (1 - clamp(c_t, max=1)) weighted encoder states
        rem_weights = (1.0 - cum_cov.clamp(max=1.0)) * src_mask.unsqueeze(1).to(cum_cov.dtype)
        rem_ctx = torch.bmm(rem_weights, enc_src) / src_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(1).to(enc_src.dtype)

        # Coverage penalty loss: penalize excess cumulative attention > 1 and under-coverage at end
        over_cov = F.relu(cross_attn.sum(dim=1) - 1.0) * src_mask.to(cross_attn.dtype)
        under_cov = F.relu(1.0 - cross_attn.sum(dim=1)) * src_mask.to(cross_attn.dtype)
        loss_cov = (over_cov.mean() + 0.5 * under_cov.mean())

        g = torch.sigmoid(self.cov_gate(torch.cat([dec_out, rem_ctx], dim=-1)))
        dec_mod = dec_out + g * self.cov_proj(rem_ctx)
        logits = self.bart.lm_head(dec_mod) + self.bart.final_logits_bias
        return {
            "logits": logits,
            "labels": labels,
            "dec_out": dec_out,
            "rem_ctx": rem_ctx,
            "loss_cov": loss_cov,
        }
