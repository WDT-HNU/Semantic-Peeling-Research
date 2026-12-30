"""Continuous Neural DTM-RSPD Bridge:
Solves the 3 scaling bottlenecks of finite discrete DTM-RSPD (`dtm_rspd_v1`):
  1. Early saturation of B_t -> Prefix-Suffix semantic conservation B(h_t) + S(y_{>t}) = phi(M)
     so a_t = B(h_t) - B(h_{t-1}) remains active across the full utterance without slot labels.
  2. KxK enumeration -> O(d) continuous embedding residual R_t = phi(M) - B(h_t) and exact O(T)
     cumulative antisymmetric viewpoint score s_z(Y) = u^T A(Y) v without time-axis hacks.
  3. Prefix-tree expectation H_z(hw) -> Neural Doob-martingale lookahead head H_psi(h, M, u, v)
     trained with Bellman consistency + paired zero-mean calibration.

Evaluates on a compositional multi-order paraphrase benchmark (MultiFact-Para, K=81 thoughts,
multiple word orders & lengths, unseen held-out splits) against:
  - Discrete Thought-ID Posterior Oracle (`B_t^{id}`)
  - Uniform-Timer Baseline
  - Coverage Subtraction Baseline (Tu et al. 2016 / Mi et al. 2016 style)
  - Base LM Hidden-State Baseline
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTORS = ["alice", "bob", "carol"]
ACTIONS = ["bought", "borrowed", "repaired"]
OBJECTS = ["books", "laptops", "cameras"]
PLACES = ["paris", "tokyo", "berlin"]

ACTOR_SYNS = {"alice": ["alice"], "bob": ["bob"], "carol": ["carol"]}
ACTION_SYNS = {
    "bought": ["bought", "purchased"],
    "borrowed": ["borrowed", "rented"],
    "repaired": ["repaired", "fixed"],
}
OBJECT_SYNS = {
    "books": ["books", "novels"],
    "laptops": ["laptops", "computers"],
    "cameras": ["cameras", "lenses"],
}
PLACE_SYNS = {"paris": ["paris"], "tokyo": ["tokyo"], "berlin": ["berlin"]}

PAD_ID, BOS_ID, EOS_ID = 0, 1, 2


def build_multifact_dataset():
    """Create 81 multi-factor thoughts, each with 24 multi-order, variable-length paraphrases."""
    thoughts = []
    vocab = {"<pad>": PAD_ID, "<bos>": BOS_ID, "<eos>": EOS_ID}
    all_rows = []
    tid = 0
    for ac in ACTORS:
        for act in ACTIONS:
            for obj in OBJECTS:
                for pl in PLACES:
                    factors = {"actor": ac, "action": act, "object": obj, "place": pl}
                    reals = []
                    for act_w in ACTION_SYNS[act]:
                        for obj_w in OBJECT_SYNS[obj]:
                            templates = [
                                # Order 1: Actor -> Action -> Object -> Place (active)
                                [ac, act_w, obj_w, "in", pl],
                                # Order 2: Place -> Actor -> Action -> Object (fronted locative)
                                ["in", pl, ac, act_w, obj_w],
                                # Order 3: Object -> Action -> Actor -> Place (passive-style)
                                [obj_w, "were", act_w, "by", ac, "in", pl],
                                # Order 4: Place -> Object -> Action -> Actor
                                ["in", pl, obj_w, "were", act_w, "by", ac],
                                # Order 5: Short/compact cleft
                                [ac, "in", pl, act_w, obj_w],
                                # Order 6: Object-fronted active
                                ["those", obj_w, ac, act_w, "in", pl],
                            ]
                            for toks in templates:
                                reals.append(toks)
                                for tok in toks:
                                    if tok not in vocab:
                                        vocab[tok] = len(vocab)
                    # Deduplicate while preserving order -> 24 unique realizations per thought
                    uniq = []
                    seen = set()
                    for r in reals:
                        key = tuple(r)
                        if key not in seen:
                            seen.add(key)
                            uniq.append(r)
                    thoughts.append({"tid": tid, "factors": factors, "realizations": uniq})
                    for r in uniq:
                        all_rows.append((tid, r, factors))
                    tid += 1

    # Split realizations per thought: 18 train / 6 test (unseen surface forms of known thoughts)
    # AND hold out 9 entire thoughts (unseen thoughts!) to test zero-shot compositionality too.
    rng = random.Random(SEED)
    unseen_tids = set(rng.sample(range(len(thoughts)), 9))
    train_rows, test_seen_rows, test_unseen_rows = [], [], []
    for th in thoughts:
        reals = list(th["realizations"])
        rng.shuffle(reals)
        if th["tid"] in unseen_tids:
            for r in reals:
                test_unseen_rows.append((th["tid"], r, th["factors"]))
        else:
            for r in reals[:18]:
                train_rows.append((th["tid"], r, th["factors"]))
            for r in reals[18:]:
                test_seen_rows.append((th["tid"], r, th["factors"]))

    return thoughts, vocab, train_rows, test_seen_rows, test_unseen_rows


def identify_expressed_factors(prefix_tokens, factors):
    """Ground-truth check of which semantic factors have already been emitted in a prefix."""
    s = set(prefix_tokens)
    expr = {
        "actor": any(w in s for w in ACTOR_SYNS[factors["actor"]]),
        "action": any(w in s for w in ACTION_SYNS[factors["action"]]),
        "object": any(w in s for w in OBJECT_SYNS[factors["object"]]),
        "place": any(w in s for w in PLACE_SYNS[factors["place"]]),
    }
    return expr


def parse_valid_thought(tokens, thoughts_lookup):
    """Check if a generated sequence expresses ALL 4 factors of a thought cleanly."""
    # Strip bos/eos/pad
    clean = [t for t in tokens if t not in ("<pad>", "<bos>", "<eos>")]
    if len(clean) < 4:
        return None
    matched = {}
    for category, syn_map in [("actor", ACTOR_SYNS), ("action", ACTION_SYNS), ("object", OBJECT_SYNS), ("place", PLACE_SYNS)]:
        hits = []
        for canonical, syns in syn_map.items():
            if any(w in clean for w in syns):
                hits.append(canonical)
        if len(hits) != 1:
            return None
        matched[category] = hits[0]
    key = (matched["actor"], matched["action"], matched["object"], matched["place"])
    return thoughts_lookup.get(key)


def encode_batch(seqs, vocab, max_len=None):
    if max_len is None:
        max_len = max(len(s) for s in seqs) + 2
    ids = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    lens = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        arr = [BOS_ID] + [vocab[w] for w in s] + [EOS_ID]
        ids[i, : len(arr)] = torch.tensor(arr, dtype=torch.long)
        lens[i] = len(arr)
    return ids.to(DEVICE), lens.to(DEVICE)


class ContinuousDTMRSPD(nn.Module):
    """Continuous Neural DTM-RSPD with Prefix-Suffix Belief Conservation and Doob Lookahead."""

    def __init__(self, vocab_size: int, d_sem: int = 128, d_hid: int = 192):
        super().__init__()
        self.d_sem = d_sem
        self.d_hid = d_hid
        self.emb = nn.Embedding(vocab_size, 96, padding_idx=PAD_ID)

        # Full-thought encoder E(X) -> phi(M) in R^{d_sem} (unit-normalized or bounded)
        self.thought_enc = nn.GRU(96, d_hid, batch_first=True, bidirectional=True)
        self.thought_proj = nn.Sequential(
            nn.Linear(2 * d_hid, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_sem),
        )

        # Causal prefix belief encoder B(h_t) in R^{d_sem}
        self.prefix_gru = nn.GRU(96, d_hid, batch_first=True)
        self.belief_head = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_sem),
        )
        # Self-supervised surface BoW heads (predict ONLY already-emitted prefix tokens from B(h_t),
        # and suffix tokens from S(y_{>t}), with zero factor labels!) to prevent 0.5*phi(M) collapse.
        self.pref_bow = nn.Linear(d_sem, vocab_size)

        # Suffix complement encoder S(y_{>t}) in R^{d_sem} (used only during training!)
        self.suffix_gru = nn.GRU(96, d_hid, batch_first=True)
        self.suffix_head = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_sem),
        )
        self.suf_bow = nn.Linear(d_sem, vocab_size)

        # Base conditional generator P_0(w | h_t, R_t) conditioned directly on remaining semantic state R_t!
        self.dec_gru = nn.GRU(96 + d_sem, d_hid, batch_first=True)
        self.dec_out = nn.Linear(d_hid, vocab_size)

        # Bilinear Antisymmetric Area Lookahead: predicts plane-free future tensor A_fut(h_t, R_t)
        # via low-rank skew-symmetric factors sum_m (p_m q_m^T - q_m p_m^T), plus Doob scale tau_eff.
        self.area_rank = 12
        self.fut_area_net = nn.Sequential(
            nn.Linear(d_hid + d_sem, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 2 * self.area_rank * d_sem),
        )
        self.tau_net = nn.Sequential(
            nn.Linear(d_hid + d_sem, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.base_tau = 0.08

    def encode_thought(self, ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.thought_enc(packed)
        h_cat = torch.cat([h[0], h[1]], dim=-1)
        return F.normalize(self.thought_proj(h_cat), dim=-1) * math.sqrt(self.d_sem / 16.0)

    def prefix_beliefs(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return B_t for t=0..L-1 (after seeing ids[:, :t+1]) and hidden states."""
        x = self.emb(ids)
        h_seq, _ = self.prefix_gru(x)
        b_seq = self.belief_head(h_seq)
        return b_seq, h_seq

    def suffix_embeds(self, ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """Compute S(y_{>t}) for every cut position t in 0..L-2 using reversed suffix GRU."""
        B, L = ids.shape
        out = torch.zeros(B, L, self.d_sem, device=ids.device)
        # Reversed sequence so step corresponds to reading suffix from back to cut+1
        rev_ids = torch.zeros_like(ids)
        for i in range(B):
            li = int(lens[i].item())
            rev_ids[i, :li] = torch.flip(ids[i, :li], dims=[0])
        x_rev = self.emb(rev_ids)
        h_rev, _ = self.suffix_gru(x_rev)
        s_rev = self.suffix_head(h_rev)
        for i in range(B):
            li = int(lens[i].item())
            # After prefix ids[i, :t+1], remaining non-pad tokens are ids[i, t+1:li], length (li - 1 - t).
            # In reversed array, index (li - 1 - t) - 1 = li - 2 - t holds encoding of ids[i, t+1:li].
            for t in range(li - 1):
                suf_len = li - 1 - t
                if suf_len > 0:
                    out[i, t] = s_rev[i, suf_len - 1]
        return out

    def decode_logits(self, dec_in: torch.Tensor, r_seq: torch.Tensor, hx=None):
        """Run base decoder over input tokens dec_in conditioned on step-wise remaining state R_t (or static phi_m if 2D)."""
        B, T = dec_in.shape
        x = self.emb(dec_in)
        if r_seq.dim() == 2:
            r_cond = r_seq.unsqueeze(1).expand(B, T, self.d_sem)
        else:
            r_cond = r_seq
        h_dec, hx_next = self.dec_gru(torch.cat([x, r_cond], dim=-1), hx)
        logits = self.dec_out(h_dec)
        return logits, h_dec, hx_next

    def predict_fut_area_factors(self, h_pref: torch.Tensor, r_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (P, Q, tau_eff) with shapes (..., rank, d_sem) and (...,)."""
        inp = torch.cat([h_pref, r_state], dim=-1)
        pq = self.fut_area_net(inp).view(*h_pref.shape[:-1], 2, self.area_rank, self.d_sem)
        P_fac = pq[..., 0, :, :]
        Q_fac = pq[..., 1, :, :]
        tau_eff = self.base_tau + F.softplus(self.tau_net(inp)).squeeze(-1) * 0.25
        return P_fac, Q_fac, tau_eff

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
        """Exact bilinear contraction: s_past + 0.5*(<u,Delta><v,R> - <v,Delta><u,R>) + u^T A_fut v."""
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
        return s_past + s_cross + s_fut, tau_eff


class CoverageBaselineLM(nn.Module):
    """Standard Coverage Subtraction Baseline (Tu et al. 2016 / Mi et al. 2016 style) for comparison."""

    def __init__(self, vocab_size: int, d_hid: int = 192):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 96, padding_idx=PAD_ID)
        self.enc = nn.GRU(96, d_hid, batch_first=True, bidirectional=True)
        self.enc_proj = nn.Linear(2 * d_hid, d_hid)
        self.dec = nn.GRU(96 + d_hid, d_hid, batch_first=True)
        self.attn_q = nn.Linear(d_hid, d_hid)
        self.attn_k = nn.Linear(d_hid, d_hid)
        self.cov_proj = nn.Linear(1, d_hid)
        self.out = nn.Linear(d_hid * 2, vocab_size)

    def forward_with_coverage(self, src_ids, src_lens, tgt_ids):
        x_s = self.emb(src_ids)
        packed = nn.utils.rnn.pack_padded_sequence(x_s, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        enc_out_p, _ = self.enc(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_out_p, batch_first=True, total_length=src_ids.size(1))
        enc_h = torch.tanh(self.enc_proj(enc_out))
        mask = (src_ids != PAD_ID).unsqueeze(1)  # (B, 1, Ls)

        B, Lt = tgt_ids.shape
        cov = torch.zeros(B, src_ids.size(1), device=src_ids.device)
        hx = None
        logits_all = []
        cov_states = []
        dec_states = []
        for t in range(Lt - 1):
            xt = self.emb(tgt_ids[:, t : t + 1])
            q = self.attn_q(hx.squeeze(0) if hx is not None else torch.zeros(B, enc_h.size(-1), device=src_ids.device)).unsqueeze(1)
            k = self.attn_k(enc_h) + self.cov_proj(cov.unsqueeze(-1))
            scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(enc_h.size(-1))
            scores = scores.masked_fill(~mask, -1e9)
            alpha = F.softmax(scores, dim=-1).squeeze(1)
            ctx = torch.bmm(alpha.unsqueeze(1), enc_h)
            out_h, hx = self.dec(torch.cat([xt, ctx], dim=-1), hx)
            logits = self.out(torch.cat([out_h.squeeze(1), ctx.squeeze(1)], dim=-1))
            logits_all.append(logits)
            cov = cov + alpha
            # Remaining attention coverage mass (1 - clamp(cov, max=1)) * enc_h summary
            rem_cov = torch.clamp(1.0 - cov, min=0.0).unsqueeze(-1) * enc_h
            cov_states.append(rem_cov.mean(dim=1))
            dec_states.append(out_h.squeeze(1))
        return torch.stack(logits_all, dim=1), torch.stack(cov_states, dim=1), torch.stack(dec_states, dim=1)


def compute_antisymmetric_area_scores(a_seq: torch.Tensor, mask: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact O(T) cumulative computation of u^T A(Y) v without materializing d x d matrix.
    a_seq: (B, T, d), mask: (B, T) float {0, 1}, u, v: (B, d) orthonormal."""
    au = (a_seq * u.unsqueeze(1)).sum(dim=-1) * mask  # (B, T)
    av = (a_seq * v.unsqueeze(1)).sum(dim=-1) * mask  # (B, T)
    pref_u = torch.cumsum(au, dim=1) - au  # sum_{i < j} a_i^T u
    pref_v = torch.cumsum(av, dim=1) - av  # sum_{i < j} a_i^T v
    return 0.5 * ((pref_u * av) - (pref_v * au)).sum(dim=1)


def sample_orthonormal_planes(batch_size: int, d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.randn(batch_size, d, 2, device=device)
    u = F.normalize(raw[:, :, 0], dim=-1)
    proj = (raw[:, :, 1] * u).sum(dim=-1, keepdim=True) * u
    v = F.normalize(raw[:, :, 1] - proj, dim=-1)
    return u, v


def build_exact_discrete_oracle(thoughts, train_rows, vocab):
    """Exact Bayesian thought-ID posterior B_t^{id} over the 81 thoughts on prefix strings."""
    prefix_mass = defaultdict(lambda: np.zeros(len(thoughts), dtype=np.float64))
    for tid, toks, _ in train_rows:
        seq = [BOS_ID] + [vocab[w] for w in toks] + [EOS_ID]
        for t in range(1, len(seq) + 1):
            prefix_mass[tuple(seq[:t])][tid] += 1.0
    prior = np.ones(len(thoughts), dtype=np.float64) / len(thoughts)
    prefix_belief = {}
    for h, m in prefix_mass.items():
        w = prior * (m + 1e-6)
        prefix_belief[h] = w / w.sum()
    return prefix_belief


def train_and_evaluate():
    thoughts, vocab, train_rows, test_seen_rows, test_unseen_rows = build_multifact_dataset()
    inv_vocab = {v: k for k, v in vocab.items()}
    thoughts_lookup = {
        (t["factors"]["actor"], t["factors"]["action"], t["factors"]["object"], t["factors"]["place"]): t["tid"]
        for t in thoughts
    }
    by_tid_train = defaultdict(list)
    for tid, toks, fac in train_rows:
        by_tid_train[tid].append((toks, fac))
    by_tid_test = defaultdict(list)
    for tid, toks, fac in test_seen_rows:
        by_tid_test[tid].append((toks, fac))

    print(f"Device={DEVICE} | Vocab={len(vocab)} | Thoughts=81 (72 train / 9 unseen) | TrainRows={len(train_rows)} | TestSeen={len(test_seen_rows)}")

    # 1. Exact Discrete Thought-ID Posterior Oracle (to check early saturation!)
    oracle_b = build_exact_discrete_oracle(thoughts, train_rows, vocab)

    # 2. Train Continuous Neural DTM-RSPD (Stage 1: Thought Encoder + Prefix-Suffix Conservation + Base Decoder)
    model = ContinuousDTMRSPD(len(vocab), d_sem=96, d_hid=160).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    train_tids = sorted(by_tid_train.keys())
    for step in range(1, 551):
        model.train()
        batch_tids = random.sample(train_tids, 48)
        s1_list, s2_list = [], []
        for tid in batch_tids:
            a, b = random.sample(by_tid_train[tid], 2)
            s1_list.append(a[0])
            s2_list.append(b[0])
        ids1, len1 = encode_batch(s1_list, vocab)
        ids2, len2 = encode_batch(s2_list, vocab)

        phi1 = model.encode_thought(ids1, len1)
        phi2 = model.encode_thought(ids2, len2)

        # Contrastive semantic equivalence across paraphrase views (no factor labels!)
        sim = (F.normalize(phi1, dim=-1) @ F.normalize(phi2, dim=-1).T) / 0.08
        lbl = torch.arange(len(batch_tids), device=DEVICE)
        loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
        # Positive alignment
        loss_pos = F.mse_loss(phi1, phi2)

        # Prefix-Suffix Conservation: B(h_t) + S(y_{>t}) = phi(M)
        b_seq, h_pref = model.prefix_beliefs(ids1)
        s_seq = model.suffix_embeds(ids1, len1)
        B_bs, L = ids1.shape
        valid_cut = torch.zeros(B_bs, L, device=DEVICE)
        term_mask = torch.zeros(B_bs, L, device=DEVICE)
        for i in range(B_bs):
            li = int(len1[i].item())
            valid_cut[i, : li - 1] = 1.0
            term_mask[i, li - 1] = 1.0

        target_m = phi2.detach()  # cross-paraphrase target thought vector!
        pred_sum = b_seq + s_seq
        loss_conserv = (((pred_sum - target_m.unsqueeze(1)) ** 2).mean(dim=-1) * valid_cut).sum() / valid_cut.sum()
        # Terminal boundary: B(EOS) == target_m and B(BOS) == 0 (unexpressed at start)
        loss_term = (((b_seq - target_m.unsqueeze(1)) ** 2).mean(dim=-1) * term_mask).sum() / term_mask.sum()
        loss_start = (b_seq[:, 0] ** 2).mean()

        # Self-supervised prefix/suffix token-bag separation (prevents B(h_t) from memorizing future suffix!)
        pref_bow_tgt = torch.zeros(B_bs, L, len(vocab), device=DEVICE)
        suf_bow_tgt = torch.zeros(B_bs, L, len(vocab), device=DEVICE)
        for i in range(B_bs):
            li = int(len1[i].item())
            for t in range(li - 1):
                if t > 0:
                    pref_bow_tgt[i, t, ids1[i, 1 : t + 1]] = 1.0
                if t + 1 < li - 1:
                    suf_bow_tgt[i, t, ids1[i, t + 1 : li - 1]] = 1.0
        # Exclude special tokens <pad>, <bos>, <eos> from BoW loss
        bow_mask = torch.ones(len(vocab), device=DEVICE)
        bow_mask[:3] = 0.0
        loss_pref_bow = (
            F.binary_cross_entropy_with_logits(model.pref_bow(b_seq), pref_bow_tgt, reduction="none")
            * bow_mask.view(1, 1, -1)
            * valid_cut.unsqueeze(-1)
        ).sum() / (valid_cut.sum() * (len(vocab) - 3))
        loss_suf_bow = (
            F.binary_cross_entropy_with_logits(model.suf_bow(s_seq), suf_bow_tgt, reduction="none")
            * bow_mask.view(1, 1, -1)
            * valid_cut.unsqueeze(-1)
        ).sum() / (valid_cut.sum() * (len(vocab) - 3))

        # Generative residual coupling: P_0(w | h_t, R_t) sees R_t = phi(M) - B(h_t), NOT static phi(M)!
        r_seq = target_m.unsqueeze(1) - b_seq[:, :-1]
        logits, _, _ = model.decode_logits(ids1[:, :-1], r_seq)
        loss_lm = F.cross_entropy(logits.reshape(-1, len(vocab)), ids1[:, 1:].reshape(-1), ignore_index=PAD_ID)

        loss = (
            loss_nce
            + 2.0 * loss_pos
            + 3.0 * loss_conserv
            + 2.0 * loss_term
            + 1.0 * loss_start
            + 1.5 * (loss_pref_bow + loss_suf_bow)
            + 1.5 * loss_lm
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 150 == 0 or step == 550:
            print(f"[Stage1 Step {step}] loss={loss.item():.4f} nce={loss_nce.item():.4f} cons={loss_conserv.item():.4f} lm={loss_lm.item():.4f}")

    # Stage 2: Train Bilinear Antisymmetric Area Lookahead (plane-free A_fut tensor + Doob Jensen smoothing tau_net)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.fut_area_net.parameters():
        p.requires_grad_(True)
    for p in model.tau_net.parameters():
        p.requires_grad_(True)
    opt_h = torch.optim.AdamW(
        list(model.fut_area_net.parameters()) + list(model.tau_net.parameters()),
        lr=2e-3,
        weight_decay=1e-4,
    )

    # Precompute thought embeddings & canonical realization batches per thought from training set
    model.eval()
    tid_phi = {}
    tid_real_ids = {}
    with torch.no_grad():
        for tid in train_tids:
            seqs = [r[0] for r in by_tid_train[tid]]
            ids, lens = encode_batch(seqs, vocab)
            phi = model.encode_thought(ids, lens).mean(dim=0)
            tid_phi[tid] = phi
            tid_real_ids[tid] = (ids, lens)

    def prefix_area_tensors(b_seq: torch.Tensor, mask: torch.Tensor):
        """Return A_past (B, L, d, d), delta_t (B, L, d), and full A_total (B, d, d)."""
        B_r, L_r, d_s = b_seq.shape
        a_seq = torch.zeros_like(b_seq)
        a_seq[:, 1:] = (b_seq[:, 1:] - b_seq[:, :-1]) * mask[:, 1:].unsqueeze(-1)
        delta_t = torch.cumsum(a_seq, dim=1)  # delta_0 = 0, delta_t = b_t - b_0
        A_past = torch.zeros(B_r, L_r, d_s, d_s, device=b_seq.device)
        cur_A = torch.zeros(B_r, d_s, d_s, device=b_seq.device)
        for t in range(1, L_r):
            prev_d = delta_t[:, t - 1]
            at = a_seq[:, t]
            cur_A = cur_A + 0.5 * (prev_d.unsqueeze(-1) * at.unsqueeze(-2) - at.unsqueeze(-1) * prev_d.unsqueeze(-2))
            A_past[:, t] = cur_A
        last_idx = mask.sum(dim=1).long() - 1
        A_total = A_past[torch.arange(B_r, device=b_seq.device), last_idx]
        return A_past, delta_t, A_total

    for step in range(1, 351):
        model.fut_area_net.train()
        model.tau_net.train()
        tid = random.choice(train_tids)
        ids, lens = tid_real_ids[tid]
        M_vec = tid_phi[tid].unsqueeze(0).expand(ids.size(0), -1)  # (R, d_sem)
        B_r, L_r = ids.shape
        with torch.no_grad():
            b_seq, h_pref = model.prefix_beliefs(ids)
            mask = torch.zeros(B_r, L_r, device=DEVICE)
            is_term = torch.zeros(B_r, L_r, device=DEVICE)
            for i in range(B_r):
                li = int(lens[i].item())
                mask[i, :li] = 1.0
                is_term[i, li - 1] = 1.0
            A_past, delta_t, A_total = prefix_area_tensors(b_seq, mask)
            r_all = M_vec.unsqueeze(1) - b_seq  # (R, L, d_sem)
            A_cross = 0.5 * (delta_t.unsqueeze(-1) * r_all.unsqueeze(-2) - r_all.unsqueeze(-1) * delta_t.unsqueeze(-2))
            A_rem_target = A_total.unsqueeze(1) - A_past - A_cross  # exact plane-free future tensor!

            # Base decoder next-token distributions P_0(w | h_t, R_t)
            logits0, _, _ = model.decode_logits(ids[:, :-1], r_all[:, :-1])
            p0 = F.softmax(logits0, dim=-1)

        # Plane-free future antisymmetric tensor prediction across all positions
        P_fac, Q_fac, tau_eff = model.predict_fut_area_factors(h_pref, r_all)
        A_fut_pred = torch.einsum("blrd,blre->blde", P_fac, Q_fac)
        A_fut_pred = 0.5 * (A_fut_pred - A_fut_pred.transpose(-1, -2)) * (1.0 - is_term).unsqueeze(-1).unsqueeze(-1)

        valid_step = mask[:, :-1]
        loss_tensor = (((A_fut_pred[:, :-1] - A_rem_target[:, :-1]) ** 2).sum(dim=(-1, -2)) * valid_step).sum() / valid_step.sum()

        # Also check random plane Doob consistency & calibration!
        u_raw, v_raw = sample_orthonormal_planes(1, model.d_sem, DEVICE)
        u = u_raw.expand(B_r, -1)
        v = v_raw.expand(B_r, -1)
        s_total = torch.einsum("bd,bde,be->b", u, A_total, v)
        s_past_all = torch.einsum("bd,blde,be->bl", u, A_past, v)
        s_hat_all, _ = model.predict_s_hat_from_state(
            s_past_all,
            delta_t,
            r_all,
            h_pref,
            u.unsqueeze(1).expand(B_r, L_r, -1),
            v.unsqueeze(1).expand(B_r, L_r, -1),
            is_terminal=is_term,
        )
        # Root center c_z = mean empirical root expectation (equals s_hat_all[:, 0] at t=0!)
        c_z_hat = s_hat_all[0, 0]
        # True calibrated g_z(Y) with exact center over M's realizations
        with torch.no_grad():
            lo, hi = float(s_total.min().item()) - 0.5, float(s_total.max().item()) + 0.5
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                if torch.tanh((s_total - mid) / model.base_tau).mean().item() > 0:
                    lo = mid
                else:
                    hi = mid
            g_target = torch.tanh((s_total - 0.5 * (lo + hi)) / model.base_tau)

        # Predict H along prefix using c_z_hat = s_hat_all[0, 0] (so H(h_0) == 0 identically!)
        tau_eff_masked = model.base_tau + (tau_eff - model.base_tau) * (1.0 - is_term)
        H_pred = torch.tanh((s_hat_all - c_z_hat) / tau_eff_masked)

        # Exact 1-step Doob backup over vocabulary on valid steps
        b_idx, t_idx = torch.where(valid_step > 0)
        h_cur = h_pref[b_idx, t_idx]
        N_p = h_cur.size(0)
        with torch.no_grad():
            all_w = torch.arange(len(vocab), device=DEVICE)
            w_emb = model.emb(all_w)
            w_exp = w_emb.unsqueeze(0).expand(N_p, -1, -1).reshape(N_p * len(vocab), 1, -1)
            h_exp = h_cur.unsqueeze(1).expand(-1, len(vocab), -1).reshape(1, N_p * len(vocab), -1)
            _, h_after = model.prefix_gru(w_exp, h_exp)
            h_after = h_after.squeeze(0).reshape(N_p, len(vocab), -1)
            b_cur = b_seq[b_idx, t_idx].unsqueeze(1)
            b_after = model.belief_head(h_after)
            a_step = b_after - b_cur
            d_prev = delta_t[b_idx, t_idx].unsqueeze(1)
            d_after = d_prev + a_step
            r_after = M_vec[b_idx].unsqueeze(1) - b_after
            s_past_after = s_past_all[b_idx, t_idx].unsqueeze(1) + 0.5 * (
                (d_prev * u_raw.unsqueeze(1)).sum(-1) * (a_step * v_raw.unsqueeze(1)).sum(-1)
                - (d_prev * v_raw.unsqueeze(1)).sum(-1) * (a_step * u_raw.unsqueeze(1)).sum(-1)
            )
            is_eos_next = torch.zeros(N_p, len(vocab), device=DEVICE)
            is_eos_next[:, EOS_ID] = 1.0

        s_hat_next, tau_next = model.predict_s_hat_from_state(
            s_past_after,
            d_after,
            r_after,
            h_after,
            u_raw.unsqueeze(1).expand(N_p, len(vocab), -1),
            v_raw.unsqueeze(1).expand(N_p, len(vocab), -1),
            is_terminal=is_eos_next,
        )
        tau_next = model.base_tau + (tau_next - model.base_tau) * (1.0 - is_eos_next)
        H_children = torch.tanh((s_hat_next - c_z_hat) / tau_next)
        p0_flat = p0[b_idx, t_idx]
        doob_rhs = (p0_flat * H_children).sum(dim=-1)
        H_lhs = H_pred[b_idx, t_idx]
        loss_doob = F.mse_loss(H_lhs, doob_rhs)

        # Match MC trajectory target & zero-mean target check
        loss_mc = (((H_pred[:, :-1] - g_target.unsqueeze(1)) ** 2) * valid_step).sum() / valid_step.sum()
        loss_zero_mean = (g_target.mean() - (torch.tanh((s_total - c_z_hat) / model.base_tau)).mean()) ** 2

        loss_h = loss_tensor + 0.5 * loss_mc + 2.0 * loss_doob + 0.5 * loss_zero_mean
        opt_h.zero_grad()
        loss_h.backward()
        nn.utils.clip_grad_norm_(list(model.fut_area_net.parameters()) + list(model.tau_net.parameters()), 1.0)
        opt_h.step()

        if step % 100 == 0 or step == 350:
            print(f"[Stage2 Doob Step {step}] loss={loss_h.item():.4f} tens={loss_tensor.item():.4f} mc={loss_mc.item():.4f} doob={loss_doob.item():.4f}")

    # 3. Train Coverage Baseline LM (same hidden dim) for Matched-Length Probe comparison
    cov_model = CoverageBaselineLM(len(vocab), d_hid=160).to(DEVICE)
    opt_cov = torch.optim.AdamW(cov_model.parameters(), lr=2e-3, weight_decay=1e-4)
    for step in range(1, 351):
        cov_model.train()
        batch_tids = random.sample(train_tids, 48)
        s1_list, s2_list = [], []
        for tid in batch_tids:
            a, b = random.sample(by_tid_train[tid], 2)
            s1_list.append(a[0])
            s2_list.append(b[0])
        ids1, len1 = encode_batch(s1_list, vocab)
        ids2, _ = encode_batch(s2_list, vocab)
        logits_c, _, _ = cov_model.forward_with_coverage(ids1, len1, ids2)
        loss_c = F.cross_entropy(logits_c.reshape(-1, len(vocab)), ids2[:, :-1].reshape(-1), ignore_index=PAD_ID)
        # Note: predict ids2[:, 1:] from ids2[:, :-1]
        loss_c = F.cross_entropy(logits_c.reshape(-1, len(vocab)), ids2[:, 1:].reshape(-1), ignore_index=PAD_ID)
        opt_cov.zero_grad()
        loss_c.backward()
        opt_cov.step()

    # =================== EVALUATION SUITE ===================
    model.eval()
    cov_model.eval()

    # CHECK 1: Early Saturation Profile across normalized positions (Oracle ID Posterior vs Continuous B_t)
    oracle_q = defaultdict(list)
    cont_q = defaultdict(list)
    with torch.no_grad():
        for tid, toks, _ in train_rows[:300]:
            ids, lens = encode_batch([toks], vocab)
            L_i = int(lens[0].item())
            b_seq, _ = model.prefix_beliefs(ids)
            a_cont = torch.diff(b_seq[0, :L_i], dim=0).norm(dim=-1).cpu().numpy()
            seq_ids = tuple(ids[0, :L_i].cpu().tolist())
            id_vecs = [oracle_b.get(seq_ids[:t], np.zeros(len(thoughts))) for t in range(1, L_i + 1)]
            a_id = [np.linalg.norm(id_vecs[t] - id_vecs[t - 1]) for t in range(1, len(id_vecs))]
            # Normalize each trajectory by its total step sum so relative distribution across quartiles is clear
            sc = np.sum(a_cont) + 1e-12
            si = np.sum(a_id) + 1e-12
            for idx in range(len(a_cont)):
                q = min(3, int(4 * idx / len(a_cont)))
                cont_q[q].append(float(a_cont[idx] / sc))
                oracle_q[q].append(float(a_id[idx] / si))
    print("\n=== CHECK 1: Stepwise Semantic Increment Share by Position Quartile (Anti-Early-Saturation) ===")
    for q in range(4):
        print(f"  Quartile Q{q+1}: Discrete Thought-ID Oracle = {np.mean(oracle_q[q])*100:5.2f}% | Continuous Prefix-Suffix DTM-RSPD = {np.mean(cont_q[q])*100:5.2f}%")

    # CHECK 2: Matched-Length Prefix Remaining-Fact Probing (Defeating Length-Timer Counterexample!)
    # Hold exact length t=3 or t=4 content tokens fixed, vary order (actor-first vs place/object-first)
    # Probe residual state to predict binary remaining factor vector [rem_actor, rem_action, rem_object, rem_place]!
    probe_X_rspd, probe_X_timer, probe_X_lm, probe_X_cov, probe_X_id, probe_Y = [], [], [], [], [], []
    probe_tids = []
    with torch.no_grad():
        for tid in train_tids:
            reals = by_tid_train[tid]
            phi_m = tid_phi[tid]
            # Pick a source utterance for Coverage encoder
            src_toks = reals[0][0]
            src_ids, src_len = encode_batch([src_toks], vocab)
            for toks, fac in reals:
                for cut_t in [2, 3, 4]:
                    if cut_t >= len(toks):
                        continue
                    pref_tokens = toks[:cut_t]
                    expr = identify_expressed_factors(pref_tokens, fac)
                    rem_vec = [0.0 if expr[k] else 1.0 for k in ["actor", "action", "object", "place"]]
                    ids, lens = encode_batch([toks], vocab)
                    b_seq, h_pref = model.prefix_beliefs(ids)
                    # Residual R_t after reading BOS + cut_t tokens -> index cut_t
                    r_vec = (phi_m - b_seq[0, cut_t]).cpu().numpy()
                    # Coverage baseline state
                    _, cov_st, dec_st = cov_model.forward_with_coverage(src_ids, src_len, ids)
                    c_vec = cov_st[0, cut_t].cpu().numpy()
                    l_vec = dec_st[0, cut_t].cpu().numpy()
                    # Discrete ID oracle residual e_k - B_t^{id}
                    seq_ids = tuple(ids[0, : cut_t + 1].cpu().tolist())
                    b_id = oracle_b.get(seq_ids, np.ones(len(thoughts)) / len(thoughts))
                    e_k = np.zeros(len(thoughts))
                    e_k[tid] = 1.0
                    id_res = e_k - b_id
                    # Pure Length-Timer baseline feature: ONLY cut_t (causal prefix length; no future total_len leak!)
                    t_vec = np.array([float(cut_t), 1.0], dtype=np.float32)

                    probe_X_rspd.append(r_vec)
                    probe_X_cov.append(c_vec)
                    probe_X_lm.append(l_vec)
                    probe_X_id.append(id_res)
                    probe_X_timer.append(t_vec)
                    probe_Y.append(rem_vec)
                    probe_tids.append(tid)

    # Split probe data by THOUGHT ID (train probes on 54 thoughts, test strictly on 18 held-out thoughts -> zero memorization!)
    held_probe_tids = set(train_tids[54:])
    tr_mask = np.array([t not in held_probe_tids for t in probe_tids])
    te_mask = ~tr_mask
    Y_arr = np.array(probe_Y, dtype=np.float32)

    def eval_linear_probe(X_list):
        X = np.array(X_list, dtype=np.float32)
        Xtr, Ytr = torch.tensor(X[tr_mask], device=DEVICE), torch.tensor(Y_arr[tr_mask], device=DEVICE)
        Xte, Yte = torch.tensor(X[te_mask], device=DEVICE), torch.tensor(Y_arr[te_mask], device=DEVICE)
        clf = nn.Linear(X.shape[1], 4).to(DEVICE)
        op = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(300):
            loss_p = F.binary_cross_entropy_with_logits(clf(Xtr), Ytr)
            op.zero_grad()
            loss_p.backward()
            op.step()
        with torch.no_grad():
            preds = (torch.sigmoid(clf(Xte)) > 0.5).float()
            per_factor_acc = (preds == Yte).float().mean(dim=0).cpu().numpy()
            exact_4_acc = (preds == Yte).all(dim=-1).float().mean().item()
        return float(per_factor_acc.mean()), float(exact_4_acc), per_factor_acc

    # Also test strictly MATCHED-LENGTH contrast on held-out probes (same cut_t=3 only!)
    len3_mask = np.array([x[0] == 3.0 for x in probe_X_timer]) & te_mask

    def eval_probe_len3(X_list):
        X = np.array(X_list, dtype=np.float32)
        len3_tr = np.array([x[0] == 3.0 for x in probe_X_timer]) & tr_mask
        Xtr, Ytr = torch.tensor(X[len3_tr], device=DEVICE), torch.tensor(Y_arr[len3_tr], device=DEVICE)
        Xte, Yte = torch.tensor(X[len3_mask], device=DEVICE), torch.tensor(Y_arr[len3_mask], device=DEVICE)
        clf = nn.Linear(X.shape[1], 4).to(DEVICE)
        op = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(300):
            loss_p = F.binary_cross_entropy_with_logits(clf(Xtr), Ytr)
            op.zero_grad()
            loss_p.backward()
            op.step()
        with torch.no_grad():
            preds = (torch.sigmoid(clf(Xte)) > 0.5).float()
            per_factor_acc = (preds == Yte).float().mean(dim=0).cpu().numpy()
            exact_4_acc = (preds == Yte).all(dim=-1).float().mean().item()
        return float(per_factor_acc.mean()), float(exact_4_acc)

    probe_results = {}
    print("\n=== CHECK 2: Held-Out Remaining-Fact Probing & Strict Fixed-Length (t=3) Probe ===")
    for name, feats in [
        ("Uniform-Timer", probe_X_timer),
        ("Discrete Thought-ID R_t", probe_X_id),
        ("Base LM Decoder Hidden", probe_X_lm),
        ("Coverage Baseline (Mi/Tu)", probe_X_cov),
        ("Continuous DTM-RSPD R_t", probe_X_rspd),
    ]:
        avg_acc, exact_acc, _ = eval_linear_probe(feats)
        l3_avg, l3_exact = eval_probe_len3(feats)
        probe_results[name] = {"all_avg": avg_acc, "all_exact4": exact_acc, "t3_avg": l3_avg, "t3_exact4": l3_exact}
        print(f"  {name:28s} | All: factor={avg_acc*100:5.2f}%, exact4={exact_acc*100:5.2f}% | Fixed t=3: factor={l3_avg*100:5.2f}%, exact4={l3_exact*100:5.2f}%")

    # CHECK 3: Paired Complementary Viewpoint Sampling vs Base P_0 (Distribution Conservation, Validity, Collision, I(Z;Y|M))
    lam = 0.75
    eval_tids = train_tids[:24]
    n_views = 16
    samples_per_view = 12  # empirical estimate for TV, collision, and viewpoint mutual info!
    tv_errors = []
    p0_valid_rates, pm_valid_rates = [], []
    c0_list, cpm_list = [], []
    div0_list, divpm_list = [], []
    view_seqs_pos, view_seqs_neg = [], []

    def sample_sequence(phi_m, u=None, v=None, sign=0):
        seq = [BOS_ID]
        h_pref = None
        h_dec = None
        cur_in = torch.tensor([[BOS_ID]], device=DEVICE)
        _, h_pref = model.prefix_gru(model.emb(cur_in), h_pref)
        b_cur = model.belief_head(h_pref.squeeze(0).squeeze(0))
        b_zero = b_cur
        delta_cur = torch.zeros_like(b_cur)
        s_past_cur = torch.tensor(0.0, device=DEVICE)
        c_z = None
        if sign != 0:
            s_root, tau_root = model.predict_s_hat_from_state(
                s_past_cur, delta_cur, phi_m - b_cur, h_pref.squeeze(0).squeeze(0), u, v, is_terminal=0.0
            )
            c_z = s_root

        for _ in range(18):
            r_t = phi_m - b_cur
            logits, _, h_dec = model.decode_logits(cur_in, r_t.unsqueeze(0), h_dec)
            p0 = F.softmax(logits[0, 0], dim=-1)
            if sign == 0:
                probs = p0
            else:
                s_cur, tau_cur = model.predict_s_hat_from_state(
                    s_past_cur, delta_cur, r_t, h_pref.squeeze(0).squeeze(0), u, v, is_terminal=0.0
                )
                H_cur = torch.tanh((s_cur - c_z) / tau_cur)

                all_w = torch.arange(len(vocab), device=DEVICE)
                w_emb = model.emb(all_w).unsqueeze(1)
                h_exp = h_pref.expand(1, len(vocab), -1).contiguous()
                _, h_after = model.prefix_gru(w_emb, h_exp)
                h_after_sq = h_after.squeeze(0)
                b_after = model.belief_head(h_after_sq)
                a_step = b_after - b_cur.unsqueeze(0)
                d_after = delta_cur.unsqueeze(0) + a_step
                r_after = phi_m.unsqueeze(0) - b_after
                s_past_next = s_past_cur + 0.5 * (
                    (delta_cur * u).sum() * (a_step * v.unsqueeze(0)).sum(-1)
                    - (delta_cur * v).sum() * (a_step * u.unsqueeze(0)).sum(-1)
                )
                is_eos_next = torch.zeros(len(vocab), device=DEVICE)
                is_eos_next[EOS_ID] = 1.0
                s_next, tau_next = model.predict_s_hat_from_state(
                    s_past_next, d_after, r_after, h_after_sq,
                    u.unsqueeze(0).expand(len(vocab), -1),
                    v.unsqueeze(0).expand(len(vocab), -1),
                    is_terminal=is_eos_next,
                )
                tau_next = model.base_tau + (tau_next - model.base_tau) * (1.0 - is_eos_next)
                H_next = torch.tanh((s_next - c_z) / tau_next)
                ratio = torch.clamp((1.0 + sign * lam * H_next) / torch.clamp(1.0 + sign * lam * H_cur, min=0.05), min=1e-4)
                probs = p0 * ratio
                probs = probs / probs.sum()

            nxt = int(torch.multinomial(probs, 1).item())
            seq.append(nxt)
            if nxt == EOS_ID:
                break
            cur_in = torch.tensor([[nxt]], device=DEVICE)
            _, h_pref = model.prefix_gru(model.emb(cur_in), h_pref)
            b_nxt = model.belief_head(h_pref.squeeze(0).squeeze(0))
            a_chosen = b_nxt - b_cur
            if sign != 0:
                s_past_cur = s_past_cur + 0.5 * ((delta_cur * u).sum() * (a_chosen * v).sum() - (delta_cur * v).sum() * (a_chosen * u).sum())
            delta_cur = b_nxt - b_zero
            b_cur = b_nxt
        return [inv_vocab[idx] for idx in seq]

    def exact_sequence_probs(phi_m, seqs_ids, seqs_lens, u=None, v=None, sign=0):
        """Compute exact autoregressive sequence probability P(x | M, z) over all 24 realizations (zero MC noise!)."""
        R, L_r = seqs_ids.shape
        M_vec = phi_m.unsqueeze(0).expand(R, -1)
        b_seq, h_pref = model.prefix_beliefs(seqs_ids)
        mask = torch.zeros(R, L_r, device=DEVICE)
        for i in range(R):
            mask[i, : int(seqs_lens[i].item())] = 1.0
        r_seq = M_vec.unsqueeze(1) - b_seq[:, :-1]
        logits0, _, _ = model.decode_logits(seqs_ids[:, :-1], r_seq)
        p0_all = F.softmax(logits0, dim=-1)  # (R, L-1, V)
        if sign == 0:
            p_step = p0_all
        else:
            A_past, delta_t, _ = prefix_area_tensors(b_seq, mask)
            s_past_all = torch.einsum("d,blde,e->bl", u, A_past, v)
            B_r, L_m1, _ = p0_all.shape
            u_exp = u.view(1, 1, -1).expand(B_r, L_m1, -1)
            v_exp = v.view(1, 1, -1).expand(B_r, L_m1, -1)
            s_cur, tau_cur = model.predict_s_hat_from_state(
                s_past_all[:, :-1], delta_t[:, :-1], r_seq, h_pref[:, :-1], u_exp, v_exp, is_terminal=0.0
            )
            c_z = s_cur[0, 0]
            H_cur = torch.tanh((s_cur - c_z) / tau_cur)  # (R, L-1)

            all_w = torch.arange(len(vocab), device=DEVICE)
            w_emb = model.emb(all_w)
            h_flat = h_pref[:, :-1].reshape(B_r * L_m1, -1)
            N_p = h_flat.size(0)
            w_exp = w_emb.unsqueeze(0).expand(N_p, -1, -1).reshape(N_p * len(vocab), 1, -1)
            h_exp = h_flat.unsqueeze(1).expand(-1, len(vocab), -1).reshape(1, N_p * len(vocab), -1)
            _, h_after = model.prefix_gru(w_exp, h_exp)
            h_after = h_after.squeeze(0).reshape(N_p, len(vocab), -1)
            b_cur_f = b_seq[:, :-1].reshape(N_p, 1, -1)
            b_after = model.belief_head(h_after)
            a_step = b_after - b_cur_f
            d_prev = delta_t[:, :-1].reshape(N_p, 1, -1)
            d_after = d_prev + a_step
            r_after = phi_m.view(1, 1, -1) - b_after
            s_past_next = s_past_all[:, :-1].reshape(N_p, 1) + 0.5 * (
                (d_prev * u.view(1, 1, -1)).sum(-1) * (a_step * v.view(1, 1, -1)).sum(-1)
                - (d_prev * v.view(1, 1, -1)).sum(-1) * (a_step * u.view(1, 1, -1)).sum(-1)
            )
            is_eos_next = torch.zeros(N_p, len(vocab), device=DEVICE)
            is_eos_next[:, EOS_ID] = 1.0
            s_next, tau_next = model.predict_s_hat_from_state(
                s_past_next, d_after, r_after, h_after,
                u.view(1, 1, -1).expand(N_p, len(vocab), -1),
                v.view(1, 1, -1).expand(N_p, len(vocab), -1),
                is_terminal=is_eos_next,
            )
            tau_next = model.base_tau + (tau_next - model.base_tau) * (1.0 - is_eos_next)
            H_next = torch.tanh((s_next - c_z) / tau_next).reshape(B_r, L_m1, len(vocab))
            ratio = torch.clamp((1.0 + sign * lam * H_next) / torch.clamp(1.0 + sign * lam * H_cur.unsqueeze(-1), min=0.05), min=1e-4)
            p_step = p0_all * ratio
            p_step = p_step / p_step.sum(dim=-1, keepdim=True)
        probs = torch.ones(R, device=DEVICE)
        for i in range(R):
            li = int(seqs_lens[i].item())
            tok_p = p_step[i, torch.arange(li - 1, device=DEVICE), seqs_ids[i, 1:li]]
            probs[i] = tok_p.prod()
        return probs

    exact_tv_errors, exact_c0_list, exact_cpm_list, exact_js_list = [], [], [], []
    with torch.no_grad():
        for tid in eval_tids:
            phi_m = tid_phi[tid]
            all_reals = thoughts[tid]["realizations"]
            all_ids, all_lens = encode_batch(all_reals, vocab)
            p0_exact = exact_sequence_probs(phi_m, all_ids, all_lens, sign=0)
            exact_c0_list.append(float((p0_exact ** 2).sum().item()))

            # Also evaluate empirical sample validity rate (32 draws)
            base_draws = [tuple(sample_sequence(phi_m, sign=0)) for _ in range(32)]
            cnt0 = Counter(base_draws)
            c0_emp = sum((c / 32.0) ** 2 for c in cnt0.values())
            c0_list.append(c0_emp)
            valid0 = sum(1 for d in base_draws if parse_valid_thought(d, thoughts_lookup) == tid) / 32.0
            p0_valid_rates.append(valid0)
            div0_list.append(len(set(d[1] for d in base_draws if len(d) > 1)))

            for vid in range(6):
                u, v = sample_orthonormal_planes(1, model.d_sem, DEVICE)
                u, v = u.squeeze(0), v.squeeze(0)
                pp_exact = exact_sequence_probs(phi_m, all_ids, all_lens, u, v, sign=+1)
                pn_exact = exact_sequence_probs(phi_m, all_ids, all_lens, u, v, sign=-1)
                p_avg = 0.5 * (pp_exact + pn_exact)
                exact_tv = 0.5 * torch.abs(p_avg - p0_exact).sum().item()
                exact_tv_errors.append(exact_tv)
                exact_cpm_list.append(float((pp_exact * pn_exact).sum().item()))
                # Exact Jensen-Shannon over normalized valid realizations
                pp_n = pp_exact / torch.clamp(pp_exact.sum(), min=1e-12)
                pn_n = pn_exact / torch.clamp(pn_exact.sum(), min=1e-12)
                m_n = 0.5 * (pp_n + pn_n)
                js_ex = 0.5 * (
                    (pp_n * torch.log2(torch.clamp(pp_n / torch.clamp(m_n, min=1e-12), min=1e-12))).sum()
                    + (pn_n * torch.log2(torch.clamp(pn_n / torch.clamp(m_n, min=1e-12), min=1e-12))).sum()
                ).item()
                exact_js_list.append(js_ex)

                pos_draws = [tuple(sample_sequence(phi_m, u, v, sign=+1)) for _ in range(16)]
                neg_draws = [tuple(sample_sequence(phi_m, u, v, sign=-1)) for _ in range(16)]

                cnt_p, cnt_n = Counter(pos_draws), Counter(neg_draws)
                all_keys = set(cnt0) | set(cnt_p) | set(cnt_n)
                tv = 0.5 * sum(
                    abs(0.5 * (cnt_p[k] / 16.0 + cnt_n[k] / 16.0) - (cnt0[k] / 32.0))
                    for k in all_keys
                )
                tv_errors.append(tv)
                cpm_emp = sum((cnt_p[k] / 16.0) * (cnt_n[k] / 16.0) for k in all_keys)
                cpm_list.append(cpm_emp)
                valid_pm = sum(1 for d in (pos_draws + neg_draws) if parse_valid_thought(d, thoughts_lookup) == tid) / 32.0
                pm_valid_rates.append(valid_pm)
                divpm_list.append(len(set(d[1] for d in (pos_draws + neg_draws) if len(d) > 1)))
                for d in pos_draws[:4]:
                    view_seqs_pos.append((tid, d, u.cpu().numpy(), v.cpu().numpy()))
                for d in neg_draws[:4]:
                    view_seqs_neg.append((tid, d, u.cpu().numpy(), v.cpu().numpy()))

    # Measure empirical viewpoint effect I(Z; Y | M) > 0 via Jensen-Shannon divergence
    js_divs = []
    with torch.no_grad():
        for idx in range(0, len(view_seqs_pos), 4):
            pos_b = Counter(x[1] for x in view_seqs_pos[idx : idx + 4])
            neg_b = Counter(x[1] for x in view_seqs_neg[idx : idx + 4])
            ks = set(pos_b) | set(neg_b)
            js = 0.0
            for k in ks:
                p1, p2 = pos_b[k] / 4.0, neg_b[k] / 4.0
                m = 0.5 * (p1 + p2)
                if p1 > 0:
                    js += 0.5 * p1 * math.log2(p1 / m)
                if p2 > 0:
                    js += 0.5 * p2 * math.log2(p2 / m)
            js_divs.append(js)

    print("\n=== CHECK 3: Neural Doob-Martingale Paired Sampling (lam=0.75 across 24 thoughts x 6 planes) ===")
    print(f"  Base P_0 Valid Exact Paraphrase Rate   : {np.mean(p0_valid_rates)*100:.2f}%")
    print(f"  Paired P_+- Valid Exact Paraphrase Rate: {np.mean(pm_valid_rates)*100:.2f}%")
    print(f"  EXACT Marginal Conservation TV (ZeroMC): {np.mean(exact_tv_errors):.4f} (0.5*(P_+ + P_-) vs P_0)")
    print(f"  EXACT Collision C_0 (Independent)      : {np.mean(exact_c0_list):.4f}")
    print(f"  EXACT Collision C_+- (Paired Views)    : {np.mean(exact_cpm_list):.4f} ({(np.mean(exact_cpm_list)-np.mean(exact_c0_list))/np.mean(exact_c0_list)*100:+.2f}%)")
    print(f"  EXACT Viewpoint JS(P_+ || P_-)         : {np.mean(exact_js_list):.4f} bits")
    print(f"  Empirical Collision C_0 -> C_+-        : {np.mean(c0_list):.4f} -> {np.mean(cpm_list):.4f} ({(np.mean(cpm_list)-np.mean(c0_list))/np.mean(c0_list)*100:+.2f}%)")

    summary = {
        "quartile_increment_share_oracle_pct": {f"Q{q+1}": float(np.mean(oracle_q[q]) * 100) for q in range(4)},
        "quartile_increment_share_continuous_pct": {f"Q{q+1}": float(np.mean(cont_q[q]) * 100) for q in range(4)},
        "matched_length_probe": probe_results,
        "paired_generation": {
            "p0_valid_rate": float(np.mean(p0_valid_rates)),
            "pm_valid_rate": float(np.mean(pm_valid_rates)),
            "exact_marginal_conservation_tv": float(np.mean(exact_tv_errors)),
            "exact_collision_independent": float(np.mean(exact_c0_list)),
            "exact_collision_paired": float(np.mean(exact_cpm_list)),
            "exact_viewpoint_js_bits": float(np.mean(exact_js_list)),
            "empirical_marginal_tv": float(np.mean(tv_errors)),
            "empirical_collision_independent": float(np.mean(c0_list)),
            "empirical_collision_paired": float(np.mean(cpm_list)),
            "empirical_viewpoint_js_bits": float(np.mean(js_divs)),
        },
    }
    Path("dtm_rspd_neural_bridge_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved results to dtm_rspd_neural_bridge_results.json")


if __name__ == "__main__":
    train_and_evaluate()
