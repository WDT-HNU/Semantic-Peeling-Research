"""Self-contained dataset curriculum and evaluation helpers for Pure-BART DTM-RSPD."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset


class MegaNonCopyDataset(Dataset):
    """Balanced multi-domain, multi-scale curriculum from StrictPara_EN_Mega/train.jsonl."""

    def __init__(self, jsonl_path: Path, total_samples: int = 32000, seed: int = 2026):
        self.qqp: list[tuple[str, str]] = []
        self.tapaco: list[tuple[str, str]] = []
        self.paws: list[tuple[str, str]] = []
        self.cross: list[tuple[str, str]] = []
        self.hard_negs: list[tuple[str, str]] = []
        self.all_pos: list[tuple[str, str]] = []

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                s1, s2 = r["sentence1"].strip(), r["sentence2"].strip()
                if not s1 or not s2 or s1.lower() == s2.lower():
                    continue
                if r["label"] == 1:
                    self.all_pos.append((s1, s2))
                    if r.get("length_regime") == "cross_length":
                        self.cross.append((s1, s2))
                    src = r.get("source", "")
                    if "tapaco" in src:
                        self.tapaco.append((s1, s2))
                    elif "paws" in src:
                        self.paws.append((s1, s2))
                    else:
                        self.qqp.append((s1, s2))
                else:
                    if r.get("audit_tier") in ("verified_hard_neg", "discovered_fp_hard_neg") or "paws" in r.get("source", ""):
                        self.hard_negs.append((s1, s2))

        if not self.hard_negs:
            raise ValueError("No audited hard negatives found in StrictPara_EN_Mega/train.jsonl")
        print(
            f"[MegaDataset] pos_total={len(self.all_pos)} (qqp={len(self.qqp)}, tapaco={len(self.tapaco)}, "
            f"paws={len(self.paws)}, cross_len={len(self.cross)}) | hard_negs={len(self.hard_negs)}",
            flush=True,
        )
        self.total_samples = total_samples
        self.seed = seed
        self.epoch = 1
        self.samples: list[tuple[str, str, str, str]] = []
        self.set_epoch(1)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = random.Random(self.seed + epoch * 1009)
        out = []
        for _ in range(self.total_samples):
            p = rng.random()
            if p < 0.25:
                a, b = rng.choice(self.qqp)
                src_s, tgt_s = (b, a) if rng.random() < 0.5 else (a, b)
            elif p < 0.48:
                a, b = rng.choice(self.tapaco)
                src_s, tgt_s = (b, a) if rng.random() < 0.5 else (a, b)
            elif p < 0.66:
                a, b = rng.choice(self.paws)
                src_s, tgt_s = (b, a) if rng.random() < 0.5 else (a, b)
            elif p < 0.82:
                a, b = rng.choice(self.cross)
                src_s, tgt_s = (b, a) if rng.random() < 0.5 else (a, b)
            else:
                n_sents = 2 if epoch == 1 else rng.choice([2, 2, 3])
                chosen = rng.sample(self.all_pos, n_sents)
                s_l, t_l = [], []
                for ca, cb in chosen:
                    if rng.random() < 0.5:
                        s_l.append(ca)
                        t_l.append(cb)
                    else:
                        s_l.append(cb)
                        t_l.append(ca)
                if epoch >= 2 and rng.random() < 0.65:
                    rng.shuffle(t_l)
                src_s, tgt_s = " ".join(s_l), " ".join(t_l)

            na, nb = rng.choice(self.hard_negs)
            out.append((src_s, tgt_s, na, nb))
        self.samples = out

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> tuple[str, str, str, str]:
        return self.samples[idx]


class BucketLengthBatchSampler:
    def __init__(self, dataset: MegaNonCopyDataset, batch_size: int, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        indices = list(range(n))
        self.rng.shuffle(indices)
        pool_sz = self.batch_size * 32
        batches = []
        for i in range(0, n, pool_sz):
            pool = indices[i : i + pool_sz]
            pool.sort(key=lambda idx: len(self.dataset.samples[idx][0].split()) + len(self.dataset.samples[idx][1].split()))
            for j in range(0, len(pool), self.batch_size):
                batches.append(pool[j : j + self.batch_size])
        self.rng.shuffle(batches)
        for b in batches:
            yield b


def load_eval_buckets(root: Path, seed: int = 2026) -> tuple[dict, list[tuple[str, str]], list[tuple[str, str, int]]]:
    rng = random.Random(seed)
    test_rows = [json.loads(l) for l in (root / "StrictPara_EN_Mega" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_rows = [r for r in test_rows if r["label"] == 1]

    seen = set()
    short_pool, med_pool, long_pool = [], [], []
    for r in pos_rows:
        for s in (r["sentence1"], r["sentence2"]):
            k = s.strip().lower()
            if k in seen:
                continue
            seen.add(k)
            w = len(s.split())
            if 5 <= w <= 11:
                short_pool.append(s)
            elif 12 <= w <= 22:
                med_pool.append(s)
            elif w >= 23:
                long_pool.append(s)

    cross_rows = [json.loads(l) for l in (root / "StrictPara_EN_Mega" / "cross_length_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cross_sample = rng.sample(cross_rows, min(500, len(cross_rows)))
    cross_ret_pairs = [(r["sentence1"], r["sentence2"]) for r in cross_sample]
    cross_gen_sub = cross_sample[:80]

    buckets = {
        "Short (5-11w)": rng.sample(short_pool, min(60, len(short_pool))),
        "Medium (12-22w)": rng.sample(med_pool, min(60, len(med_pool))),
        "Long (23+w)": rng.sample(long_pool, min(60, len(long_pool))),
        "Cross-Len Short": [r["sentence1"] for r in cross_gen_sub],
        "Cross-Len Long": [r["sentence2"] for r in cross_gen_sub],
    }

    paws_rows = [json.loads(l) for l in (root / "StrictPara_EN_Mega" / "paws_adversarial_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    paws_pos = [r for r in paws_rows if r["label"] == 1]
    paws_neg = [r for r in paws_rows if r["label"] == 0]
    paws_eval = [(r["sentence1"], r["sentence2"], 1) for r in rng.sample(paws_pos, min(300, len(paws_pos)))] + [
        (r["sentence1"], r["sentence2"], 0) for r in rng.sample(paws_neg, min(300, len(paws_neg)))
    ]
    return buckets, cross_ret_pairs, paws_eval


def token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"\w+", a.lower()))
    sb = set(re.findall(r"\w+", b.lower()))
    if not sa or not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def nli_flags(nli_model, nli_tok, src_list: list[str], hyp_list: list[str], device: torch.device, batch_size: int = 32) -> list[int]:
    entail_idx = next((int(i) for i, l in nli_model.config.id2label.items() if "entail" in l.lower()), 0)

    def run_dir(a_list: list[str], b_list: list[str]) -> list[int]:
        preds = []
        for i in range(0, len(a_list), batch_size):
            enc = nli_tok(a_list[i : i + batch_size], b_list[i : i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = nli_model(**enc).logits
            preds.extend([1 if c == entail_idx else 0 for c in logits.argmax(dim=-1).cpu().tolist()])
        return preds

    fwd = run_dir(src_list, hyp_list)
    bwd = run_dir(hyp_list, src_list)
    return [1 if (f == 1 and b == 1) else 0 for f, b in zip(fwd, bwd)]


def compute_distinct_2(texts: list[str]) -> float:
    bigrams = []
    for t in texts:
        toks = t.lower().split()
        bigrams.extend(zip(toks[:-1], toks[1:]))
    return len(set(bigrams)) / max(1, len(bigrams))


def compute_self_bleu_approx(group_texts: list[str]) -> float:
    if len(group_texts) < 2:
        return 1.0
    overlaps = []
    for i, hyp in enumerate(group_texts):
        h_toks = hyp.lower().split()
        if len(h_toks) < 2:
            continue
        h_ngrams = Counter(zip(h_toks[:-1], h_toks[1:]))
        ref_ngrams = Counter()
        for j, ref in enumerate(group_texts):
            if i == j:
                continue
            r_toks = ref.lower().split()
            ref_ngrams |= Counter(zip(r_toks[:-1], r_toks[1:]))
        matched = sum(min(c, ref_ngrams[ng]) for ng, c in h_ngrams.items())
        overlaps.append(matched / max(1, sum(h_ngrams.values())))
    return sum(overlaps) / max(1, len(overlaps))
