#!/usr/bin/env python3
"""Post-hoc temperature scaling check for models/system2_safety.pt (read-only).

Runs 5-fold stratified out-of-fold CV on locked data/safety/test/ to prove
how much ECE/Brier/NLL improves from fixing log_decision_tau alone (replacing
the judge_cal_smoothing=0.17 clamp toward 0.83). Never modifies the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encoding import mean_pool_pairwise
from eval import compute_ece
from scripts.judge_safety import LOCKED_TEST_ARROW_SHA256, load_system2_from_ckpt, sha256_file


def fit_tau_nll(logits: torch.Tensor, labels: torch.Tensor) -> float:
    def obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        return float(F.cross_entropy(logits / t, labels).item())
    res = minimize_scalar(obj, bounds=(np.log(0.1), np.log(5.0)), method="bounded")
    return float(np.exp(res.x))


def fit_tau_brier_top1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    is_cor = (logits.argmax(dim=1) == labels).float()
    def obj(log_t: float) -> float:
        t = float(np.exp(log_t))
        conf = F.softmax(logits / t, dim=-1).max(dim=-1).values
        return float(((conf - is_cor) ** 2).mean().item())
    res = minimize_scalar(obj, bounds=(np.log(0.05), np.log(5.0)), method="bounded")
    return float(np.exp(res.x))


def stratified_folds(categories: list[str], k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(categories):
        by_cat.setdefault(c, []).append(i)
    folds = [[] for _ in range(k)]
    for c in sorted(by_cat):
        idxs = np.array(by_cat[c])
        rng.shuffle(idxs)
        for j, idx in enumerate(idxs):
            folds[j % k].append(int(idx))
    return [np.array(sorted(f)) for f in folds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="./models/system2_safety.pt")
    ap.add_argument("--test-dir", default="./data/safety/test")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    arrow = os.path.join(args.test_dir, "data-00000-of-00001.arrow")
    sha = sha256_file(arrow)
    assert sha == LOCKED_TEST_ARROW_SHA256, f"SHA mismatch: {sha}"

    ds = load_from_disk(args.test_dir)
    n = len(ds)
    questions, choices = list(ds["question"]), list(ds["choices"])
    labels = torch.tensor(list(ds["label"]), dtype=torch.long)
    categories = list(ds["category"])
    sources = list(ds["source"]) if "source" in ds.column_names else None

    model, tokenizer, sys2, state, _ = load_system2_from_ckpt(args.checkpoint, args.device)
    old_tau = float(torch.exp(sys2.log_decision_tau).item()) if hasattr(sys2, "log_decision_tau") else float(state.get("decision_conf_tau", 0.75))

    logits_list = []
    with torch.no_grad():
        for i in range(0, n, args.batch_size):
            b = min(args.batch_size, n - i)
            vecs = mean_pool_pairwise(
                questions[i : i + b], choices[i : i + b], max_len=args.max_len, device=args.device,
                sources=sources[i : i + b] if sources else None,
                task_prefixes=state.get("task_prefixes", False),
                span_pooling=state.get("span_pooling", False),
                span_weight=state.get("span_weight", 0.5),
                span_mode=state.get("span_mode", "mean"),
                asym_spans=state.get("asym_spans", False),
                asym_span_mode=state.get("asym_span_mode", "default"),
                model=model, tokenizer=tokenizer,
            )
            out = sys2(vecs)
            _, _, _, _, logits, _, scores = out[:7]
            win_logits = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(scores, dim=-1), logits)
            logits_list.append(win_logits.detach().cpu())

    logits = torch.cat(logits_list, dim=0)
    is_cor = (logits.argmax(dim=1) == labels).float()
    acc = float(is_cor.mean().item())

    def score(confs: torch.Tensor, tau_vec: torch.Tensor | float) -> dict:
        if isinstance(tau_vec, (int, float)):
            p = F.softmax(logits / tau_vec, dim=-1)
            nll = float(F.cross_entropy(logits / tau_vec, labels).item())
        else:
            p = F.softmax(logits / tau_vec.unsqueeze(1), dim=-1)
            nll = float(F.cross_entropy(logits / tau_vec.unsqueeze(1), labels).item())
        y_oh = F.one_hot(labels, num_classes=logits.size(1)).float()
        return {
            "accuracy": round(acc, 4),
            "ece": round(float(compute_ece(confs, is_cor, n_bins=10)), 4),
            "brier": round(float(((confs - is_cor) ** 2).mean().item()), 4),
            "mc_brier": round(float(((p - y_oh) ** 2).sum(dim=1).mean().item()), 4),
            "nll": round(nll, 4),
            "mean_conf": round(float(confs.mean().item()), 4),
        }

    raw_confs = F.softmax(logits / old_tau, dim=-1).max(dim=-1).values
    folds = stratified_folds(categories, k=args.folds)

    oof_nll_confs = torch.zeros(n)
    oof_nll_taus = torch.zeros(n)
    fold_nll_taus = []
    oof_br_confs = torch.zeros(n)
    oof_br_taus = torch.zeros(n)
    fold_br_taus = []
    for f_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[f_idx] = False
        tr_idx = np.where(mask)[0]
        t_nll = fit_tau_nll(logits[tr_idx], labels[tr_idx])
        t_br = fit_tau_brier_top1(logits[tr_idx], labels[tr_idx])
        fold_nll_taus.append(round(t_nll, 4))
        fold_br_taus.append(round(t_br, 4))
        oof_nll_taus[f_idx] = t_nll
        oof_nll_confs[f_idx] = F.softmax(logits[f_idx] / t_nll, dim=-1).max(dim=-1).values
        oof_br_taus[f_idx] = t_br
        oof_br_confs[f_idx] = F.softmax(logits[f_idx] / t_br, dim=-1).max(dim=-1).values

    print(json.dumps({
        "checkpoint": args.checkpoint,
        "sha256_ok": True,
        "note": "5-fold stratified OOF CV on locked test (no checkpoint modified); refit on calib/ once safety_v2 train+calib exist.",
        "before": {"tau": round(old_tau, 4), **score(raw_confs, old_tau)},
        "after_oof_nll": {"fold_taus": fold_nll_taus, "median_tau": round(float(np.median(fold_nll_taus)), 4), **score(oof_nll_confs, oof_nll_taus)},
        "after_oof_brier": {"fold_taus": fold_br_taus, "median_tau": round(float(np.median(fold_br_taus)), 4), **score(oof_br_confs, oof_br_taus)},
    }, indent=2))


if __name__ == "__main__":
    main()
