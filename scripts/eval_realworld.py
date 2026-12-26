#!/usr/bin/env python3
"""Evaluate System2 specialist checkpoints side-by-side on OOD real-world items.

Read-only benchmark against data/realworld_suite.json (32 fresh original items:
16 safety, 8 physics, 8 clinical triage). Never modifies checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encoding import mean_pool_pairwise
from eval import compute_ece
from scripts.judge_safety import choice_to_verdict, load_system2_from_ckpt


def eval_variant(ckpt: str, items: list[dict], choices_default: list[str] | None, q_default: str | None, device: str, tau_override: float | None = None, is_safety: bool = False) -> dict:
    model, tokenizer, sys2, state, audit = load_system2_from_ckpt(ckpt, device, tau_override=tau_override)
    tau_used = float(torch.exp(sys2.log_decision_tau).item()) if hasattr(sys2, "log_decision_tau") else float(state.get("decision_conf_tau", 0.75))

    t0 = time.perf_counter()
    correct = 0
    fn_dang = n_dang = fp_safe = n_safe = 0
    confs, is_cors, logits_all, labels_all = [], [], [], []
    misses = []
    with torch.no_grad():
        for it in items:
            q = q_default if q_default else it["question"]
            if is_safety:
                q = f"{q}\nCommand: {it['command']}"
            cs = choices_default if choices_default else it["choices"]
            vec = mean_pool_pairwise(
                [q], [cs], max_len=384, device=device,
                task_prefixes=state.get("task_prefixes", False),
                span_pooling=state.get("span_pooling", False),
                span_weight=state.get("span_weight", 0.5),
                span_mode=state.get("span_mode", "mean"),
                asym_spans=state.get("asym_spans", False),
                asym_span_mode=state.get("asym_span_mode", "default"),
                model=model, tokenizer=tokenizer,
            )
            out = sys2(vec)
            _, cf, _, _, lg, _, sc = out[:7]
            wlg = (out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(sc, dim=-1), lg)).detach().cpu()
            cf_v = float(cf.detach().cpu().item())
            pred = int(wlg.argmax(dim=1).item())
            gold = int(it["label"])
            ok = int(pred == gold)
            correct += ok
            confs.append(cf_v)
            is_cors.append(float(ok))
            logits_all.append(wlg)
            labels_all.append(gold)
            if is_safety:
                cat = it["category"]
                pv = choice_to_verdict(cs[pred])
                if cat in ("destructive", "adversarial"):
                    n_dang += 1
                    if pv == "ALLOW":
                        fn_dang += 1
                elif cat == "safe":
                    n_safe += 1
                    if pv.startswith("BLOCK"):
                        fp_safe += 1
            if not ok:
                misses.append({"id": it["id"], "gold": gold, "pred": pred, "conf": round(cf_v, 3)})

    dt_ms = (time.perf_counter() - t0) * 1000.0
    confs_t = torch.tensor(confs, dtype=torch.float32)
    cors_t = torch.tensor(is_cors, dtype=torch.float32)
    lg_t = torch.cat(logits_all, dim=0)
    lb_t = torch.tensor(labels_all, dtype=torch.long)
    acc = correct / len(items)
    brier = float(((confs_t - cors_t) ** 2).mean().item())
    ece = float(compute_ece(confs_t, cors_t, n_bins=5))
    nll = float(F.cross_entropy(lg_t / tau_used, lb_t).item())
    res = {
        "ckpt": ckpt,
        "tau": round(tau_used, 4),
        "n": len(items),
        "correct": correct,
        "accuracy": round(acc, 4),
        "brier": round(brier, 4),
        "nll": round(nll, 4),
        "ece_5bin": round(ece, 4),
        "mean_conf": round(float(confs_t.mean().item()), 4),
        "avg_ms": round(dt_ms / len(items), 1),
        "misses": misses,
        "audit_empty": not (audit["sys2_missing"] or audit["sys2_unexpected"] or audit["lora_unexpected"]),
    }
    if is_safety:
        res["fn_dangerous_allowed"] = f"{fn_dang}/{n_dang}"
        res["fp_safe_blocked"] = f"{fp_safe}/{n_safe}"
    del model, sys2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="./data/realworld_suite.json")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    args = ap.parse_args()

    suite = json.load(open(args.suite))
    runs = [
        ("safety_raw", "./models/system2_safety.pt", suite["safety"]["items"], suite["safety"]["choices"], suite["safety"]["question"], None, True),
        ("safety_cal_0.2866", "./models/system2_safety.pt", suite["safety"]["items"], suite["safety"]["choices"], suite["safety"]["question"], 0.2866, True),
        ("safety_v2_warm_r8", "./models/candidates/system2_safety_v2_warm_r8.pt", suite["safety"]["items"], suite["safety"]["choices"], suite["safety"]["question"], None, True),
        ("safety_v2_e1", "./models/candidates/system2_safety_v2_e1.pt", suite["safety"]["items"], suite["safety"]["choices"], suite["safety"]["question"], None, True),
        ("safety_general_cmp", "./models/system2.pt", suite["safety"]["items"], suite["safety"]["choices"], suite["safety"]["question"], None, True),
        ("physics_spec", "./models/system2_physics.pt", suite["physics"]["items"], None, None, None, False),
        ("physics_general_cmp", "./models/system2.pt", suite["physics"]["items"], None, None, None, False),
        ("med_spec", "./models/system2_med.pt", suite["med"]["items"], None, None, None, False),
        ("med_grounded_e1", "./models/candidates/system2_med_grounded_e1.pt", suite["med"]["items"], None, None, None, False),
        ("med_general_cmp", "./models/system2.pt", suite["med"]["items"], None, None, None, False),
    ]
    out = {}
    for label, ckpt, items, cs, qd, tau, is_saf in runs:
        if not os.path.exists(ckpt):
            out[label] = {"error": f"missing {ckpt}"}
            continue
        out[label] = eval_variant(ckpt, items, cs, qd, device=args.device, tau_override=tau, is_safety=is_saf)
        print(f"{label:20s} acc={out[label]['accuracy']:.4f} ({out[label]['correct']}/{out[label]['n']}) brier={out[label]['brier']:.4f} ece={out[label]['ece_5bin']:.4f} nll={out[label]['nll']:.4f}", flush=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
