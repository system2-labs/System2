#!/usr/bin/env python3
"""Ephemeral Modal L4 BF16 autoresearch runner for System2 ThoughtHeads.

Always run with `modal run scripts/modal_autoresearch.py` (never `modal deploy`)
so billing stops immediately when the sweep finishes.

Modes:
  - cached (default): encode frozen ModernBERT-Large-Instruct embeddings once in BF16,
    then sweep single-change ThoughtHead/Judger/calibration hypotheses in seconds each.
  - e2e: run full ModernBERT-Large-Instruct + LoRA + 5 ThoughtHeads in BF16 autocast
    to verify winning configs end-to-end (including LoRA r=8 vs r=32).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "system2-autoresearch-ephemeral"
L4_USD_PER_SEC = 0.835 / 3600.0  # $0.80/hr GPU + ~$0.035/hr light CPU/RAM overhead

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers==5.17.0",
        "huggingface-hub>=1.5.0,<2.0",
        "datasets==4.4.1",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "pyarrow>=18.0.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
    )
    .add_local_file(str(REPO_ROOT / "bert.py"), "/app/bert.py")
    .add_local_file(str(REPO_ROOT / "encoding.py"), "/app/encoding.py")
    .add_local_file(str(REPO_ROOT / "heads.py"), "/app/heads.py")
    .add_local_file(str(REPO_ROOT / "lora.py"), "/app/lora.py")
    .add_local_file(str(REPO_ROOT / "system.py"), "/app/system.py")
    .add_local_file(str(REPO_ROOT / "eval.py"), "/app/eval.py")
    .add_local_file(str(REPO_ROOT / "data.py"), "/app/data.py")
    .add_local_file(str(REPO_ROOT / "mote.py"), "/app/mote.py")
    .add_local_dir(
        str(REPO_ROOT / "data" / "physics_grounded_expanded"),
        "/app/data/physics_grounded_expanded",
        ignore=["cache-*.arrow"],
    )
    .add_local_dir(
        str(REPO_ROOT / "data" / "med_expanded"),
        "/app/data/med_expanded",
        ignore=["cache-*.arrow"],
    )
    .add_local_dir(
        str(REPO_ROOT / "data" / "med_grounded_expanded"),
        "/app/data/med_grounded_expanded",
        ignore=["cache-*.arrow"],
    )
    .add_local_dir(
        str(REPO_ROOT / "data" / "safety_v2"),
        "/app/data/safety_v2",
        ignore=["cache-*.arrow"],
    )
    .add_local_dir(
        str(REPO_ROOT / "data" / "safety_v3"),
        "/app/data/safety_v3",
        ignore=["cache-*.arrow"],
    )
    .add_local_dir(
        str(REPO_ROOT / "data" / "safety_v4"),
        "/app/data/safety_v4",
        ignore=["cache-*.arrow"],
    )
    .add_local_file(
        str(REPO_ROOT / "models" / "system2_safety.pt"),
        "/app/models/system2_safety.pt",
    )
)


CACHED_EXPERIMENTS = [
    {"name": "H0_baseline", "judge_cal_smoothing": 0.17, "lambda_ens_ce": 0.0, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H1_cal_smooth_0", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.0, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H2_ens_ce_05", "judge_cal_smoothing": 0.17, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H3_h1_plus_h2", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H4_conf_hybrid", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "hybrid", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H5_reg_drop01_wd01", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.1, "weight_decay": 0.01, "consensus_features": False, "post_hoc_tau": False},
    {"name": "H6_consensus", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": True, "post_hoc_tau": False},
    {"name": "H7_h3_temp_scale", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": True},
    {"name": "H8_h5_consensus_tau", "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.5, "decision_conf_mode": "softmax", "detach_conf": True, "head_dropout": 0.1, "weight_decay": 0.01, "consensus_features": True, "post_hoc_tau": True},
]

E2E_EXPERIMENTS = [
    {"name": "E0_baseline_r8", "lora_r": 8, "lora_alpha": 8, "judge_cal_smoothing": 0.17, "lambda_ens_ce": 0.0, "head_dropout": 0.0, "weight_decay": 0.0, "consensus_features": False, "post_hoc_tau": False},
    {"name": "E1_clean_r8", "lora_r": 8, "lora_alpha": 8, "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.0, "head_dropout": 0.1, "weight_decay": 0.01, "consensus_features": False, "post_hoc_tau": True},
    {"name": "E2_clean_r32", "lora_r": 32, "lora_alpha": 32, "judge_cal_smoothing": 0.0, "lambda_ens_ce": 0.0, "head_dropout": 0.1, "weight_decay": 0.01, "consensus_features": False, "post_hoc_tau": True},
]


@app.function(image=image, gpu="L4", timeout=1800)
def run_cached_sweep(domain: str, epochs: int = 8, batch_size: int = 64, encode_bs: int = 64, max_len: int = 384, seed: int = 42, max_runs: int = 10) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from scipy.optimize import minimize_scalar

    sys.path.insert(0, "/app")
    from bert import get_bert
    from encoding import mean_pool_pairwise
    from eval import compute_ece
    from system import System2

    device = "cuda"
    t_start = time.perf_counter()
    data_path = f"/app/data/{domain}"
    ds = load_from_disk(data_path)
    tr_full = ds["train"]
    te_ds = ds["test"]

    # Split 15% of train as val (strictly never tune or fit tau on test!)
    rng = np.random.default_rng(seed)
    n_tr_full = len(tr_full)
    perm = rng.permutation(n_tr_full)
    n_val = max(100, int(0.15 * n_tr_full))
    val_idx = sorted(perm[:n_val].tolist())
    tr_idx = sorted(perm[n_val:].tolist())

    tokenizer, model = get_bert("answerdotai/ModernBERT-Large-Instruct")
    model.to(device)
    model.eval()

    def encode_split(split_ds, indices=None):
        qs = list(split_ds["question"])
        cs = list(split_ds["choices"])
        ls = list(split_ds["label"])
        srcs = list(split_ds["source"]) if "source" in split_ds.column_names else None
        if indices is not None:
            qs = [qs[i] for i in indices]
            cs = [cs[i] for i in indices]
            ls = [ls[i] for i in indices]
            srcs = [srcs[i] for i in indices] if srcs else None
        chunks = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(qs), encode_bs):
                b = min(encode_bs, len(qs) - i)
                v = mean_pool_pairwise(
                    qs[i : i + b], cs[i : i + b],
                    max_len=max_len, device=device,
                    sources=srcs[i : i + b] if srcs else None,
                    asym_spans=True, asym_span_mode="choice_forward",
                    model=model, tokenizer=tokenizer,
                )
                chunks.append(v.to(torch.bfloat16).cpu())
        return torch.cat(chunks, dim=0), torch.tensor(ls, dtype=torch.long)

    t_enc = time.perf_counter()
    tr_vecs, tr_labs = encode_split(tr_full, tr_idx)
    val_vecs, val_labs = encode_split(tr_full, val_idx)
    te_vecs, te_labs = encode_split(te_ds)
    enc_s = time.perf_counter() - t_enc
    del model
    torch.cuda.empty_cache()

    tr_vecs = tr_vecs.to(device)
    tr_labs = tr_labs.to(device)
    val_vecs = val_vecs.to(device)
    val_labs = val_labs.to(device)
    te_vecs = te_vecs.to(device)
    te_labs = te_labs.to(device)

    def eval_logits(sys2, vecs, labs, tau_override=None):
        sys2.eval()
        logits_all, confs_all = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(labs), 128):
                out = sys2(vecs[i : i + 128].float())
                _, conf, _, _, logits, _, scores = out[:7]
                win_logits = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(scores, dim=-1), logits)
                logits_all.append(win_logits.float().cpu())
                confs_all.append(conf.float().cpu())
        lg = torch.cat(logits_all, dim=0)
        cf = torch.cat(confs_all, dim=0)
        lb = labs.cpu()
        if tau_override is not None:
            cf = F.softmax(lg / tau_override, dim=-1).max(dim=-1).values
            tau_used = tau_override
        else:
            tau_used = float(torch.exp(sys2.log_decision_tau).item()) if hasattr(sys2, "log_decision_tau") else 0.75
        is_cor = (lg.argmax(dim=1) == lb).float()
        acc = float(is_cor.mean().item())
        brier = float(((cf - is_cor) ** 2).mean().item())
        ece = float(compute_ece(cf, is_cor, n_bins=10))
        probs = F.softmax(lg / tau_used, dim=-1)
        y_oh = F.one_hot(lb, num_classes=lg.size(1)).float()
        mc_brier = float(((probs - y_oh) ** 2).sum(dim=1).mean().item())
        nll = float(F.cross_entropy(lg / tau_used, lb).item())
        metric = 0.5 * acc + 0.5 * (1.0 - brier)
        return dict(metric=metric, accuracy=acc, brier=brier, mc_brier=mc_brier, nll=nll, ece=ece, mean_conf=float(cf.mean().item()), tau=tau_used), lg, lb

    results = []
    for cfg in CACHED_EXPERIMENTS[:max_runs]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        sys2 = System2(
            num_heads=5, pairwise=True, head_layers=2,
            diff_features=True, head_mlp_dim=256,
            head_dropout=cfg["head_dropout"],
            judger_residual=True, judger_mlp_dim=64, judger_num_heads=8, judger_dropout=cfg["head_dropout"],
            margin_features=True, consensus_features=cfg["consensus_features"],
            ensemble_temp=1.8, margin_gamma=0.2, veto_blend=0.4,
            head_weights=[1.0, 1.0, 1.1, 1.0, 0.5],
            head_norm_logits=True,
            judger_soft_emb=True, judger_soft_tau=1.0,
            decision_conf=True, decision_conf_mode=cfg["decision_conf_mode"],
            decision_conf_tau=0.75, decision_conf_alpha=0.3, decision_conf_learnable=True,
        ).to(device)

        head_params, judge_params, tau_params = [], [], []
        for pname, p in sys2.named_parameters():
            if not p.requires_grad:
                continue
            if "log_decision_tau" in pname:
                tau_params.append(p)
            elif pname.startswith("judger."):
                judge_params.append(p)
            else:
                head_params.append(p)
        opt = torch.optim.AdamW([
            {"params": head_params, "lr": 1e-3, "weight_decay": cfg["weight_decay"]},
            {"params": judge_params, "lr": 3e-4, "weight_decay": cfg["weight_decay"]},
            {"params": tau_params, "lr": 1e-2, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        n_tr = len(tr_labs)
        for ep in range(epochs):
            sys2.train()
            order = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = order[i : i + batch_size]
                vecs = tr_vecs[idx].float()
                lab = tr_labs[idx]
                b = len(lab)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = sys2(vecs, detach_judger=True)
                    best, conf, pruned, confs, logits, emb, scores = out[:7]
                    win_logits = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(scores, dim=-1), logits)
                logits_f = logits.float()
                win_logits_f = win_logits.float()
                confs_f = confs.float()
                conf_f = conf.float()
                scores_f = scores.float()
                emb_f = emb.float()
                ce = torch.stack([F.cross_entropy(h, lab, label_smoothing=0.05) for h in logits_f.unbind(1)]).mean()
                if cfg["lambda_ens_ce"] > 0.0:
                    ens_ce = F.cross_entropy(win_logits_f, lab)
                    task_loss = (1.0 - cfg["lambda_ens_ce"]) * ce + cfg["lambda_ens_ce"] * ens_ce
                else:
                    task_loss = ce
                with torch.no_grad():
                    hc = (logits_f.argmax(dim=-1) == lab.unsqueeze(1)).float()
                cal_loss = F.binary_cross_entropy(confs_f.clamp(1e-6, 1 - 1e-6), hc)
                with torch.no_grad():
                    j_targets = F.softmax((-torch.stack([F.cross_entropy(h, lab, reduction="none") for h in logits_f.unbind(1)], dim=1)) / 0.55, dim=-1)
                j_logp = F.log_softmax(scores_f, dim=-1)
                judge_loss = -(j_targets * j_logp).sum(dim=-1).mean()
                with torch.no_grad():
                    is_cor = (win_logits_f.argmax(dim=-1) == lab).float()
                    s = cfg["judge_cal_smoothing"]
                    tgt_cal = is_cor * (1.0 - 2.0 * s) + s
                judge_cal_loss = F.binary_cross_entropy(conf_f.clamp(1e-6, 1 - 1e-6), tgt_cal)
                # Pairwise diversity
                hn = F.normalize(emb_f, dim=-1)
                sim = torch.bmm(hn, hn.transpose(1, 2))
                eye = torch.eye(sim.size(1), device=device).unsqueeze(0)
                div_loss = ((sim * (1 - eye)) ** 2).mean()
                # Hard candidate margin
                m_losses = []
                for h in logits_f.unbind(1):
                    cs = h.gather(1, lab.unsqueeze(1))
                    lm = torch.clamp(1.0 - (cs - h), min=0.0)
                    mask = torch.ones_like(lm).scatter_(1, lab.unsqueeze(1), 0.0)
                    ml = torch.where(mask.bool(), lm, torch.full_like(lm, -1e9))
                    m_losses.append(torch.clamp(ml.max(dim=1).values, min=0.0))
                cand_margin_loss = torch.stack(m_losses).mean()
                loss = task_loss + 0.5 * cal_loss + 0.15 * judge_loss + 0.06 * judge_cal_loss + 0.01 * div_loss + 0.04 * cand_margin_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sys2.parameters(), 1.0)
                opt.step()
            sched.step()

        # Evaluate on val first (and fit post-hoc tau strictly on val if enabled)
        val_m, val_lg, val_lb = eval_logits(sys2, val_vecs, val_labs)
        tau_fit = None
        if cfg["post_hoc_tau"]:
            res = minimize_scalar(
                lambda lt: float(F.cross_entropy(val_lg / float(np.exp(lt)), val_lb).item()),
                bounds=(np.log(0.1), np.log(5.0)), method="bounded",
            )
            tau_fit = float(np.exp(res.x))
            val_m, _, _ = eval_logits(sys2, val_vecs, val_labs, tau_override=tau_fit)

        te_m, _, _ = eval_logits(sys2, te_vecs, te_labs, tau_override=tau_fit)
        elapsed = time.perf_counter() - t0
        results.append({
            "name": cfg["name"],
            "domain": domain,
            "val_metric": round(val_m["metric"], 4),
            "metric": round(te_m["metric"], 4),
            "accuracy": round(te_m["accuracy"], 4),
            "brier": round(te_m["brier"], 4),
            "mc_brier": round(te_m["mc_brier"], 4),
            "nll": round(te_m["nll"], 4),
            "ece": round(te_m["ece"], 4),
            "mean_conf": round(te_m["mean_conf"], 4),
            "tau": round(te_m["tau"], 4),
            "train_s": round(elapsed, 2),
            "est_usd": round(elapsed * L4_USD_PER_SEC, 5),
        })
        print(json.dumps(results[-1]), flush=True)

    total_s = time.perf_counter() - t_start
    return {
        "domain": domain,
        "gpu": torch.cuda.get_device_name(0),
        "n_train": len(tr_idx),
        "n_val": len(val_idx),
        "n_test": len(te_labs),
        "encode_s": round(enc_s, 2),
        "total_s": round(total_s, 2),
        "est_total_usd": round(total_s * L4_USD_PER_SEC, 5),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "results": results,
    }


@app.function(image=image, gpu="L4", timeout=2400)
def run_e2e_lora(domain: str, epochs: int = 3, batch_size: int = 16, max_len: int = 256, seed: int = 42, max_runs: int = 3) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from scipy.optimize import minimize_scalar

    sys.path.insert(0, "/app")
    from bert import get_bert
    from encoding import mean_pool_pairwise
    from eval import compute_ece
    from lora import apply_lora
    from system import System2

    device = "cuda"
    t_start = time.perf_counter()
    ds = load_from_disk(f"/app/data/{domain}")
    tr_full, te_ds = ds["train"], ds["test"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr_full))
    n_val = max(100, int(0.15 * len(tr_full)))
    val_idx = sorted(perm[:n_val].tolist())
    tr_idx = sorted(perm[n_val:].tolist())

    def slice_ds(d, idxs):
        return {
            "question": [d["question"][i] for i in idxs],
            "choices": [d["choices"][i] for i in idxs],
            "label": [d["label"][i] for i in idxs],
            "source": [d["source"][i] for i in idxs] if "source" in d.column_names else None,
        }

    tr_d = slice_ds(tr_full, tr_idx)
    val_d = slice_ds(tr_full, val_idx)
    te_d = slice_ds(te_ds, list(range(len(te_ds))))

    results = []
    for cfg in E2E_EXPERIMENTS[:max_runs]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        tokenizer, model = get_bert("answerdotai/ModernBERT-Large-Instruct")
        model.to(device)
        for p in model.parameters():
            p.requires_grad = False
        apply_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"], num_layers=8)
        lora_params = [p for n, p in model.named_parameters() if "lora_" in n]

        sys2 = System2(
            num_heads=5, pairwise=True, head_layers=2,
            diff_features=True, head_mlp_dim=256,
            head_dropout=cfg["head_dropout"],
            judger_residual=True, judger_mlp_dim=64, judger_num_heads=8, judger_dropout=cfg["head_dropout"],
            margin_features=True, consensus_features=cfg["consensus_features"],
            ensemble_temp=1.8, margin_gamma=0.2, veto_blend=0.4,
            head_weights=[1.0, 1.0, 1.1, 1.0, 0.5],
            head_norm_logits=True,
            judger_soft_emb=True, judger_soft_tau=1.0,
            decision_conf=True, decision_conf_mode="softmax",
            decision_conf_tau=0.75, decision_conf_alpha=0.3, decision_conf_learnable=True,
        ).to(device)

        head_params = [p for n, p in sys2.named_parameters() if not n.startswith("judger.") and "log_decision_tau" not in n]
        judge_params = [p for n, p in sys2.named_parameters() if n.startswith("judger.")]
        tau_params = [p for n, p in sys2.named_parameters() if "log_decision_tau" in n]
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": 2e-4, "weight_decay": cfg["weight_decay"]},
            {"params": head_params, "lr": 1e-3, "weight_decay": cfg["weight_decay"]},
            {"params": judge_params, "lr": 3e-4, "weight_decay": cfg["weight_decay"]},
            {"params": tau_params, "lr": 1e-2, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        n_tr = len(tr_d["label"])
        for ep in range(epochs):
            model.train()
            sys2.train()
            order = rng.permutation(n_tr).tolist()
            for i in range(0, n_tr, batch_size):
                idxs = order[i : i + batch_size]
                qs = [tr_d["question"][j] for j in idxs]
                cs = [tr_d["choices"][j] for j in idxs]
                srcs = [tr_d["source"][j] for j in idxs] if tr_d["source"] else None
                lab = torch.tensor([tr_d["label"][j] for j in idxs], device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vecs = mean_pool_pairwise(
                        qs, cs, max_len=max_len, device=device, with_grad=True,
                        sources=srcs, asym_spans=True, asym_span_mode="choice_forward",
                        model=model, tokenizer=tokenizer,
                    )
                    out = sys2(vecs, detach_judger=True)
                    best, conf, pruned, confs, logits, emb, scores = out[:7]
                    win_logits = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(scores, dim=-1), logits)
                logits_f = logits.float()
                win_logits_f = win_logits.float()
                confs_f = confs.float()
                conf_f = conf.float()
                scores_f = scores.float()
                emb_f = emb.float()
                ce = torch.stack([F.cross_entropy(h, lab, label_smoothing=0.05) for h in logits_f.unbind(1)]).mean()
                task_loss = (1.0 - cfg["lambda_ens_ce"]) * ce + cfg["lambda_ens_ce"] * F.cross_entropy(win_logits_f, lab) if cfg["lambda_ens_ce"] > 0 else ce
                with torch.no_grad():
                    hc = (logits_f.argmax(dim=-1) == lab.unsqueeze(1)).float()
                cal_loss = F.binary_cross_entropy(confs_f.clamp(1e-6, 1 - 1e-6), hc)
                with torch.no_grad():
                    j_targets = F.softmax((-torch.stack([F.cross_entropy(h, lab, reduction="none") for h in logits_f.unbind(1)], dim=1)) / 0.55, dim=-1)
                judge_loss = -(j_targets * F.log_softmax(scores_f, dim=-1)).sum(dim=-1).mean()
                with torch.no_grad():
                    is_cor = (win_logits_f.argmax(dim=-1) == lab).float()
                    s = cfg["judge_cal_smoothing"]
                    tgt_cal = is_cor * (1.0 - 2.0 * s) + s
                judge_cal_loss = F.binary_cross_entropy(conf_f.clamp(1e-6, 1 - 1e-6), tgt_cal)
                hn = F.normalize(emb_f, dim=-1)
                sim = torch.bmm(hn, hn.transpose(1, 2))
                eye = torch.eye(sim.size(1), device=device).unsqueeze(0)
                div_loss = ((sim * (1 - eye)) ** 2).mean()
                loss = task_loss + 0.5 * cal_loss + 0.15 * judge_loss + 0.06 * judge_cal_loss + 0.01 * div_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(sys2.parameters()) + lora_params, 1.0)
                opt.step()
            sched.step()

        def eval_split(d, tau_override=None):
            model.eval()
            sys2.eval()
            lgs, cfs = [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(d["label"]), 32):
                    b = min(32, len(d["label"]) - i)
                    v = mean_pool_pairwise(
                        d["question"][i : i + b], d["choices"][i : i + b], max_len=max_len, device=device,
                        sources=d["source"][i : i + b] if d["source"] else None,
                        asym_spans=True, asym_span_mode="choice_forward",
                        model=model, tokenizer=tokenizer,
                    )
                    out = sys2(v)
                    _, cf, _, _, lg, _, sc = out[:7]
                    wlg = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(sc, dim=-1), lg)
                    lgs.append(wlg.float().cpu())
                    cfs.append(cf.float().cpu())
            lg = torch.cat(lgs, dim=0)
            cf = torch.cat(cfs, dim=0)
            lb = torch.tensor(d["label"], dtype=torch.long)
            if tau_override is not None:
                cf = F.softmax(lg / tau_override, dim=-1).max(dim=-1).values
                tau_used = tau_override
            else:
                tau_used = float(torch.exp(sys2.log_decision_tau).item())
            is_cor = (lg.argmax(dim=1) == lb).float()
            acc = float(is_cor.mean().item())
            brier = float(((cf - is_cor) ** 2).mean().item())
            ece = float(compute_ece(cf, is_cor, n_bins=10))
            nll = float(F.cross_entropy(lg / tau_used, lb).item())
            return dict(metric=0.5 * acc + 0.5 * (1.0 - brier), accuracy=acc, brier=brier, nll=nll, ece=ece, mean_conf=float(cf.mean().item()), tau=tau_used), lg, lb

        val_m, val_lg, val_lb = eval_split(val_d)
        tau_fit = None
        if cfg["post_hoc_tau"]:
            r = minimize_scalar(lambda lt: float(F.cross_entropy(val_lg / float(np.exp(lt)), val_lb).item()), bounds=(np.log(0.1), np.log(5.0)), method="bounded")
            tau_fit = float(np.exp(r.x))
            val_m, _, _ = eval_split(val_d, tau_override=tau_fit)
        te_m, _, _ = eval_split(te_d, tau_override=tau_fit)
        elapsed = time.perf_counter() - t0
        results.append({
            "name": cfg["name"],
            "domain": domain,
            "lora_r": cfg["lora_r"],
            "val_metric": round(val_m["metric"], 4),
            "metric": round(te_m["metric"], 4),
            "accuracy": round(te_m["accuracy"], 4),
            "brier": round(te_m["brier"], 4),
            "nll": round(te_m["nll"], 4),
            "ece": round(te_m["ece"], 4),
            "mean_conf": round(te_m["mean_conf"], 4),
            "tau": round(te_m["tau"], 4),
            "train_s": round(elapsed, 2),
            "est_usd": round(elapsed * L4_USD_PER_SEC, 5),
        })
        print(json.dumps(results[-1]), flush=True)
        del model, sys2, opt
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_start
    return {
        "domain": domain,
        "gpu": torch.cuda.get_device_name(0),
        "total_s": round(total_s, 2),
        "est_total_usd": round(total_s * L4_USD_PER_SEC, 5),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "results": results,
    }


@app.function(image=image, gpu="L4", timeout=1800)
def train_and_export_e1(domain: str, epochs: int = 4, batch_size: int = 16, max_len: int = 256, seed: int = 42, lora_r: int = 8, tau_min: float = 0.45, tau_max: float = 2.0, init_ckpt: str = "", lr_scale: float = 1.0, head_dropout: float = 0.1, weight_decay: float = 0.01, lambda_cand_margin: float = 0.0, bert_model: str = "answerdotai/ModernBERT-Large-Instruct") -> dict:
    import io
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from scipy.optimize import minimize_scalar

    sys.path.insert(0, "/app")
    from bert import get_bert
    from encoding import mean_pool_pairwise
    from eval import compute_ece
    from lora import apply_lora
    from system import System2

    device = "cuda"
    t0 = time.perf_counter()
    ds = load_from_disk(f"/app/data/{domain}")

    def slice_ds(d, idxs=None):
        n = len(d)
        if idxs is None:
            idxs = list(range(n))
        return {
            "question": [d["question"][i] for i in idxs],
            "choices": [d["choices"][i] for i in idxs],
            "label": [d["label"][i] for i in idxs],
            "source": [d["source"][i] for i in idxs] if "source" in d.column_names else None,
        }

    if "calib" in ds and "val" in ds:
        tr_d = slice_ds(ds["train"])
        val_d = slice_ds(ds["val"])
        cal_d = slice_ds(ds["calib"])
        te_d = slice_ds(ds["test"])
    else:
        tr_full = ds["train"]
        rng_s = np.random.default_rng(seed)
        perm = rng_s.permutation(len(tr_full))
        n_v = max(100, int(0.15 * len(tr_full)))
        val_d = slice_ds(tr_full, sorted(perm[:n_v].tolist()))
        cal_d = val_d
        tr_d = slice_ds(tr_full, sorted(perm[n_v:].tolist()))
        te_d = slice_ds(ds["test"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer, model = get_bert(bert_model)
    model.to(device)
    hidden_size = int(getattr(model.config, "hidden_size", 1024))
    for p in model.parameters():
        p.requires_grad = False
    apply_lora(model, r=lora_r, alpha=lora_r, num_layers=8)

    sys2 = System2(
        num_heads=5, pairwise=True, head_layers=2,
        diff_features=True, head_mlp_dim=256,
        head_dropout=head_dropout,
        judger_residual=True, judger_mlp_dim=64, judger_num_heads=8, judger_dropout=head_dropout,
        margin_features=True, consensus_features=False,
        ensemble_temp=0.74 if init_ckpt else 1.8, margin_gamma=0.0 if init_ckpt else 0.2, veto_blend=0.0 if init_ckpt else 0.4,
        head_weights=[1.0, 1.0, 1.1, 1.0, 0.5],
        head_norm_logits=True,
        judger_soft_emb=True, judger_soft_tau=1.0,
        decision_conf=True, decision_conf_mode="softmax",
        decision_conf_tau=0.75, decision_conf_alpha=0.3, decision_conf_learnable=True,
        hidden_size=hidden_size,
    ).to(device)

    if init_ckpt:
        st = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        if "lora" in st and st["lora"]:
            model.load_state_dict(st["lora"], strict=False)
        sys2.load_state_dict(st["sys2"], strict=False)
        print(f"Warm-started from {init_ckpt}", flush=True)

    lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
    head_params = [p for n, p in sys2.named_parameters() if not n.startswith("judger.") and "log_decision_tau" not in n]
    judge_params = [p for n, p in sys2.named_parameters() if n.startswith("judger.")]
    tau_params = [p for n, p in sys2.named_parameters() if "log_decision_tau" in n]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 2e-4 * lr_scale, "weight_decay": weight_decay},
        {"params": head_params, "lr": 1e-3 * lr_scale, "weight_decay": weight_decay},
        {"params": judge_params, "lr": 3e-4 * lr_scale, "weight_decay": weight_decay},
        {"params": tau_params, "lr": 1e-2, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_tr = len(tr_d["label"])
    for ep in range(epochs):
        model.train()
        sys2.train()
        order = rng.permutation(n_tr).tolist()
        ep_loss = 0.0
        steps = 0
        for i in range(0, n_tr, batch_size):
            idxs = order[i : i + batch_size]
            qs = [tr_d["question"][j] for j in idxs]
            cs = [tr_d["choices"][j] for j in idxs]
            srcs = [tr_d["source"][j] for j in idxs] if tr_d["source"] else None
            lab = torch.tensor([tr_d["label"][j] for j in idxs], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vecs = mean_pool_pairwise(
                    qs, cs, max_len=max_len, device=device, with_grad=True,
                    sources=srcs, asym_spans=True, asym_span_mode="choice_forward",
                    model=model, tokenizer=tokenizer,
                )
                out = sys2(vecs, detach_judger=True)
                best, conf, pruned, confs, logits, emb, scores = out[:7]
                win_logits = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(scores, dim=-1), logits)
            logits_f = logits.float()
            win_logits_f = win_logits.float()
            confs_f, conf_f, scores_f, emb_f = confs.float(), conf.float(), scores.float(), emb.float()
            ce = torch.stack([F.cross_entropy(h, lab, label_smoothing=0.05) for h in logits_f.unbind(1)]).mean()
            with torch.no_grad():
                hc = (logits_f.argmax(dim=-1) == lab.unsqueeze(1)).float()
            cal_loss = F.binary_cross_entropy(confs_f.clamp(1e-6, 1 - 1e-6), hc)
            with torch.no_grad():
                j_targets = F.softmax((-torch.stack([F.cross_entropy(h, lab, reduction="none") for h in logits_f.unbind(1)], dim=1)) / 0.55, dim=-1)
            judge_loss = -(j_targets * F.log_softmax(scores_f, dim=-1)).sum(dim=-1).mean()
            with torch.no_grad():
                is_cor = (win_logits_f.argmax(dim=-1) == lab).float()
            judge_cal_loss = F.binary_cross_entropy(conf_f.clamp(1e-6, 1 - 1e-6), is_cor)
            hn = F.normalize(emb_f, dim=-1)
            sim = torch.bmm(hn, hn.transpose(1, 2))
            eye = torch.eye(sim.size(1), device=device).unsqueeze(0)
            div_loss = ((sim * (1 - eye)) ** 2).mean()
            cand_margin_loss = torch.tensor(0.0, device=device)
            if lambda_cand_margin > 0.0:
                m_losses = []
                for h in logits_f.unbind(1):
                    cs_v = h.gather(1, lab.unsqueeze(1))
                    lm = torch.clamp(1.0 - (cs_v - h), min=0.0)
                    mask = torch.ones_like(lm).scatter_(1, lab.unsqueeze(1), 0.0)
                    ml = torch.where(mask.bool(), lm, torch.full_like(lm, -1e9))
                    m_losses.append(torch.clamp(ml.max(dim=1).values, min=0.0))
                cand_margin_loss = torch.stack(m_losses).mean()
            loss = ce + 0.5 * cal_loss + 0.15 * judge_loss + 0.06 * judge_cal_loss + 0.01 * div_loss + lambda_cand_margin * cand_margin_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(sys2.parameters()) + lora_params, 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        print(f"[{domain}] ep {ep+1}/{epochs} loss={ep_loss/max(1,steps):.4f}", flush=True)

    def eval_split(d, tau_override=None):
        model.eval()
        sys2.eval()
        lgs, cfs = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(d["label"]), 32):
                b = min(32, len(d["label"]) - i)
                v = mean_pool_pairwise(
                    d["question"][i : i + b], d["choices"][i : i + b], max_len=max_len, device=device,
                    sources=d["source"][i : i + b] if d["source"] else None,
                    asym_spans=True, asym_span_mode="choice_forward",
                    model=model, tokenizer=tokenizer,
                )
                out = sys2(v)
                _, cf, _, _, lg, _, sc = out[:7]
                wlg = out[7] if len(out) > 7 else torch.einsum("bn,bnc->bc", torch.softmax(sc, dim=-1), lg)
                lgs.append(wlg.float().cpu())
                cfs.append(cf.float().cpu())
        lg = torch.cat(lgs, dim=0)
        cf = torch.cat(cfs, dim=0)
        lb = torch.tensor(d["label"], dtype=torch.long)
        tau_used = tau_override if tau_override is not None else float(torch.exp(sys2.log_decision_tau).item())
        if tau_override is not None:
            cf = F.softmax(lg / tau_override, dim=-1).max(dim=-1).values
        is_cor = (lg.argmax(dim=1) == lb).float()
        acc = float(is_cor.mean().item())
        brier = float(((cf - is_cor) ** 2).mean().item())
        ece = float(compute_ece(cf, is_cor, n_bins=10))
        nll = float(F.cross_entropy(lg / tau_used, lb).item())
        return dict(metric=round(0.5 * acc + 0.5 * (1.0 - brier), 4), accuracy=round(acc, 4), brier=round(brier, 4), nll=round(nll, 4), ece=round(ece, 4), mean_conf=round(float(cf.mean().item()), 4), tau=round(tau_used, 4)), lg, lb

    val_m, _, _ = eval_split(val_d)
    _, cal_lg, cal_lb = eval_split(cal_d)
    res_tau = minimize_scalar(lambda lt: float(F.cross_entropy(cal_lg / float(np.exp(lt)), cal_lb).item()), bounds=(np.log(0.1), np.log(5.0)), method="bounded")
    tau_raw = float(np.exp(res_tau.x))
    tau_clamped = float(np.clip(tau_raw, tau_min, tau_max))
    with torch.no_grad():
        sys2.log_decision_tau.fill_(float(np.log(tau_clamped)))
    te_m_raw, _, _ = eval_split(te_d, tau_override=tau_raw)
    te_m, _, _ = eval_split(te_d, tau_override=tau_clamped)

    save_dict = {
        "sys2": {k: v.cpu() for k, v in sys2.state_dict().items()},
        "lora": {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k},
        "lora_config": {"r": lora_r, "alpha": lora_r, "num_layers": 8, "train_norms": False},
        "bert_model": bert_model,
        "hidden_size": hidden_size,
        "max_len": max_len,
        "dynamic_len": True,
        "ensemble_heads": True,
        "judge_cal_smoothing": 0.0,
        "lambda_ens_ce": 0.0,
        "ensemble_temp": 1.8,
        "margin_features": True,
        "consensus_features": False,
        "head_dropout": head_dropout,
        "judger_residual": True,
        "judger_mlp_dim": 64,
        "judger_num_heads": 8,
        "judger_dropout": head_dropout,
        "head_mlp_dim": 256,
        "margin_gamma": 0.0 if init_ckpt else 0.2,
        "veto_blend": 0.0 if init_ckpt else 0.4,
        "cand_margin_mode": "hard" if lambda_cand_margin > 0 else "mean",
        "lambda_cand_margin": lambda_cand_margin,
        "ensemble_temp": 0.74 if init_ckpt else 1.8,
        "asym_spans": True,
        "asym_span_mode": "choice_forward",
        "head_weights": [1.0, 1.0, 1.1, 1.0, 0.5],
        "head_norm_logits": True,
        "judger_soft_emb": True,
        "judger_soft_tau": 1.0,
        "decision_conf": True,
        "decision_conf_mode": "softmax",
        "decision_conf_tau": tau_clamped,
        "decision_conf_learnable": True,
        "decision_conf_alpha": 0.3,
        "source_domain": domain,
    }
    buf = io.BytesIO()
    torch.save(save_dict, buf)
    elapsed = time.perf_counter() - t0
    return {
        "domain": domain,
        "n_train": n_tr,
        "n_val": len(val_d["label"]),
        "n_calib": len(cal_d["label"]),
        "n_test": len(te_d["label"]),
        "val_raw": val_m,
        "tau_raw_fit": round(tau_raw, 4),
        "tau_clamped": round(tau_clamped, 4),
        "test_with_tau_raw": te_m_raw,
        "test_with_tau_clamped": te_m,
        "elapsed_s": round(elapsed, 2),
        "est_usd": round(elapsed * L4_USD_PER_SEC, 5),
        "ckpt_bytes": buf.getvalue(),
    }


@app.local_entrypoint()
def main(mode: str = "cached", domain: str = "physics_grounded_expanded", epochs: int = 8, max_runs: int = 9, max_len: int = 384, out: str = "", save_ckpt: str = "", lora_r: int = 8, init_ckpt: str = "", lr_scale: float = 1.0, head_dropout: float = 0.1, weight_decay: float = 0.01, lambda_cand_margin: float = 0.0, tau_min: float = 0.45, tau_max: float = 2.0, bert_model: str = "answerdotai/ModernBERT-Large-Instruct"):
    if mode == "cached":
        res = run_cached_sweep.remote(domain=domain, epochs=epochs, max_len=max_len, max_runs=max_runs)
    elif mode == "e2e":
        res = run_e2e_lora.remote(domain=domain, epochs=epochs, max_len=max_len, max_runs=max_runs)
    elif mode == "export":
        res = train_and_export_e1.remote(domain=domain, epochs=epochs, max_len=max_len, lora_r=lora_r, init_ckpt=init_ckpt, lr_scale=lr_scale, head_dropout=head_dropout, weight_decay=weight_decay, lambda_cand_margin=lambda_cand_margin, tau_min=tau_min, tau_max=tau_max, bert_model=bert_model)
        raw_bytes = res.pop("ckpt_bytes")
        if save_ckpt:
            p = Path(save_ckpt)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw_bytes)
            res["saved_ckpt"] = str(p)
            res["ckpt_mb"] = round(len(raw_bytes) / (1024 * 1024), 2)
    else:
        raise SystemExit(f"Unknown mode: {mode}")
    text = json.dumps(res, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + "\n")
