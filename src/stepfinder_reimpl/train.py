"""Huấn luyện và đánh giá bản reimplement (c) theo hai protocol.

- paper:  train trên toàn bộ train (1.564), sau mỗi epoch đánh giá test, giữ
          epoch có test accuracy cao nhất, early-stop theo test (giống main.py gốc).
- clean:  train trên phần train của split theo task, chọn epoch và early-stop
          theo accuracy trên validation (234 trajectory), rồi đánh giá test
          đúng một lần bằng checkpoint đã chọn.

Mỗi lần chạy ghi một file JSON gồm cấu hình, log từng epoch và kết quả cuối
vào --out_dir. Bảng kết quả chỉ được dựng từ các file này.

Ví dụ:
  python -m src.stepfinder_reimpl.train --config experiments/configs/alg_paper.json \
      --protocol clean --seeds 0 1 2 3 4 --out_dir experiments/runs/reimpl
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch

from .data import collate, load_features
from .metrics import compute_metrics
from .model import StepFinder, StepFinderConfig, total_loss

MODEL_KEYS = {f for f in StepFinderConfig.__dataclass_fields__}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def batches(data, bs, shuffle, gen=None):
    idx = list(range(len(data)))
    if shuffle:
        idx = torch.randperm(len(data), generator=gen).tolist()
    for i in range(0, len(idx), bs):
        yield collate([data[j] for j in idx[i:i + bs]])


@torch.no_grad()
def evaluate(model, data, bs=16, subsets: dict[str, set] | None = None, device="cpu"):
    model.eval()
    per = []
    for c, r, m, y, names in batches(data, bs, False):
        logits, _, _ = model(c.to(device), r.to(device), m.to(device))
        logits, m = logits.cpu(), m.cpu()
        for i, n in enumerate(names):
            L = int(m[i].sum())
            per.append((n, logits[i, :L].clone(), int(y[i])))
    res = {"all": compute_metrics([(s, y) for _, s, y in per])}
    for k, keep in (subsets or {}).items():
        res[k] = compute_metrics([(s, y) for n, s, y in per if n in keep])
    preds = {n: int(torch.argmax(s)) for n, s, _ in per}
    return res, preds


def run_one(cfg: dict, protocol: str, seed: int, split: dict, feat_dir: str, log_fn=print,
            device: str = "cpu"):
    set_seed(seed)
    mcfg = StepFinderConfig(**{k: v for k, v in cfg.items() if k in MODEL_KEYS})
    if "hidden_dim" in cfg:
        mcfg.lstm_hidden = cfg["hidden_dim"]
    sub = cfg["subset"]
    tr_path = os.path.join(feat_dir, f"{sub}_train.pt")
    te_path = os.path.join(feat_dir, f"{sub}_test.pt")
    test = load_features(te_path, None, mcfg.content_dim, mcfg.agent_dim)
    if protocol == "paper":
        train = load_features(tr_path, None, mcfg.content_dim, mcfg.agent_dim)
        sel = test
    elif protocol == "clean":
        train = load_features(tr_path, split["train"], mcfg.content_dim, mcfg.agent_dim)
        sel = load_features(tr_path, split["val"], mcfg.content_dim, mcfg.agent_dim)
    else:
        raise ValueError(protocol)
    subsets = {"test_disjoint": set(split["test_disjoint"])}

    model = StepFinder(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, stagnant, hist = -1.0, None, -1, 0, []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot, tot_ce, nb = time.time(), 0.0, 0.0, 0
        for c, r, m, y, _ in batches(train, cfg["batch_size"], True, gen):
            c, r, m, y = c.to(device), r.to(device), m.to(device), y.to(device)
            logits, tc, _ = model(c, r, m)
            loss, ce = total_loss(logits, y, tc, cfg["lambda_temporal"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tot, tot_ce, nb = tot + loss.item(), tot_ce + ce.item(), nb + 1
        sel_res, _ = evaluate(model, sel, device=device)
        row = {"epoch": ep + 1, "loss": tot / nb, "ce": tot_ce / nb,
               "sel_acc": sel_res["all"]["acc"], "sel_mrr": sel_res["all"]["mrr@3"],
               "sec": round(time.time() - t0, 2)}
        if protocol == "paper":
            row["test"] = sel_res["all"]
        hist.append(row)
        log_fn(f"[{protocol} seed={seed}] ep {ep + 1:2d} loss {row['loss']:.4f} "
               f"sel_acc {row['sel_acc']:.4f}")
        if row["sel_acc"] > best:
            best, best_ep, stagnant = row["sel_acc"], ep + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stagnant += 1
            if stagnant >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    test_res, preds = evaluate(model, test, subsets=subsets, device=device)
    return {"protocol": protocol, "seed": seed, "best_epoch": best_ep,
            "selection_acc": best, "epochs_run": len(hist), "history": hist,
            "test": test_res, "test_preds": preds}


def env_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "src"], text=True).strip())
    except Exception:
        commit, dirty = None, None
    return {"git_commit": commit, "src_dirty": dirty, "torch": torch.__version__,
            "python": platform.python_version(), "threads": torch.get_num_threads(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--protocol", choices=["paper", "clean"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--split", default=None)
    ap.add_argument("--feat_dir", default="features")
    ap.add_argument("--out_dir", default="experiments/runs/reimpl")
    ap.add_argument("--tag", default=None, help="tên run; mặc định = tên file config")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cfg, vd. pos_bias_len=batch")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    split_path = a.split or f"experiments/splits/{cfg['subset']}_split.json"
    split = json.load(open(split_path))
    tag = a.tag or os.path.splitext(os.path.basename(a.config))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    for seed in (a.seeds if a.seeds else cfg["seeds"]):
        out = os.path.join(a.out_dir, f"{tag}__{a.protocol}__seed{seed}.json")
        if os.path.exists(out):
            print("skip (đã có)", out)
            continue
        t0 = time.time()
        res = run_one(cfg, a.protocol, seed, split, a.feat_dir, device=a.device)
        res.update({"tag": tag, "config": cfg, "overrides": a.set, "split_file": split_path, "device": a.device,
                    "feat_dir": a.feat_dir,
                    "env": env_info(), "wall_sec": round(time.time() - t0, 1)})
        json.dump(res, open(out, "w"), indent=1)
        t = res["test"]
        print(f"==> {out}: test acc {t['all']['acc']:.4f} | disjoint "
              f"{t['test_disjoint']['acc']:.4f} | best_epoch {res['best_epoch']}")


if __name__ == "__main__":
    main()
