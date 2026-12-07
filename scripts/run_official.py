"""Chạy code chính thức của StepFinder (sản phẩm (b)) trên cùng bộ feature với (c).

Code chính thức (MIT, taiyu-zhu/StepFinder @48d71c7) được dùng NGUYÊN VẸN từ
$DATA_DIR/raw/StepFinder (do scripts/fetch_data.sh tải). Script này chỉ làm hai việc:

1. Chuyển features/<subset>_<split>.pt sang định dạng cache mà main.py đọc
   (<dir>/cache/<name>_multi_features.pt, cắt 128/32 chiều, nhãn one-hot).
2. Chạy:
   - protocol paper: gọi `main.py` gốc bằng subprocess (chọn checkpoint trên
     test), lưu stdout và parse metric của epoch "New best".
   - protocol clean: import `StepFinder`, `compute_loss`, `sequence_collate_fn`,
     `evaluate`, `set_seed` từ code gốc và lặp lại đúng vòng train của main.py,
     chỉ khác ở chỗ chọn checkpoint/early-stop trên validation, rồi đánh giá test
     một lần.

Ví dụ: python scripts/run_official.py --protocol paper --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL = os.environ.get("OFFICIAL_DIR") or os.path.join(
    os.environ.get("DATA_DIR", os.path.join(ROOT, "data")), "raw", "StepFinder")
DEVICE = "cpu"


def link_subset(src_dir, files, out_dir):
    """Tạo thư mục kiểu main.py từ một thư mục cache có sẵn (vd. do feature_construction.py
    gốc sinh ra), chỉ chứa các file trong `files` (symlink)."""
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
    for n in (files if files is not None else sorted(f for f in os.listdir(src_dir) if f.endswith(".json"))):
        stem = os.path.splitext(n)[0] + "_multi_features.pt"
        for a, b in ((os.path.join(src_dir, n), os.path.join(out_dir, n)),
                     (os.path.join(src_dir, "cache", stem), os.path.join(out_dir, "cache", stem))):
            if not os.path.exists(b):
                os.symlink(a, b)
    return out_dir


def build_cache(feat_path, files, out_dir, dc, dr):
    """Tạo thư mục kiểu main.py: <out_dir>/<name>.json (file rỗng đánh dấu) + cache."""
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
    items = torch.load(feat_path, weights_only=False)["items"]
    for n in (files if files is not None else sorted(items)):
        it = items[n]
        stem = os.path.splitext(n)[0]
        cp = os.path.join(out_dir, "cache", stem + "_multi_features.pt")
        open(os.path.join(out_dir, n), "a").close()
        if os.path.exists(cp):
            continue
        T = it["content"].shape[0]
        lab = np.zeros(T, dtype=np.int64)
        lab[int(it["label"])] = 1
        torch.save({"content_features": it["content"][:, :dc].float().numpy(),
                    "agent_features": it["agent"][:, :dr].float().numpy(),
                    "mistake_labels": lab}, cp)
    return out_dir


LINE = re.compile(r"\[Epoch (\d+)\] Acc: ([\d.]+) \| Acc@2: ([\d.]+) \| Acc@3: ([\d.]+) \| MRR@3: ([\d.]+)")
TOL = re.compile(r"δ1=([\d.]+) \| δ2=([\d.]+) \| δ3=([\d.]+) \| δ4=([\d.]+) \| δ5=([\d.]+)")


def official_args(cfg):
    keys = ["content_dim", "agent_dim", "hidden_dim", "num_heads", "head_dim", "alpha", "beta",
            "gamma", "dropout", "epochs", "batch_size", "lr", "weight_decay", "lambda_temporal",
            "patience"]
    a = []
    for k in keys:
        a += [f"--{k}", str(cfg[k])]
    return a + ["--scales", *map(str, cfg["scales"]), "--device", DEVICE]


def per_file_eval(model, te_dir, bs, disjoint):
    """Đánh giá model gốc trên toàn bộ test theo đúng cách main.py gom batch
    (tên file sắp xếp, batch 16, không shuffle), lấy score từng file, rồi tính metric
    cho cả 126 file và tập test_disjoint. Làm vậy để tập con không làm đổi thành
    phần batch (position bias của code gốc phụ thuộc batch)."""
    sys.path.insert(0, OFFICIAL)
    sys.path.insert(0, ROOT)
    import main as M
    from collate_fn import sequence_collate_fn
    from src.stepfinder_reimpl.metrics import compute_metrics
    names = sorted(f for f in os.listdir(te_dir) if f.endswith(".json"))
    data = M.load_data_from_dir(te_dir)
    model.eval()
    per = []
    with torch.no_grad():
        for i in range(0, len(data), bs):
            b = sequence_collate_fn(data[i:i + bs])
            logits, _ = model(b["content_seq"].to(DEVICE), b["agent_seq"].to(DEVICE), b["mask"].to(DEVICE))
            logits = logits.cpu()
            for j in range(logits.shape[0]):
                L = int(b["mask"][j].sum())
                per.append((names[i + j], logits[j, :L], int(b["mistake_labels"][j].argmax())))
    keep = set(disjoint)
    return {"all": compute_metrics([(s, y) for _, s, y in per]),
            "test_disjoint": compute_metrics([(s, y) for n, s, y in per if n in keep])}


def make_model(cfg):
    sys.path.insert(0, OFFICIAL)
    from model import StepFinder
    return StepFinder(content_dim=cfg["content_dim"], agent_dim=cfg["agent_dim"],
                      hidden_dim=cfg["hidden_dim"], num_heads=cfg["num_heads"],
                      head_dim=cfg["head_dim"], alpha=cfg["alpha"], beta=cfg["beta"],
                      gamma=cfg["gamma"], scales=cfg["scales"], dropout=cfg["dropout"])


def run_paper(cfg, seed, tr_dir, te_dir, work):
    cmd = [sys.executable, "main.py", "--train_dir", tr_dir, "--test_dir", te_dir,
           "--save_path", os.path.join(work, f"best_seed{seed}.pth"), "--seed", str(seed),
           *official_args(cfg)]
    p = subprocess.run(cmd, cwd=OFFICIAL, capture_output=True, text=True,
                       env={**os.environ, "TQDM_DISABLE": "1"})
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    hist, best = [], None
    lines = p.stdout.splitlines()
    for i, ln in enumerate(lines):
        m = LINE.search(ln)
        if m:
            t = TOL.search(lines[i + 1])
            row = {"epoch": int(m[1]), "acc": float(m[2]), "acc@2": float(m[3]),
                   "acc@3": float(m[4]), "mrr@3": float(m[5]),
                   **{f"tol{d}": float(t[d]) for d in range(1, 6)}}
            hist.append(row)
        if "New best model saved" in ln:
            best = hist[-1]
    model = make_model(cfg)
    model.load_state_dict(torch.load(os.path.join(work, f"best_seed{seed}.pth"), map_location="cpu"))
    model.to(DEVICE)
    return {"history": hist, "best_epoch": best["epoch"], "test_logged": best,
            "model": model, "stdout_tail": "\n".join(lines[-5:])}


def run_clean(cfg, seed, tr_dir, va_dir, te_dir, work):
    sys.path.insert(0, OFFICIAL)
    import main as M  # code gốc
    from collate_fn import sequence_collate_fn
    from model import compute_loss
    from torch.utils.data import DataLoader

    M.set_seed(seed)
    dl = lambda d, sh: DataLoader(M.SequenceDataset(M.load_data_from_dir(d)),  # noqa: E731
                                  batch_size=cfg["batch_size"], shuffle=sh,
                                  collate_fn=sequence_collate_fn)
    train_loader, val_loader = dl(tr_dir, True), dl(va_dir, False)
    dev = torch.device(DEVICE)
    model = make_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, best_ep, stagnant, hist = -1.0, None, -1, 0, []
    for ep in range(cfg["epochs"]):
        model.train()
        for b in train_loader:
            opt.zero_grad()
            b = {k: v.to(dev) for k, v in b.items()}
            logits, tl = model(b["content_seq"], b["agent_seq"], b["mask"])
            loss = compute_loss(logits, b["mistake_labels"], b["mask"], tl,
                                lambda_temporal=cfg["lambda_temporal"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        v = M.evaluate(model, val_loader, dev)
        hist.append({"epoch": ep + 1, "val_acc": v["acc"], "val_mrr": v["mrr"]})
        print(f"[official clean seed={seed}] ep {ep + 1} val_acc {v['acc']:.4f}", flush=True)
        if v["acc"] > best:
            best, best_ep, stagnant, best_state = v["acc"], ep + 1, 0, copy.deepcopy(model.state_dict())
        else:
            stagnant += 1
            if stagnant >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return {"history": hist, "best_epoch": best_ep, "selection_acc": best, "model": model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/configs/alg_paper.json")
    ap.add_argument("--protocol", choices=["paper", "clean"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--feat_dir", default="features")
    ap.add_argument("--work", default="features/official_cache")
    ap.add_argument("--out_dir", default="experiments/runs/official")
    ap.add_argument("--split", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--official_features", default=None,
                    help="thư mục chứa <subset>/{train,test} đã có cache do feature_construction.py "
                         "gốc sinh ra; nếu đặt, dùng cache này thay cho features/*.pt")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    cfg = json.load(open(a.config))
    sub = cfg["subset"]
    split = json.load(open(a.split or f"experiments/splits/{sub}_split.json"))
    tr_pt, te_pt = (os.path.abspath(os.path.join(a.feat_dir, f"{sub}_{s}.pt")) for s in ("train", "test"))
    work = os.path.abspath(a.work)
    dc, dr = cfg["content_dim"], cfg["agent_dim"]
    if a.official_features:
        of = os.path.abspath(os.path.join(a.official_features, sub))
        mk = lambda split_name, files, name: link_subset(os.path.join(of, split_name), files,  # noqa: E731
                                                         os.path.join(work, sub, name))
    else:
        mk = lambda split_name, files, name: build_cache(tr_pt if split_name == "train" else te_pt,  # noqa: E731
                                                         files, os.path.join(work, sub, name), dc, dr)
    te_dir = mk("test", None, "test")
    if a.protocol == "paper":
        tr_dir = mk("train", None, "train_full")
    else:
        tr_dir = mk("train", split["train"], "train_split")
        va_dir = mk("train", split["val"], "val_split")
    os.makedirs(a.out_dir, exist_ok=True)
    tag = a.tag or os.path.splitext(os.path.basename(a.config))[0]
    for seed in (a.seeds if a.seeds else cfg["seeds"]):
        out = os.path.join(a.out_dir, f"{tag}__{a.protocol}__seed{seed}.json")
        if os.path.exists(out):
            print("skip (đã có)", out)
            continue
        t0 = time.time()
        if a.protocol == "paper":
            res = run_paper(cfg, seed, tr_dir, te_dir, work)
        else:
            res = run_clean(cfg, seed, tr_dir, va_dir, te_dir, work)
        res["test"] = per_file_eval(res.pop("model"), te_dir, cfg["batch_size"], split["test_disjoint"])
        try:
            commit = subprocess.check_output(["git", "-C", OFFICIAL, "rev-parse", "HEAD"],
                                             text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            commit = os.environ.get("OFFICIAL_COMMIT")
        res.update({"protocol": a.protocol, "seed": seed, "tag": tag, "config": cfg,
                    "device": DEVICE, "features": a.official_features or a.feat_dir,
                    "official_commit": commit,
                    "wall_sec": round(time.time() - t0, 1)})
        json.dump(res, open(out, "w"), indent=1)
        print(f"==> {out}: test acc {res['test']['all']['acc']:.4f} best_epoch {res['best_epoch']}")


if __name__ == "__main__":
    main()
