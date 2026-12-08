"""Dựng bảng kết quả từ các file JSON trong experiments/runs/ (không nhập số tay).

(a) Số paper được trích nguyên văn (Bảng 2, 3; Hình 4), ghi nguồn bên cạnh.
(b) experiments/runs/official/*.json   (c) experiments/runs/reimpl/*.json
Ô nào không có run log thì ghi "not run".

python scripts/make_tables.py > experiments/tables/alg_main.md
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
from collections import defaultdict

PAPER = {  # Algorithm-Generated, %
    "acc": ("29.63 ± 1.50", "Bảng 2"),
    "acc@2": ("45.24", "Bảng 3 (cấu hình 'cân bằng', Acc@1 = 28.84)"),
    "acc@3": ("60.31", "Bảng 3"),
    "mrr@3": ("≈ 50", "Hình 4 (đọc từ biểu đồ)"),
}
METRICS = ["acc", "acc@2", "acc@3", "mrr@3", "tol1", "tol3", "tol5"]


def load(kind):
    runs = defaultdict(list)
    for p in sorted(glob.glob(f"experiments/runs/{kind}/*.json")):
        r = json.load(open(p))
        runs[(r.get("tag"), r["protocol"])].append(r)
    return runs


def fmt(vals):
    if not vals:
        return "not run"
    vals = [100 * v for v in vals]
    if len(vals) == 1:
        return f"{vals[0]:.2f} (n=1)"
    return f"{st.mean(vals):.2f} ± {st.stdev(vals):.2f}"


ABL = [  # tag, mô tả, số paper Bảng 5 (Alg, Accuracy %)
    ("alg_paper", "Đầy đủ (mặc định của (c))", "29.63"),
    ("posbias_batch", "Position bias theo T_max của batch (như code gốc)", "—"),
    ("no_posbias", "w/o PB (γ = 0)", "26.98"),
    ("no_msdiff", "w/o MsDiff (β = 0)", "29.37"),
    ("no_tcloss", "w/o TCLoss (λ = 0)", "25.13"),
    ("no_asi", "w/o ASI", "27.51"),
    ("no_agentinfo", "w/o AI (bỏ agent bias + gating)", "28.04"),
    ("no_tfe", "w/o TFE (thay BiLSTM bằng Linear)", "25.13"),
]


def ablation_table():
    runs = load("ablation")
    full = load("reimpl")
    if not runs:
        return []
    out = ["## Ablation trên (c), Accuracy %", "",
           "Đầy đủ = các run chính của (c). Số paper từ Bảng 5 (paper không nói protocol chọn checkpoint).", "",
           "| Biến thể | paper Bảng 5 | (c) paper protocol | (c) clean protocol | (c) clean, test_disjoint |",
           "|---|---|---|---|---|"]
    for tag, desc, pnum in ABL:
        src = full if tag == "alg_paper" else runs
        cells = []
        for proto, sub in (("paper", "all"), ("clean", "all"), ("clean", "test_disjoint")):
            rs = src.get((tag, proto), [])
            cells.append(fmt([r["test"][sub]["acc"] for r in rs]) + (f" [{len(rs)}]" if 0 < len(rs) < 5 else ""))
        out.append(f"| {desc} | {pnum} | " + " | ".join(cells) + " |")
    return out + [""]


def main():
    src = {"(b) official [CPU, fp32]": load("official"), "(c) reimpl [CPU, fp32]": load("reimpl"),
           "(b) official [Kaggle 2×T4, fp16]": load("kaggle_gpu/official"),
           "(c) reimpl [Kaggle 2×T4, fp16]": load("kaggle_gpu/reimpl")}
    out = ["# Kết quả chính: Who&When Algorithm-Generated", "",
           "Sinh tự động bởi `scripts/make_tables.py` từ `experiments/runs/`. Đơn vị %, "
           "mean ± std (độ lệch chuẩn mẫu) qua các seed. *paper protocol* = chọn checkpoint "
           "trên test (giống `main.py` gốc); *clean protocol* = chọn trên validation tách theo "
           "task, test đánh giá một lần.", ""]
    for subset, label in (("all", "test đầy đủ (126)"), ("test_disjoint", "test_disjoint (111)")):
        out += [f"## {label}", "", "| Nguồn | Protocol | seeds | " + " | ".join(METRICS) + " | best epoch |",
                "|---|---|---|" + "---|" * (len(METRICS) + 1)]
        if subset == "all":
            out.append("| (a) paper | không nói | ? | " + " | ".join(
                PAPER[m][0] if m in PAPER else "—" for m in METRICS) + " | — |")
        for name, runs in src.items():
            for proto in ("paper", "clean"):
                rs = [r for (tag, p), lst in runs.items() if p == proto and tag == "alg_paper" for r in lst]
                cells = [fmt([r["test"][subset][m] for r in rs if subset in r["test"]]) for m in METRICS]
                eps = [r["best_epoch"] for r in rs]
                ep = f"{st.mean(eps):.1f}" if eps else "—"
                seeds = ",".join(str(r["seed"]) for r in rs) or "—"
                out.append(f"| {name} | {proto} | {seeds} | " + " | ".join(cells) + f" | {ep} |")
        out.append("")
    bp = "experiments/runs/baselines/const_step.json"
    if os.path.exists(bp):
        b = json.load(open(bp))
        out += ["## Baseline hằng số (luôn dự đoán step k, 0-based)", "",
                "Từ `experiments/runs/baselines/const_step.json` (`scripts/const_baseline.py`).", "",
                "| Chọn k trên | k | acc test (126) | acc test_disjoint (111) |", "|---|---|---|---|"]
        for key in ("select_on_train_full", "select_on_train_split", "select_on_val"):
            r = b[key]
            out.append(f"| {key[10:]} | {r['k']} | {100 * r['test_acc']:.2f} | {100 * r['test_disjoint_acc']:.2f} |")
        o = b["oracle_on_test"]
        out += ["", "Tham khảo (nhìn test, KHÔNG hợp lệ để so sánh): " + ", ".join(
            f"k={k}: {100 * v:.2f}" for k, v in o.items()) + ".", ""]
    gp = "experiments/runs/kaggle_gpu"
    if os.path.exists(f"{gp}/verify.json"):
        v, d = json.load(open(f"{gp}/verify.json")), json.load(open(f"{gp}/fp16_vs_fp32.json"))
        out += ["## Feature trên Kaggle GPU", "",
                "Từ `experiments/runs/kaggle_gpu/{verify,fp16_vs_fp32}.json` (cắt 128/32 chiều).", "",
                "| So sánh | split | n | max abs diff content | max abs diff agent | min cosine content | nhãn khớp |",
                "|---|---|---|---|---|---|---|"]
        for sp in ("test", "train"):
            a = v[sp]
            out.append(f"| encode.py vs feature_construction.py gốc (cùng GPU, fp16) | {sp} | {a['n']} | "
                       f"{a['max_abs_diff_content']:.4g} | {a['max_abs_diff_agent']:.4g} | — | {a['labels_agree']} |")
        for sp in ("test", "train"):
            a = d[sp]
            out.append(f"| encode.py GPU fp16 vs CPU fp32 | {sp} | {a['n']} | {a['content_max_abs_diff']:.4g} | "
                       f"{a['agent_max_abs_diff']:.4g} | {a['content_min_cosine']:.6f} | {a['labels_agree']} |")
        out.append("")
    out += ablation_table()
    out += ["Nguồn số paper: " + "; ".join(f"{m}: {v[1]}" for m, v in PAPER.items()) + ".", ""]
    print("\n".join(out))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
