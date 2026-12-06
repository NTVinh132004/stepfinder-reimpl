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


def main():
    src = {"(b) official": load("official"), "(c) reimpl": load("reimpl")}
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
    out += ["Nguồn số paper: " + "; ".join(f"{m}: {v[1]}" for m, v in PAPER.items()) + ".", ""]
    print("\n".join(out))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
