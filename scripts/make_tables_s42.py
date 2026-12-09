"""Bảng đối chiếu TOÀN BỘ paper với một seed (42), sinh từ experiments/runs/s42/.

python scripts/make_tables_s42.py > experiments/tables/s42_full.md

Mọi số của (b)/(c) đọc từ JSON của từng lần chạy; số của paper trích nguyên văn (ghi bảng
nguồn). Ô không có run log ghi "not run". Một seed nên KHÔNG có std.
"""
from __future__ import annotations

import json
import os

SUBS = [("Algorithm-Generated", "Alg"), ("Hand-Crafted", "HC")]
R = "experiments/runs/s42"

# ---- số của paper (arXiv 2606.03467v1)
P2 = {  # Bảng 2, Accuracy %
    "Random": ("15.08 ± 1.71", "4.60 ± 3.54"),
    "All-at-Once": ("11.90 ± 1.59", "2.87 ± 1.99"), "Step-by-Step": ("14.02 ± 1.21", "7.47 ± 2.63"),
    "Binary Search": ("15.61 ± 1.21", "6.32 ± 1.00"), "All-at-Once (G)": ("15.87 ± 2.86", "4.60 ± 2.64"),
    "Step-by-Step (G)": ("20.11 ± 2.55", "6.90 ± 1.73"), "Binary Search (G)": ("20.10 ± 2.00", "5.75 ± 1.00"),
    "BiGRU": ("23.28 ± 0.99", "12.64 ± 2.15"), "TCN": ("24.34 ± 0.75", "10.35 ± 2.44"),
    "Transformer": ("24.87 ± 1.35", "9.19 ± 0.81"), "StepFinder": ("29.63 ± 1.50", "22.99 ± 2.15"),
}
P3 = {  # Bảng 3, Acc@1/2/3 %
    "All-at-Once": ((15.87, 22.22, 28.57), (12.07, 15.52, 18.97)),
    "BiGRU": ((20.63, 40.48, 54.76), (15.52, 17.24, 17.24)),
    "TCN": ((23.81, 42.86, 52.38), (12.07, 15.52, 18.97)),
    "Transformer": ((25.40, 41.27, 56.35), (10.34, 17.24, 22.41)),
    "StepFinder": ((28.84, 45.24, 60.31), (21.26, 25.29, 30.46)),
}
P4 = {  # Bảng 4: chọn checkpoint tối ưu Acc@1 / Acc@2 / Acc@3
    "Alg": [(29.63, 43.65, 60.84), (29.10, 48.41, 57.94), (26.98, 46.83, 64.81)],
    "HC": [(22.99, 26.44, 29.89), (20.69, 28.16, 31.03), (16.67, 25.29, 35.06)],
}
P5 = {  # Bảng 5, Accuracy %
    "enc_lstm": ("25.93", "9.20"), "enc_bigru": ("26.19", "17.82"), "enc_transformer": ("26.45", "16.67"),
    "no_tfe": ("25.13", "12.64"), "no_asi": ("27.51", "18.97"), "no_agentinfo": ("28.04", "19.54"),
    "no_msdiff": ("29.37", "19.54"), "no_posbias": ("26.98", "20.11"), "no_tcloss": ("25.13", "16.67"),
}
P6 = {  # Bảng 6: input tokens, output tokens, thời gian (s) mỗi trajectory, StepFinder
    "Alg": (3289.35, 0.0, 0.61), "HC": (19257.17, 0.0, 3.56),
}
DEFAULT = {"Alg": {"alpha": 0.1, "beta": 0.9, "gamma": 0.4, "lambda_temporal": 0.9},
           "HC": {"alpha": 0.3, "beta": 0.1, "gamma": 0.75, "lambda_temporal": 0.02}}


def run(sub, kind, tag, proto):
    p = f"{R}/{sub}/{kind}/{tag}__{proto}__seed42.json"
    return json.load(open(p)) if os.path.exists(p) else None


def met(sub, kind, tag, proto, m="acc", part="all"):
    r = run(sub, kind, tag, proto)
    return None if r is None else 100 * r["test"][part][m]


def f(x):
    return "not run" if x is None else f"{x:.2f}"


def row(cells):
    return "| " + " | ".join(cells) + " |"


def sf(sub, proto, m="acc", part="all"):
    """(b) code gốc và (c) bản viết lại, StepFinder đầy đủ."""
    return met(sub, "official", "official", proto, m, part), met(sub, "reimpl", "main", proto, m, part)


def table2():
    o = ["## Bảng 2: Accuracy (%)", "",
         "Paper: mean ± std (paper không nói số seed). Ở đây: một lần chạy, seed 42. "
         "*paper* = chọn checkpoint trên test như `main.py` gốc; *clean* = chọn trên validation tách theo task.", ""]
    for sub, ab in SUBS:
        o += [f"### {ab}", "", row(["Method", "Paper", "(c) paper protocol", "(c) clean protocol",
                                    "(b) code gốc, paper", "(b) code gốc, clean"]), "|---|---|---|---|---|---|"]
        rnd = f"{R}/{sub}/baselines/random.json"
        if os.path.exists(rnd):
            r = json.load(open(rnd))
            o.append(row(["Random", P2["Random"][SUBS.index((sub, ab))],
                          f"{100 * r['sampled_seed42']['acc']:.2f} (lấy mẫu seed 42); kỳ vọng {100 * r['expected']['acc']:.2f}",
                          "—", "—", "—"]))
        i = SUBS.index((sub, ab))
        for m in ("All-at-Once", "Step-by-Step", "Binary Search", "All-at-Once (G)", "Step-by-Step (G)",
                  "Binary Search (G)"):
            o.append(row([m, P2[m][i], "not run (cần API LLM)", "—", "—", "—"]))
        for name, tag in (("BiGRU", "base_bigru"), ("TCN", "base_tcn"), ("Transformer", "base_transformer")):
            o.append(row([name, P2[name][i], f(met(sub, "reimpl", tag, "paper")),
                          f(met(sub, "reimpl", tag, "clean")), "—", "—"]))
        bp, cp = sf(sub, "paper")
        bc, cc = sf(sub, "clean")
        o += [row(["**StepFinder**", P2["StepFinder"][i], f(cp), f(cc), f(bp), f(bc)]), ""]
    return o


def table3():
    o = ["## Bảng 3: Acc@K (%), paper protocol", "",
         "Paper lấy Bảng 3 từ một cấu hình 'cân bằng nhất trên mọi metric' (Acc@1 khác Bảng 2). "
         "Ở đây dùng đúng checkpoint của Bảng 2.", ""]
    for sub, ab in SUBS:
        i = SUBS.index((sub, ab))
        o += [f"### {ab}", "", row(["Method", "Paper Acc@1/2/3", "(c) Acc@1/2/3", "(c) clean Acc@1/2/3"]),
              "|---|---|---|---|"]
        for name, tag in (("All-at-Once", None), ("BiGRU", "base_bigru"), ("TCN", "base_tcn"),
                          ("Transformer", "base_transformer"), ("StepFinder", "main")):
            pp = " / ".join(f"{x:.2f}" for x in P3[name][i])
            cells = []
            for proto in ("paper", "clean"):
                v = [met(sub, "reimpl", tag, proto, m) if tag else None for m in ("acc", "acc@2", "acc@3")]
                cells.append("not run" if v[0] is None else " / ".join(f(x) for x in v))
            o.append(row([name, pp, *cells]))
        o.append("")
    return o


def fig34():
    o = ["## Hình 3–4: Tolerance accuracy ±δ và MRR@3 (%), paper protocol", "",
         "Paper chỉ có biểu đồ (không có bảng số), nên ở đây chỉ báo số của bản tái lập.", ""]
    for sub, ab in SUBS:
        o += [f"### {ab}", "", row(["Method", "±1", "±2", "±3", "±4", "±5", "MRR@3"]), "|---|---|---|---|---|---|---|"]
        rnd = f"{R}/{sub}/baselines/random.json"
        if os.path.exists(rnd):
            e = json.load(open(rnd))["expected"]
            o.append(row(["Random (kỳ vọng)", *[f(100 * e[f"tol{k}"]) for k in range(1, 6)], f(100 * e["mrr@3"])]))
        for name, kind, tag in (("BiGRU", "reimpl", "base_bigru"), ("TCN", "reimpl", "base_tcn"),
                                ("Transformer", "reimpl", "base_transformer"),
                                ("StepFinder (c)", "reimpl", "main"), ("StepFinder (b)", "official", "official")):
            o.append(row([name, *[f(met(sub, kind, tag, "paper", f"tol{k}")) for k in range(1, 6)],
                          f(met(sub, kind, tag, "paper", "mrr@3"))]))
        o.append("")
    return o


def table4():
    o = ["## Bảng 4: chọn checkpoint theo từng metric (StepFinder, %)", "",
         "Với *paper protocol*, mỗi epoch đều đã được đánh giá trên test (log trong `history`). "
         "Chọn epoch có Acc@K cao nhất (K = 1, 2, 3; epoch sớm nhất nếu hoà) và báo cả ba metric ở epoch đó, "
         "giống cách paper làm. Với clean protocol, chọn theo validation nên không có bảng này.", ""]
    for sub, ab in SUBS:
        o += [f"### {ab}", "", row(["Tối ưu theo", "Paper Acc@1/2/3", "(c) Acc@1/2/3 (epoch)", "(b) Acc@1/2/3 (epoch)"]),
              "|---|---|---|---|"]
        hs = {}
        for kind, tag in (("reimpl", "main"), ("official", "official")):
            r = run(sub, kind, tag, "paper")
            hs[kind] = None if r is None else [h["test"] if "test" in h else h for h in r["history"]]
        for k, m in enumerate(("acc", "acc@2", "acc@3")):
            cells = [" / ".join(f"{x:.2f}" for x in P4[ab][k])]
            for kind in ("reimpl", "official"):
                h = hs[kind]
                if not h:
                    cells.append("not run")
                    continue
                best = max(range(len(h)), key=lambda e: (h[e][m], -e))
                cells.append(" / ".join(f"{100 * h[best][x]:.2f}" for x in ("acc", "acc@2", "acc@3"))
                             + f" (ep {best + 1})")
            o.append(row([f"Acc@{k + 1}", *cells]))
        o.append("")
    return o


def table5():
    o = ["## Bảng 5: Ablation (Accuracy %)", ""]
    rows = [("Encoder LSTM", "enc_lstm"), ("Encoder BiGRU", "enc_bigru"), ("Encoder Transformer", "enc_transformer"),
            ("w/o TFE", "no_tfe"), ("w/o ASI", "no_asi"), ("w/o AI", "no_agentinfo"), ("w/o MsDiff", "no_msdiff"),
            ("w/o PB", "no_posbias"), ("w/o TCLoss", "no_tcloss"),
            ("PB theo T_max của batch (như code gốc)", "posbias_batch"), ("**Đầy đủ**", "main")]
    hdr = ["Biến thể"]
    for _, ab in SUBS:
        hdr += [f"{ab} paper", f"{ab} (c) paper", f"{ab} (c) clean"]
    o += [row(hdr), "|" + "---|" * len(hdr)]
    for name, tag in rows:
        cells = [name]
        for i, (sub, ab) in enumerate(SUBS):
            pnum = P5[tag][i] if tag in P5 else (P2["StepFinder"][i].split(" ")[0] if tag == "main" else "—")
            cells += [pnum, f(met(sub, "reimpl", tag, "paper")), f(met(sub, "reimpl", tag, "clean"))]
        o.append(row(cells))
    return o + [""]


def table6():
    p = "experiments/runs/kaggle_hc/efficiency.json"
    o = ["## Bảng 6: hiệu năng mỗi trajectory test (StepFinder)", "",
         "Paper: RTX 3080 Ti. Ở đây: Kaggle Tesla T4, fp16; thời gian = encode mọi step (content + tên agent, "
         "không cache) + một lần forward, bỏ lần warm-up. Từ `experiments/runs/kaggle_hc/efficiency.json`.", "",
         row(["Subset", "Paper input tokens", "Đo input tokens", "Output tokens", "Paper thời gian (s)",
              "Đo thời gian TB (s)", "Đo trung vị (s)"]), "|---|---|---|---|---|---|---|"]
    e = json.load(open(p)) if os.path.exists(p) else {}
    for sub, ab in SUBS:
        pt = P6[ab]
        x = e.get(sub)
        o.append(row([ab, f"{pt[0]:,.2f}", f"{x['mean_input_tokens']:,.2f}" if x else "not run", "0",
                      f"{pt[2]:.2f}", f"{x['mean_sec']:.2f}" if x else "not run",
                      f"{x['median_sec']:.2f}" if x else "not run"]))
    return o + [""]


def fig5():
    o = ["## Hình 5: độ nhạy hyperparameter (Accuracy %, (c))", "",
         "Mỗi lần chỉ đổi một tham số, các tham số khác giữ mặc định của subset (Bảng 1). "
         "Paper chỉ có biểu đồ. Ô in đậm là giá trị mặc định.", ""]
    vals = [f"0.{i}" for i in range(1, 10)]
    for sub, ab in SUBS:
        for proto in ("paper", "clean"):
            o += [f"### {ab}, {proto} protocol", "", row(["Tham số", *vals]), "|---|" + "---|" * 9]
            for p in ("alpha", "beta", "gamma", "lambda_temporal"):
                cells = []
                for v in vals:
                    x = f(met(sub, "reimpl", f"sens_{p}_{v}", proto))
                    cells.append(f"**{x}**" if abs(float(v) - DEFAULT[ab][p]) < 1e-9 else x)
                o.append(row([p.replace("_temporal", ""), *cells]))
            o.append("")
    return o


def main():
    out = ["# Tái lập toàn bộ thực nghiệm của paper, seed 42", "",
           "Sinh tự động bởi `scripts/make_tables_s42.py` từ `experiments/runs/s42/`. Một seed (42, mặc định "
           "của `main.py` gốc), nên không có std; chênh lệch dưới khoảng 2–3 điểm (std đo được qua 5 seed ở "
           "`alg_main.md`) không có ý nghĩa thống kê. Feature: Qwen3-Embedding-0.6B fp16 encode trên Kaggle T4 "
           "(`features_gpu/`, checksum ở `experiments/features_manifest_gpu.json`).", ""]
    for part in (table2, table3, fig34, table4, table5, table6, fig5):
        out += part()
    print("\n".join(out))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
