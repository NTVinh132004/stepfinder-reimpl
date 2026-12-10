"""Bảng kiểm chứng deviation M2 trên Hand-Crafted (nhiều seed).

Đọc experiments/runs/hc_m2/ (seed 0-4) và experiments/runs/s42/Hand-Crafted/ (seed 42).
In Markdown ra stdout:  python scripts/make_table_hc_m2.py > experiments/tables/hc_m2.md
"""
import json, math, os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEEDS = [0, 1, 2, 3, 4, 42]
VARS = [("main", "(c) PB theo T của trajectory (mặc định, Eq. 9)"),
        ("posbias_batch", "(c) PB theo T_max của batch (như code gốc)"),
        ("official", "(b) code gốc")]
METRICS = [("acc", "Acc"), ("acc@3", "Acc@3"), ("mrr@3", "MRR@3")]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def path(tag, proto, seed):
    kind = "official" if tag == "official" else "reimpl"
    base = "experiments/runs/s42/Hand-Crafted" if seed == 42 else "experiments/runs/hc_m2"
    return f"{base}/{kind}/{tag}__{proto}__seed{seed}.json"


def load(tag, proto, seed):
    p = path(tag, proto, seed)
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    if tag == "posbias_batch":  # chặn lỗi cấu hình như lần trước
        assert r["config"].get("pos_bias_len") == "batch", p
    if tag == "main":
        assert r["config"].get("pos_bias_len", "traj") != "batch", p
    return r["test"]["all"]


def ms(xs):
    m = sum(xs) / len(xs)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, s


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m, s = ms(d)
    n = len(d)
    t = m / (s / math.sqrt(n)) if s > 0 else float("inf")
    sig = abs(t) > T975.get(n - 1, 2.0)
    wins = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return m, s, t, sig, wins


def main():
    o = ["# Kiểm chứng deviation M2 trên Hand-Crafted (nhiều seed)", "",
         "Sinh bởi `scripts/make_table_hc_m2.py`. Chạy bằng `scripts/run_hc_m2.sh` (seed 0–4) cộng với seed 42 "
         "từ `experiments/runs/s42/`. Cấu hình HC theo Bảng 1 (`experiments/configs/hc_s42.json`), feature fp16 "
         "Kaggle T4. Test HC có 58 trajectory, nên 1 trajectory = 1,72 điểm. Đơn vị: %.", ""]
    for proto in ("paper", "clean"):
        o += [f"## Protocol {proto}", ""]
        data = {}
        for tag, _ in VARS:
            rows = {s: load(tag, proto, s) for s in SEEDS}
            data[tag] = {s: r for s, r in rows.items() if r is not None}
        seeds = [s for s in SEEDS if all(s in data[t] for t, _ in VARS)]
        o += [f"Seed đủ cả ba biến thể: {seeds} (n = {len(seeds)}).", ""]
        o += ["| Biến thể | " + " | ".join(f"seed {s}" for s in seeds) + " | " +
              " | ".join(f"{lab} mean ± std" for _, lab in METRICS) + " |",
              "|---|" + "---|" * (len(seeds) + len(METRICS))]
        for tag, lab in VARS:
            accs = [100 * data[tag][s]["acc"] for s in seeds]
            cells = [f"{a:.2f}" for a in accs]
            for k, _ in METRICS:
                m, sd = ms([100 * data[tag][s][k] for s in seeds]) if seeds else (float("nan"), 0)
                cells.append(f"{m:.2f} ± {sd:.2f}")
            o.append(f"| {lab} | " + " | ".join(cells) + " |")
        o += ["", "So sánh cặp theo seed (Acc, điểm %; t-test cặp hai phía, α = 0.05):", "",
              "| So sánh | chênh TB ± std | t | có ý nghĩa? | số seed thắng / thua |", "|---|---|---|---|---|"]
        for a, b in (("posbias_batch", "main"), ("official", "main"), ("official", "posbias_batch")):
            if len(seeds) < 2:
                break
            m, sd, t, sig, (w, l) = paired([100 * data[a][s]["acc"] for s in seeds],
                                           [100 * data[b][s]["acc"] for s in seeds])
            o.append(f"| {a} − {b} | {m:+.2f} ± {sd:.2f} | {t:.2f} | {'có' if sig else 'không'} | {w} / {l} |")
        o.append("")
    print("\n".join(o))


if __name__ == "__main__":
    main()
