"""Baseline Random (Bảng 2): chọn ngẫu nhiên đều một step trong trajectory.

Báo cả giá trị kỳ vọng (tính chính xác: acc = mean 1/T) và một lần lấy mẫu với seed 42.
Đầu ra: experiments/runs/s42/<sub>/baselines/random.json
"""
import json, os, random, sys

sub = sys.argv[1] if len(sys.argv) > 1 else "Algorithm-Generated"
d = f"data/{sub}/test"
split = json.load(open(f"experiments/splits/{sub}_split.json"))
rows = []
for f in sorted(x for x in os.listdir(d) if x.endswith(".json")):
    log = json.load(open(os.path.join(d, f), encoding="utf-8"))
    rows.append((f, len(log["history"]), int(log["mistake_step"])))


def expected(rows, k):  # P(rank đúng nằm trong top-k) khi xếp hạng ngẫu nhiên = min(k,T)/T
    return sum(min(k, T) / T for _, T, _ in rows) / len(rows)


def tol(rows, delta):
    return sum(sum(1 for t in range(T) if abs(t - y) <= delta) / T for _, T, y in rows) / len(rows)


rng = random.Random(42)
pred = {f: rng.randrange(T) for f, T, _ in rows}
keep = set(split["test_disjoint"])
out = {"subset": sub, "n": len(rows), "seed": 42,
       "expected": {"acc": expected(rows, 1), "acc@2": expected(rows, 2), "acc@3": expected(rows, 3),
                    "mrr@3": sum(sum(1 / r for r in range(1, min(3, T) + 1)) / T for _, T, _ in rows) / len(rows),
                    **{f"tol{k}": tol(rows, k) for k in range(1, 6)}},
       "sampled_seed42": {"acc": sum(pred[f] == y for f, _, y in rows) / len(rows),
                          "acc_test_disjoint": sum(pred[f] == y for f, _, y in rows if f in keep) / len(keep)}}
os.makedirs(f"experiments/runs/s42/{sub}/baselines", exist_ok=True)
json.dump(out, open(f"experiments/runs/s42/{sub}/baselines/random.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items()}, indent=1))
