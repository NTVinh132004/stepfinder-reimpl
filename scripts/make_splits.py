"""Tạo split cố định cho protocol sạch (chạy MỘT lần, kết quả được commit).

- train/val: tách tập train của StepFinder theo TASK (câu hỏi đã chuẩn hoá),
  val_frac số task -> validation. Mọi trajectory của một task nằm cùng một phía.
- test_disjoint: các file test không trùng task với train (dựa vào *_overlap.json).
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(__file__))
from check_overlap import norm_q

ap = argparse.ArgumentParser()
ap.add_argument("--subset", default="Algorithm-Generated")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--val_frac", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="experiments/splits")
a = ap.parse_args()

tr_dir = os.path.join(a.data_dir, a.subset, "train")
te_dir = os.path.join(a.data_dir, a.subset, "test")
tasks = {}
for f in sorted(os.listdir(tr_dir)):
    if f.endswith(".json"):
        q = norm_q(json.load(open(os.path.join(tr_dir, f), encoding="utf-8"))["question"])
        tasks.setdefault(q, []).append(f)
keys = sorted(tasks)
random.Random(a.seed).shuffle(keys)
n_val = round(len(keys) * a.val_frac)
val_tasks, train_tasks = keys[:n_val], keys[n_val:]
ov = json.load(open(os.path.join(a.out, f"{a.subset}_overlap.json")))
test_all = sorted(f for f in os.listdir(te_dir) if f.endswith(".json"))
split = {
    "subset": a.subset, "seed": a.seed, "val_frac": a.val_frac,
    "n_tasks": len(keys), "n_train_tasks": len(train_tasks), "n_val_tasks": n_val,
    "train": sorted(f for k in train_tasks for f in tasks[k]),
    "val": sorted(f for k in val_tasks for f in tasks[k]),
    "test": test_all,
    "test_disjoint": [f for f in test_all if f not in set(ov["overlapping_test_files"])],
}
path = os.path.join(a.out, f"{a.subset}_split.json")
json.dump(split, open(path, "w"), indent=0)
print({k: (len(v) if isinstance(v, list) else v) for k, v in split.items()}, "->", path)
