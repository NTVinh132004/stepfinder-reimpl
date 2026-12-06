"""Baseline 'luôn dự đoán step k' (k cố định), k chọn trên train hoặc validation, không nhìn test.
Kết quả ghi ra experiments/runs/baselines/const_step.json."""
import json
from collections import Counter

import torch

split = json.load(open("experiments/splits/Algorithm-Generated_split.json"))
tr = torch.load("features/Algorithm-Generated_train.pt", weights_only=False)["items"]
te = torch.load("features/Algorithm-Generated_test.pt", weights_only=False)["items"]


def acc(items, names, k):
    names = list(names)
    return sum(1 for n in names if items[n]["label"] == min(k, items[n]["T"] - 1)) / len(names)


out = {"note": "step k là chỉ số 0-based; nếu trajectory ngắn hơn thì lấy step cuối"}
for sel_name, names in (("train_full", list(tr)), ("val", split["val"]), ("train_split", split["train"])):
    k = max(range(40), key=lambda k: acc(tr, names, k))
    out[f"select_on_{sel_name}"] = {"k": k, "sel_acc": acc(tr, names, k),
                                    "test_acc": acc(te, te, k),
                                    "test_disjoint_acc": acc(te, split["test_disjoint"], k)}
out["oracle_on_test"] = {k: acc(te, te, k) for k in range(5)}
out["test_label_hist"] = dict(sorted(Counter(v["label"] for v in te.values()).items()))
out["train_label_hist"] = dict(sorted(Counter(v["label"] for v in tr.values()).items()))
import os; os.makedirs("experiments/runs/baselines", exist_ok=True)
json.dump(out, open("experiments/runs/baselines/const_step.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if "hist" not in k}, indent=1))
