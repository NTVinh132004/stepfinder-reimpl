"""Kiểm tra trùng lặp task giữa train (StepFinder) và test (Who&When).

Hai trajectory được coi là cùng task nếu câu hỏi (đã bỏ dòng file đính kèm,
chuẩn hoá khoảng trắng/chữ thường) giống nhau >= 0.9 theo difflib, hoặc
câu hỏi giống >= 0.6 VÀ ground truth trùng khớp.
Ghi kết quả ra experiments/splits/<subset>_overlap.json.
"""
import argparse, difflib, json, os, re

def norm_q(q: str) -> str:
    q = re.split(r"\[Attachment File\]|Attachment:|attached file path", q, flags=re.I)[0]
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", q.lower())).strip()

def load(d):
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            j = json.load(open(os.path.join(d, f), encoding="utf-8"))
            out[f] = (norm_q(j.get("question", "")), str(j.get("ground_truth", "")).strip().lower())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="Algorithm-Generated")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/splits")
    a = ap.parse_args()
    tr = load(os.path.join(a.data_dir, a.subset, "train"))
    te = load(os.path.join(a.data_dir, a.subset, "test"))
    train_tasks = {}
    for f, (q, g) in tr.items():
        train_tasks.setdefault((q, g), []).append(f)
    hits = {}
    for tf, (tq, tg) in te.items():
        for (q, g), files in train_tasks.items():
            r = difflib.SequenceMatcher(None, q, tq).ratio()
            if r >= 0.9 or (r >= 0.6 and g == tg and g):
                hits.setdefault(tf, []).append({"ratio": round(r, 3), "gt_equal": g == tg,
                                                "n_train_trajs": len(files), "train_example": files[0]})
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.subset}_overlap.json")
    json.dump({"n_test": len(te), "n_train_tasks": len(train_tasks),
               "overlapping_test_files": sorted(hits, key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else x),
               "details": hits}, open(path, "w"), indent=1)
    n_tr = sum(h[0]["n_train_trajs"] for h in hits.values())
    print(f"{a.subset}: {len(hits)}/{len(te)} test files overlap with train tasks "
          f"({n_tr} train trajectories) -> {path}")
    for f in sorted(hits, key=lambda x: int(x.split('.')[0]) if x.split('.')[0].isdigit() else x):
        print(" ", f, hits[f][0])

if __name__ == "__main__":
    main()
