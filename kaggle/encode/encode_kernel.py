# Kaggle kernel: encode Who&When (Algorithm-Generated) bằng Qwen3-Embedding-0.6B.
# Được sinh bởi kaggle/push_encode.sh; REPO_COMMIT được thay khi push.
import json, os, shutil, subprocess, sys, time
REPO = "https://github.com/NTVinh132004/stepfinder-reimpl.git"
REPO_COMMIT = "__REPO_COMMIT__"
SUBSET = "Algorithm-Generated"
W = "/kaggle/working"
def sh(cmd, **kw):
    print("+", cmd, flush=True); subprocess.run(cmd, shell=True, check=True, **kw)

sh("nvidia-smi")
sh(f"{sys.executable} -m pip install -q transformers==4.51.3")
sh(f"git clone -q {REPO} /tmp/repo && git -C /tmp/repo checkout -q {REPO_COMMIT}")
sh("DATA_DIR=/tmp/data bash /tmp/repo/scripts/fetch_data.sh")
os.makedirs(f"{W}/features", exist_ok=True)
sh(f"cd /tmp/repo && {sys.executable} -m src.stepfinder_reimpl.encode --data_dir /tmp/data --subset {SUBSET} "
   f"--splits test train --out_dir {W}/features 2>&1 | tee {W}/encode_log.txt")

# --- Đối chiếu với feature_construction.py chính thức trên một mẫu file ---
import numpy as np, torch
N = 25
rep = {}
for split in ["test", "train"]:
    src = f"/tmp/data/{SUBSET}/{split}"
    files = sorted(f for f in os.listdir(src) if f.endswith(".json"))[:N]
    vd = f"/tmp/verify/{split}"; os.makedirs(vd, exist_ok=True)
    for f in files: shutil.copy(os.path.join(src, f), vd)
    t0 = time.time()
    sh(f"cd /tmp/data/raw/StepFinder && {sys.executable} feature_construction.py --data_dir {vd}")
    off_sec = (time.time() - t0) / len(files)
    mine = torch.load(f"{W}/features/{SUBSET}_{split}.pt", weights_only=False)["items"]
    dc, da, lab_ok = [], [], 0
    for f in files:
        off = torch.load(os.path.join(vd, "cache", f[:-5] + "_multi_features.pt"), weights_only=False)
        m = mine[f]
        dc.append(float(np.abs(off["content_features"] - m["content"][:, :128].float().numpy()).max()))
        da.append(float(np.abs(off["agent_features"] - m["agent"][:, :32].float().numpy()).max()))
        lab_ok += int(off["mistake_labels"].argmax()) == m["label"]
    rep[split] = {"n": len(files), "max_abs_diff_content": max(dc), "max_abs_diff_agent": max(da),
                  "labels_agree": lab_ok, "official_sec_per_traj_incl_load": round(off_sec, 3)}
print(json.dumps(rep, indent=1))
json.dump(rep, open(f"{W}/verify_vs_official.json", "w"), indent=1)
sh(f"{sys.executable} -c 'import torch,transformers;print(torch.__version__,transformers.__version__)' | tee {W}/versions.txt")
