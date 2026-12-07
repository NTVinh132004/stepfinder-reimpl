# Kaggle kernel (GPU, KHÔNG internet): encode + chạy thí nghiệm chính trên GPU.
#
# Input (gắn vào kernel, không cần internet):
#   - Dataset private  nguynthvnh/stepfinder-reimpl-bundle: repo.tar.gz (code repo này),
#     data.tar.gz (Who&When Algorithm-Generated train/test), official.tar.gz (code gốc
#     StepFinder @48d71c7, MIT), manifest.json. Tạo bởi kaggle/offline/push_offline.sh.
#   - Dataset private  nguynthvnh/qwen3-embedding-0-6b-97b0c614: Qwen3-Embedding-0.6B đúng
#     revision HF 97b0c614 (Apache-2.0). Không dùng Kaggle Models vì kernel gắn model
#     từ đó bị kẹt QUEUED trên tài khoản này.
#
# Output (/kaggle/working):
#   features_gpu/                 feature của encode.py (fp16, GPU)
#   official_features/<subset>/   cache do feature_construction.py GỐC sinh ra
#   runs/{reimpl,official}/       JSON từng lần chạy (cùng định dạng experiments/runs/)
#   env.json, verify.json, *.log
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time

W = "/kaggle/working"
SUBSET = "Algorithm-Generated"
T0 = time.time()


def sh(cmd, log=None):
    print(f"+ [{time.time() - T0:7.0f}s] {cmd}", flush=True)
    if log:
        cmd = f"set -o pipefail; ( {cmd} ) 2>&1 | tee -a {W}/{log}"
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def unpack(name, dest, marker):
    """Kaggle có thể giữ nguyên .tar.gz hoặc tự giải nén nó thành thư mục. Tìm file tar;
    nếu không có thì tìm thư mục chứa `marker` (đường dẫn tương đối) và chép sang dest."""
    os.makedirs(dest, exist_ok=True)
    tars = [p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isfile(p)]
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall(dest)
        return dest
    hits = sorted(glob.glob(f"/kaggle/input/**/{marker}", recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(f"{name} / {marker}")
    root = hits[0][: -len(marker)].rstrip("/")
    shutil.copytree(root, dest, dirs_exist_ok=True, symlinks=False)
    print(f"[unpack] {name}: dùng thư mục {root}", flush=True)
    return dest


# ---------------------------------------------------------------- môi trường
sh("nvidia-smi")
sh("find /kaggle/input -maxdepth 4 | head -60")
REPO, DATA, OFF = "/tmp/repo", "/tmp/data", "/tmp/official"
unpack("repo.tar.gz", REPO, "src/stepfinder_reimpl/encode.py")
unpack("data.tar.gz", DATA, "Algorithm-Generated/test/1.json")
unpack("official.tar.gz", OFF, "feature_construction.py")
MODEL = os.path.dirname(find_input("config.json") if not glob.glob("/kaggle/input/**/model.safetensors", recursive=True)
                        else glob.glob("/kaggle/input/**/model.safetensors", recursive=True)[0])
manifest = json.load(open(find_input("manifest.json")))

import torch, transformers  # noqa: E402

env = {"manifest": manifest, "model_dir": MODEL, "torch": torch.__version__,
       "transformers": transformers.__version__, "python": sys.version.split()[0],
       "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
       "model_files": {}}
for f in sorted(os.listdir(MODEL)):
    p = os.path.join(MODEL, f)
    if os.path.isfile(p):
        env["model_files"][f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
try:
    import flash_attn  # noqa: F401
    env["flash_attn"] = True
except Exception:
    env["flash_attn"] = False
json.dump(env, open(f"{W}/env.json", "w"), indent=1)
print(json.dumps(env, indent=1), flush=True)

# ---------------------------------------------------------------- 1. encode (repo này, fp16 GPU)
sh(f"cd {REPO} && {sys.executable} -m src.stepfinder_reimpl.encode --data_dir {DATA} --subset {SUBSET} "
   f"--splits test train --out_dir {W}/features_gpu --model_path {MODEL} --revision ''", log="encode_gpu.log")
shutil.rmtree(f"{W}/features_gpu/parts", ignore_errors=True)

# ---------------------------------------------------------------- 2. encode bằng code GỐC
for split in ("test", "train"):
    d = f"{W}/official_features/{SUBSET}/{split}"
    shutil.copytree(f"{DATA}/{SUBSET}/{split}", d, dirs_exist_ok=True)
    t = time.time()
    sh(f"cd {OFF} && TQDM_DISABLE=1 {sys.executable} feature_construction.py --data_dir {d} "
       f"--model_path {MODEL} --model_revision ''", log="encode_official.log")
    env.setdefault("official_encode_sec", {})[split] = round(time.time() - t, 1)
json.dump(env, open(f"{W}/env.json", "w"), indent=1)

# ---------------------------------------------------------------- 3. so sánh hai bộ feature
import numpy as np  # noqa: E402

ver = {}
for split in ("test", "train"):
    mine = torch.load(f"{W}/features_gpu/{SUBSET}_{split}.pt", weights_only=False)["items"]
    dc, da, lab = [], [], 0
    for n, m in mine.items():
        off = torch.load(f"{W}/official_features/{SUBSET}/{split}/cache/{n[:-5]}_multi_features.pt",
                         weights_only=False)
        dc.append(float(np.abs(off["content_features"] - m["content"][:, :128].float().numpy()).max()))
        da.append(float(np.abs(off["agent_features"] - m["agent"][:, :32].float().numpy()).max()))
        lab += int(off["mistake_labels"].argmax()) == m["label"]
    ver[split] = {"n": len(mine), "max_abs_diff_content": max(dc), "median_max_abs_diff_content":
                  float(np.median(dc)), "max_abs_diff_agent": max(da), "labels_agree": lab}
json.dump(ver, open(f"{W}/verify.json", "w"), indent=1)
print(json.dumps(ver, indent=1), flush=True)

# ---------------------------------------------------------------- 4. thí nghiệm chính trên GPU
os.environ["OFFICIAL_DIR"] = OFF
os.environ["OFFICIAL_COMMIT"] = manifest["official_commit"]
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TQDM_DISABLE"] = "1"
for proto in ("paper", "clean"):
    sh(f"cd {REPO} && {sys.executable} -m src.stepfinder_reimpl.train --config experiments/configs/alg_paper.json "
       f"--protocol {proto} --device cuda --feat_dir {W}/features_gpu --out_dir {W}/runs/reimpl",
       log=f"reimpl_{proto}.log")
    sh(f"cd {REPO} && {sys.executable} scripts/run_official.py --protocol {proto} --device cuda "
       f"--official_features {W}/official_features --work /tmp/offwork --out_dir {W}/runs/official",
       log=f"official_{proto}.log")

# Bỏ bớt file json gốc trong official_features (chỉ giữ cache) để output gọn.
for p in glob.glob(f"{W}/official_features/{SUBSET}/*/*.json"):
    os.remove(p)
print(f"DONE in {time.time() - T0:.0f}s", flush=True)
