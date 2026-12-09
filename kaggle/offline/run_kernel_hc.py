# Kaggle kernel (GPU, KHÔNG internet): encode Hand-Crafted + đo hiệu năng (Bảng 6).
#
# Input giống run_kernel.py: dataset nguynthvnh/stepfinder-reimpl-bundle (repo.tar.gz,
# data.tar.gz chứa cả Algorithm-Generated và Hand-Crafted, manifest.json) và
# nguynthvnh/qwen3-embedding-0-6b-97b0c614.
#
# Output (/kaggle/working):
#   features_gpu/Hand-Crafted_{test,train}.pt   feature của encode.py (fp16, GPU)
#   efficiency.json                             Bảng 6: token và thời gian/trajectory trên test
#   env.json, *.log
# Feature Alg đã có từ lần chạy trước (run_kernel.py), ở đây không encode lại.
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time

W = "/kaggle/working"
T0 = time.time()


def sh(cmd, log=None):
    print(f"+ [{time.time() - T0:7.0f}s] {cmd}", flush=True)
    if log:
        cmd = f"set -o pipefail; ( {cmd} ) 2>&1 | tee -a {W}/{log}"
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def unpack(name, dest, marker):
    """Kaggle có thể giữ nguyên .tar.gz hoặc tự giải nén nó thành thư mục."""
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


sh("nvidia-smi")
REPO, DATA = "/tmp/repo", "/tmp/data"
unpack("repo.tar.gz", REPO, "src/stepfinder_reimpl/encode.py")
unpack("data.tar.gz", DATA, "Hand-Crafted/test/1.json")
MODEL = os.path.dirname(glob.glob("/kaggle/input/**/model.safetensors", recursive=True)[0])
manifest = json.load(open(glob.glob("/kaggle/input/**/manifest.json", recursive=True)[0]))

import torch, transformers  # noqa: E402

env = {"manifest": manifest, "model_dir": MODEL, "torch": torch.__version__,
       "transformers": transformers.__version__, "python": sys.version.split()[0],
       "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
       "model_sha256": hashlib.sha256(open(f"{MODEL}/model.safetensors", "rb").read()).hexdigest()}
json.dump(env, open(f"{W}/env.json", "w"), indent=1)
print(json.dumps(env, indent=1), flush=True)

# ---------------------------------------------------------------- 1. Bảng 6: token + thời gian
# Mỗi trajectory test: encode MỌI step (content + tên agent, không cache) rồi chạy StepFinder
# một lần, đo tổng thời gian (torch.cuda.synchronize trước khi dừng đồng hồ). Trọng số model
# khởi tạo ngẫu nhiên vì thời gian không phụ thuộc giá trị trọng số. Lặp 1 trajectory để warm-up.
sys.path.insert(0, REPO)
from src.stepfinder_reimpl.encode import Encoder, step_texts  # noqa: E402
from src.stepfinder_reimpl.model import StepFinder, StepFinderConfig  # noqa: E402

enc = Encoder(MODEL, None, "cuda", dtype=torch.float16)
eff = {}
for subset, cfg in (("Algorithm-Generated", "alg_s42.json"), ("Hand-Crafted", "hc_s42.json")):
    c = json.load(open(f"{REPO}/experiments/configs/{cfg}"))
    mc = StepFinderConfig(**{k: v for k, v in c.items() if k in StepFinderConfig.__dataclass_fields__})
    model = StepFinder(mc).cuda().eval()
    d = f"{DATA}/{subset}/test"
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    rows = []
    for i, f in enumerate([files[0]] + files):
        contents, agents, _ = step_texts(json.load(open(f"{d}/{f}", encoding="utf-8")))
        texts = contents + agents
        ntok = sum(min(len(enc.tok(t)["input_ids"]), enc.max_length) for t in texts if t.strip())
        torch.cuda.synchronize()
        t = time.perf_counter()
        cv = torch.stack([enc(x) for x in contents])[:, :128].float().cuda()[None]
        av = torch.stack([enc(x) for x in agents])[:, :32].float().cuda()[None]
        with torch.no_grad():
            logits, _, _ = model(cv, av, torch.ones(1, cv.size(1), dtype=torch.bool, device="cuda"))
            int(logits.argmax())
        torch.cuda.synchronize()
        if i > 0:  # bỏ lần warm-up
            rows.append({"file": f, "T": len(contents), "input_tokens": ntok, "sec": time.perf_counter() - t})
    n = len(rows)
    eff[subset] = {"n": n, "mean_input_tokens": sum(r["input_tokens"] for r in rows) / n,
                   "mean_sec": sum(r["sec"] for r in rows) / n,
                   "median_sec": sorted(r["sec"] for r in rows)[n // 2],
                   "output_tokens": 0, "gpu": torch.cuda.get_device_name(0), "dtype": "float16",
                   "rows": rows}
    print(subset, {k: v for k, v in eff[subset].items() if k != "rows"}, flush=True)
json.dump(eff, open(f"{W}/efficiency.json", "w"), indent=1)
del enc
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. encode Hand-Crafted
sh(f"cd {REPO} && {sys.executable} -m src.stepfinder_reimpl.encode --data_dir {DATA} --subset Hand-Crafted "
   f"--splits test train --out_dir {W}/features_gpu --model_path {MODEL} --revision ''", log="encode_hc.log")
shutil.rmtree(f"{W}/features_gpu/parts", ignore_errors=True)
print(f"DONE in {time.time() - T0:.0f}s", flush=True)
