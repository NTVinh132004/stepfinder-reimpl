"""Ghi sha256 + meta của các file trong features_gpu/ vào experiments/features_manifest_gpu.json."""
import glob, hashlib, json, os
import torch

out = {}
for p in sorted(glob.glob("features_gpu/*.pt")):
    meta = torch.load(p, weights_only=False)["meta"]
    out[os.path.basename(p)] = {"sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
                                **{k: v for k, v in meta.items() if k != "agents"}}
json.dump(out, open("experiments/features_manifest_gpu.json", "w"), indent=1)
print(json.dumps({k: (v["sha256"][:12], v["device"], v["dtype"], v["n_files"]) for k, v in out.items()}, indent=1))
