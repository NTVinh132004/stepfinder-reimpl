"""Trajectory encoding (paper Mục 4.1) bằng Qwen3-Embedding-0.6B.

Viết lại từ mô tả paper; chi tiết paper không ghi được lấy theo hành vi của code
chính thức (MIT) và ghi trong docs/paper-notes.md mục 5:
  - last-token pooling trên last_hidden_state, fp16, không L2-normalize,
    không instruction prompt, max_length 8192, encode từng văn bản một (không padding);
  - agent text = step["name"] hoặc step["role"] (strip); văn bản rỗng -> vector 0;
  - nhãn = one-hot tại mistake_step (chỉ số 0-based vào history).
Khác code gốc: lưu ĐỦ 1024 chiều (fp16) để cắt d_c=128 / d_r=32 lúc load
(phép cắt giống hệt `output[:, :dim]` của code gốc), và cache tên agent trùng nhau.

Đầu ra: <out_dir>/<subset>_<split>.pt = {"meta": {...}, "items": {filename: {
    "content": fp16 [T,1024], "agent": fp16 [T,1024], "label": int, "T": int}}}
"""
from __future__ import annotations

import argparse, json, os, time

import torch

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # cùng revision với code gốc


def step_texts(log: dict) -> tuple[list[str], list[str], int]:
    hist = log["history"]
    if not hist:
        raise ValueError("empty history")
    contents = [str(s.get("content", "") or "") for s in hist]
    agents = [(s.get("name") or s.get("role") or "").strip() for s in hist]
    label = int(log["mistake_step"])
    if not 0 <= label < len(hist):
        raise ValueError(f"mistake_step {label} out of range {len(hist)}")
    return contents, agents, label


class Encoder:
    def __init__(self, model_path=MODEL_ID, revision=MODEL_REVISION, device="cuda", max_length=8192,
                 dtype=torch.float16):
        from transformers import AutoModel, AutoTokenizer
        kw = {"trust_remote_code": True, "revision": revision} if revision else {"trust_remote_code": True}
        self.tok = AutoTokenizer.from_pretrained(model_path, padding_side="left", **kw)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, **kw).to(device).eval()
        self.device, self.max_length = device, max_length
        self.hidden = self.model.config.hidden_size

    @torch.no_grad()
    def __call__(self, text: str) -> torch.Tensor:
        if not text.strip():
            return torch.zeros(self.hidden, dtype=torch.float16)
        enc = self.tok([text], truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
        out = self.model(**enc).last_hidden_state  # [1, L, H]
        return out[0, -1].to(torch.float16).cpu()  # batch 1, không padding -> token cuối


def encode_dir(enc: Encoder, data_dir: str, files: list[str], part_dir: str | None = None) -> dict:
    """Encode từng file; nếu có part_dir thì lưu mỗi file một .pt để chạy tiếp được khi bị ngắt."""
    items, agent_cache, n_trunc = {}, {}, 0
    if part_dir:
        os.makedirs(part_dir, exist_ok=True)
    for i, f in enumerate(files):
        part = os.path.join(part_dir, f[:-5] + ".pt") if part_dir else None
        if part and os.path.exists(part):
            items[f] = torch.load(part, weights_only=False)
            n_trunc += items[f].pop("n_trunc", 0)
            continue
        log = json.load(open(os.path.join(data_dir, f), encoding="utf-8"))
        contents, agents, label = step_texts(log)
        c, nt = [], 0
        for t in contents:
            nt += len(enc.tok(t, add_special_tokens=True)["input_ids"]) > enc.max_length if t.strip() else 0
            c.append(enc(t))
        a = []
        for name in agents:
            if name not in agent_cache:
                agent_cache[name] = enc(name)
            a.append(agent_cache[name])
        items[f] = {"content": torch.stack(c), "agent": torch.stack(a), "label": label, "T": len(c)}
        n_trunc += nt
        if part:
            torch.save({**items[f], "n_trunc": nt}, part)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    agents = sorted({n for f in files for n in step_texts(json.load(open(os.path.join(data_dir, f), encoding="utf-8")))[1]})
    return {"items": items, "n_truncated_steps": n_trunc, "agents": agents}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--subset", default="Algorithm-Generated")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--out_dir", default="features")
    ap.add_argument("--model_path", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--limit", type=int, default=0, help="chỉ encode N file đầu (debug)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"],
                    help="auto: fp16 trên GPU (như code gốc), fp32 trên CPU")
    a = ap.parse_args()
    import transformers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt_name = a.dtype if a.dtype != "auto" else ("float16" if dev == "cuda" else "float32")
    enc = Encoder(a.model_path, a.revision or None, dev, dtype=getattr(torch, dt_name))
    os.makedirs(a.out_dir, exist_ok=True)
    for split in a.splits:
        d = os.path.join(a.data_dir, a.subset, split)
        files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
        if a.limit:
            files = files[: a.limit]
        t0 = time.time()
        res = encode_dir(enc, d, files, os.path.join(a.out_dir, "parts", f"{a.subset}_{split}"))
        dt = time.time() - t0
        meta = {"model": a.model_path, "revision": a.revision, "subset": a.subset, "split": split,
                "n_files": len(files), "seconds": round(dt, 1), "sec_per_traj": round(dt / max(1, len(files)), 4),
                "n_truncated_steps": res["n_truncated_steps"], "agents": res["agents"],
                "torch": torch.__version__, "transformers": transformers.__version__,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "dtype": dt_name, "attn_impl": getattr(enc.model.config, "_attn_implementation", None)}
        path = os.path.join(a.out_dir, f"{a.subset}_{split}.pt")
        torch.save({"meta": meta, "items": res["items"]}, path)
        print(f"[encode] {split}: {len(files)} files, {dt:.0f}s -> {path}", json.dumps({k: v for k, v in meta.items() if k != 'agents'}), flush=True)


if __name__ == "__main__":
    main()
