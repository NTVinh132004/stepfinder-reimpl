"""Thống kê content embedding và agent embedding trên tập test Who&When.
Chạy từ gốc repo (cần dữ liệu và features_gpu/): .venv/bin/python on-tap/vai-tro-phuong-phap/thong_ke_embedding.py
"""
import json, glob, collections, torch, torch.nn.functional as F
for sub in ["Algorithm-Generated","Hand-Crafted"]:
    fs=sorted(glob.glob(f"data/raw/WhoWhen/Who&When/{sub}/*.json"))
    names=collections.Counter(); empty=0; steps=0; key=collections.Counter(); clen=[]
    for f in fs:
        log=json.load(open(f))
        for s in log["history"]:
            steps+=1
            n=(s.get("name") or s.get("role") or "").strip()
            key["name" if s.get("name") else ("role" if s.get("role") else "none")]+=1
            names[n]+=1
            c=str(s.get("content","") or "")
            if not c.strip(): empty+=1
            clen.append(len(c))
    clen.sort()
    print(f"\n{sub}: {len(fs)} logs, {steps} steps, distinct agent names {len(names)}, empty content {empty}, name-key {dict(key)}")
    print("  top names:", names.most_common(10))
    print("  content chars median/p90/max:", clen[len(clen)//2], clen[int(.9*len(clen))], clen[-1])
    feat=torch.load(f"features_gpu/{sub}_test.pt",weights_only=False)["items"]
    # agent vectors by name: map via first log
    vec={}
    for f in fs:
        fn=f.split("/")[-1]; it=feat.get(fn)
        if it is None: continue
        log=json.load(open(f))
        for i,s in enumerate(log["history"]):
            n=(s.get("name") or s.get("role") or "").strip()
            if n not in vec: vec[n]=it["agent"][i].float()
    top=[n for n,_ in names.most_common(6)]
    V=torch.stack([vec[n][:32] for n in top]); Vn=F.normalize(V,dim=-1)
    print("  cos (32 dims) among top names:"); 
    for i,n in enumerate(top): print("   ",f"{n[:22]:22s}",[round(x,2) for x in (Vn@Vn.T)[i].tolist()])
    W=torch.stack([vec[n] for n in top]); Wn=F.normalize(W,dim=-1)
    off=(Wn@Wn.T)[~torch.eye(len(top),dtype=bool)]
    print("  cos full 1024 off-diag mean:",round(off.mean().item(),3)," | 32-dim off-diag mean:",round((Vn@Vn.T)[~torch.eye(len(top),dtype=bool)].mean().item(),3))
    print("  vector norm (1024) mean:", round(W.norm(dim=-1).mean().item(),1), " first-32 norm:", round(V.norm(dim=-1).mean().item(),1))
