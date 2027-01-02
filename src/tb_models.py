"""Torch code for the teacher notebooks: TransBind head, training loop, efficiency, ESM-2 embedding.

The head is a line-by-line copy of `Baseline_1` in the official cmd_run.py (same module names, so the
official state dict loads with strict=True). Differences, all deliberate:
  * `in_dim` is a parameter (1024 for ProtT5-XL, 320/480 for ESM-2 8M/35M)
  * forward() takes (B, D) -- one row per residue -- and returns LOGITS (official code applies softmax)
    Input (B, D) -> (B, D, 1) is exactly what the official code feeds the convolutions.
"""
from __future__ import annotations

import copy
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tb_common import binary_report, margin_from_logits, save_json, tune_threshold, env_info


# ------------------------------------------------------------------ utils
def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ model (copy of official Baseline_1)
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, **kwargs)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_1x1, red_1x1, out_3x3, out_5x5, out_pool):
        super().__init__()
        self.branch1 = ConvBlock(in_channels, out_1x1, kernel_size=1)
        self.branch2 = nn.Sequential(
            ConvBlock(in_channels, red_1x1, kernel_size=1, padding=0),
            ConvBlock(red_1x1, out_3x3, kernel_size=3, padding=1),
        )
        self.branch3 = nn.Sequential(
            ConvBlock(in_channels, red_1x1, kernel_size=1),
            ConvBlock(red_1x1, out_5x5, kernel_size=5, padding=2),
        )
        # NOTE: MaxPool2d on a 3-D (B, C, L) tensor is read as unbatched (C', H, W) = (B, C, L), so it pools over
        # neighbouring CHANNELS. This is what the official code does; kept so the official weights stay valid.
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, padding=1, stride=1),
            ConvBlock(in_channels, out_pool, kernel_size=1),
        )

    def forward(self, x):
        return torch.cat([b(x) for b in (self.branch1, self.branch2, self.branch3, self.branch4)], 1)


class TransBindHead(nn.Module):
    def __init__(self, in_dim=1024):
        super().__init__()
        self.in_dim = in_dim
        self.inception_1 = InceptionBlock(in_dim, 128, 128, 128, 128, 128)   # -> 512 channels
        self.inception_2 = InceptionBlock(512, 64, 64, 64, 64, 64)           # -> 256
        self.inception_3 = InceptionBlock(256, 32, 32, 32, 32, 32)           # -> 128
        self.linear_1 = nn.Linear(128, 32)
        self.linear_2 = nn.Linear(32, 2)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):                      # x: (B, D)  one row per residue
        x = x.unsqueeze(-1)                    # (B, D, 1)
        x = self.dropout(self.inception_1(x))
        x = self.dropout(self.inception_2(x))
        x = self.dropout(self.inception_3(x))
        x = x.mean(dim=2)                      # mean over a length-1 axis, kept for fidelity
        x = F.relu(self.linear_1(x))
        return self.linear_2(x)                # logits


def load_official_weights(path, in_dim=1024):
    """Load the authors' residue-level checkpoint into TransBindHead (strict: any key/shape mismatch raises)."""
    try:
        sd = torch.load(path, map_location="cpu")
    except Exception:                          # whole-module pickles need weights_only=False; file is from Zenodo
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    for key in ("state_dict", "model_state_dict"):
        if key in sd:
            sd = sd[key]
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    model = TransBindHead(in_dim)
    model.load_state_dict(sd, strict=True)
    return model.eval()


# ------------------------------------------------------------------ inference / training
@torch.no_grad()
def predict_logits(model, X, device, batch_size=8192):
    model.eval()
    model.to(device)
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size])).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def predict_sets(model, sets: dict, device):
    """{tag: ProteinSet} -> {tag: logits (n_residues, 2)}"""
    return {t: predict_logits(model, ps.X, device) for t, ps in sets.items()}


def class_weights(y):
    """Paper: w_k = 1/c_k, normalised to sum to 1."""
    c = np.bincount(np.asarray(y).astype(int), minlength=2).astype(np.float64)
    w = 1.0 / c
    return w / w.sum()


def train_head(model, Xtr, ytr, Xva, yva, device, *, epochs=40, batch_size=1024, lr=1e-3, weight_decay=0.0,
               patience=6, seed=0, monitor="aupr", log=print):
    """Weighted cross-entropy on residue rows; early stopping on a threshold-free val metric.

    The paper does not publish optimiser / lr / epochs; these defaults are OUR choices (report them as such).
    Returns (model with best weights loaded, history list).
    """
    set_seed(seed)
    model.to(device)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(device)
    yt = torch.from_numpy(np.asarray(ytr).astype(np.int64)).to(device)
    w = torch.tensor(class_weights(ytr), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    n = len(yt)
    best_score, best_state, best_ep, history = -np.inf, None, -1, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        total, seen = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:                   # BatchNorm cannot train on a single row
                continue
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        margin = margin_from_logits(predict_logits(model, Xva, device))
        rep = binary_report(yva, margin, 0.5, full=False)
        score = rep["aupr"] if monitor == "aupr" else rep["mcc"]
        history.append(dict(epoch=ep + 1, train_loss=total / max(seen, 1), val_aupr=rep["aupr"], val_mcc_at_0_5=rep["mcc"]))
        improved = score > best_score
        if improved:
            best_score, best_ep = score, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  ep {ep + 1:2d}  loss {total / max(seen, 1):.4f}  val AUPR {rep['aupr']:.4f}  val MCC@0.5 {rep['mcc']:.4f}"
            + ("  *" if improved else ""))
        if ep + 1 - best_ep >= patience:
            log(f"  early stop (best epoch {best_ep})")
            break
    if best_state is not None:          # None only if the monitor metric was NaN every epoch
        model.load_state_dict(best_state)
    return model.eval(), history


def save_checkpoint(model, path, meta=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), in_dim=model.in_dim, meta=meta or {}), path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TransBindHead(ck["in_dim"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck.get("meta", {})


# ------------------------------------------------------------------ efficiency
def _timeit(fn, warmup, iters, cuda):
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), mean_ms=float(np.mean(ts)))


def flops_per_residue(model, in_dim):
    """FLOPs (2 x MACs) for one residue row, eval mode. None if this torch has no FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    m = copy.deepcopy(model).cpu().eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.randn(1, in_dim))
    return int(fc.get_total_flops())


def efficiency_report(model, in_dim, lengths=(100, 355, 500, 1000), warmup=10, iters=50, gpu=True):
    """Head-only cost. Latency for a protein of length L = one forward pass over L residue rows.
    CPU: fp32, 1 thread. GPU: fp32, synchronised. Add the encoder's cost separately for the full teacher."""
    rep = dict(params=count_params(model))
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    rep["disk_mb"] = len(buf.getvalue()) / 1e6
    loads = []
    for _ in range(5):
        t0 = time.perf_counter()
        m2 = TransBindHead(in_dim)
        m2.load_state_dict(torch.load(io.BytesIO(buf.getvalue()), map_location="cpu"))
        loads.append((time.perf_counter() - t0) * 1e3)
    rep["load_ms"] = float(np.median(loads))
    f = flops_per_residue(model, in_dim)
    rep["flops_per_residue"] = f
    rep["flops_at_L355"] = None if f is None else f * 355

    cpu_model = copy.deepcopy(model).cpu().eval()
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    rep["cpu_1thread"] = {}
    with torch.inference_mode():
        for L in lengths:
            x = torch.randn(L, in_dim)
            rep["cpu_1thread"][L] = _timeit(lambda: cpu_model(x), warmup, iters, False)
    torch.set_num_threads(prev)

    if gpu and torch.cuda.is_available():
        gmodel = copy.deepcopy(model).cuda().eval()
        rep["gpu"], rep["gpu_name"] = {}, torch.cuda.get_device_name(0)
        with torch.inference_mode():
            for L in lengths:
                x = torch.randn(L, in_dim, device="cuda")
                rep["gpu"][L] = _timeit(lambda: gmodel(x), warmup, iters, True)
            torch.cuda.reset_peak_memory_stats()
            gmodel(torch.randn(max(lengths), in_dim, device="cuda"))
            torch.cuda.synchronize()
            rep["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return rep


# ------------------------------------------------------------------ ESM-2 (frozen encoder teachers)
ESM2 = {
    "esm2_8m": dict(model_id="facebook/esm2_t6_8M_UR50D", dim=320),
    "esm2_35m": dict(model_id="facebook/esm2_t12_35M_UR50D", dim=480),
}


def embed_esm2(seqs, model_id, device=None, max_res=1022, batch_tokens=8192, fp16=True, log=print):
    """Per-residue last-layer embeddings (special tokens removed). Proteins longer than `max_res` (ESM-2's
    1024-token limit) are cut into consecutive chunks that are embedded independently and concatenated."""
    from transformers import AutoTokenizer, EsmModel
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = EsmModel.from_pretrained(model_id, add_pooling_layer=False).to(device).eval()
    use_half = bool(fp16 and device.type == "cuda")
    if use_half:
        enc = enc.half()
    chunks = [(i, st, s[st:st + max_res]) for i, s in enumerate(seqs) for st in range(0, len(s), max_res)]
    n_long = sum(len(s) > max_res for s in seqs)
    if n_long:
        log(f"  {n_long} protein(s) longer than {max_res} residues are embedded in chunks")
    order = sorted(range(len(chunks)), key=lambda k: len(chunks[k][2]))
    out, i = [None] * len(chunks), 0
    while i < len(order):
        batch, longest = [], 0
        while i < len(order):
            L = len(chunks[order[i]][2])
            if batch and (len(batch) + 1) * max(longest, L) > batch_tokens:
                break
            batch.append(order[i])
            longest = max(longest, L)
            i += 1
        t = tok([chunks[k][2] for k in batch], return_tensors="pt", padding=True)
        t = {k: v.to(device) for k, v in t.items()}
        with torch.inference_mode():
            h = enc(**t).last_hidden_state
        for b, k in enumerate(batch):
            out[k] = h[b, 1:1 + len(chunks[k][2])].float().cpu().numpy()
    per = [[] for _ in seqs]
    for (pi, st, _), arr in zip(chunks, out):
        per[pi].append((st, arr))
    res = [np.concatenate([a for _, a in sorted(p, key=lambda z: z[0])]) for p in per]
    assert all(len(r) == len(s) for r, s in zip(res, seqs))
    return res, dict(device=str(device), fp16=use_half, n_chunked=n_long)


def embed_and_cache(tag, key, processed_dir, emb_dir, log=print, **kw):
    """Embed one dataset with ESM2[key] and save data/embeddings/<key>/<tag>/X.npy (skipped if it exists)."""
    out = Path(emb_dir) / key / tag
    if (out / "X.npy").exists():
        log(f"{tag}: cached")
        return out
    meta = json.loads((Path(processed_dir) / tag / "meta.json").read_text())
    embs, info = embed_esm2(meta["seqs"], ESM2[key]["model_id"], log=log, **kw)
    X = np.concatenate(embs).astype(np.float32)
    assert X.shape[0] == np.load(Path(processed_dir) / tag / "offsets.npy")[-1]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    log(f"{tag}: {X.shape} {info}")
    return out


def time_esm2_encoder(key, lengths=(100, 355, 500, 1000), warmup=3, iters=10, gpu=True):
    """Encoder cost: CPU fp32 1 thread, and GPU fp16 (as used for embedding). Lengths in residues."""
    from transformers import AutoTokenizer, EsmModel
    mid = ESM2[key]["model_id"]
    tok = AutoTokenizer.from_pretrained(mid)
    enc = EsmModel.from_pretrained(mid, add_pooling_layer=False).eval()
    rep = dict(params=count_params(enc), cpu_1thread={})
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for L in lengths:
            t = tok(["A" * min(L, 1022)], return_tensors="pt")
            rep["cpu_1thread"][L] = _timeit(lambda: enc(**t), warmup, iters, False)
    torch.set_num_threads(prev)
    if gpu and torch.cuda.is_available():
        g = enc.half().cuda()
        rep["gpu_fp16"] = {}
        with torch.inference_mode():
            for L in lengths:
                t = {k: v.cuda() for k, v in tok(["A" * min(L, 1022)], return_tensors="pt").items()}
                rep["gpu_fp16"][L] = _timeit(lambda: g(**t), 10, 50, True)
    return rep


# ------------------------------------------------------------------ multi-seed protocol (shared by all teachers)
def run_seeds(in_dim, tr, va, te, device, seeds, hp, log=print):
    """Train one head per seed on `tr`, early-stop on `va`, tune the threshold on `va`, report on `te`."""
    runs = {}
    for seed in seeds:
        log(f"--- seed {seed}")
        model, hist = train_head(TransBindHead(in_dim), tr.X, tr.y, va.X, va.y, device, seed=seed, log=log, **hp)
        mv = margin_from_logits(predict_logits(model, va.X, device))
        mt = margin_from_logits(predict_logits(model, te.X, device))
        thr, val_mcc, edge = tune_threshold(va.y, mv)
        runs[seed] = dict(model=model, history=hist, val=binary_report(va.y, mv, 0.5),
                          test_at_0_5=binary_report(te.y, mt, 0.5), test_at_val_thr=binary_report(te.y, mt, thr),
                          thr=thr, val_mcc_at_thr=val_mcc, thr_at_grid_edge=edge, test_margin=mt)
    return runs


def summarize_runs(runs):
    """mean / std over seeds."""
    def agg(section, metric):
        v = np.array([r[section][metric] for r in runs.values()])
        return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    out = {}
    for section in ("val", "test_at_0_5", "test_at_val_thr"):
        out[section] = {m: agg(section, m) for m in ("mcc", "aupr", "auroc", "precision", "recall", "f1")}
    thr = np.array([r["thr"] for r in runs.values()])
    out["val_threshold"] = dict(mean=float(thr.mean()), values=thr.tolist(),
                                any_at_grid_edge=bool(any(r["thr_at_grid_edge"] for r in runs.values())))
    return out


def best_seed_by_val(runs, metric="aupr"):
    return max(runs, key=lambda s: runs[s]["val"][metric])


def save_outputs(name, runs, best_seed, sets, device, results_dir, extra=None):
    """Checkpoints for every seed + logits of the val-selected seed on every set (needed later for KD)."""
    results_dir = Path(results_dir)
    for seed, r in runs.items():
        save_checkpoint(r["model"], results_dir / "checkpoints" / name / f"seed{seed}.pt", dict(seed=seed, thr=r["thr"]))
    lg = predict_sets(runs[best_seed]["model"], sets, device)
    d = results_dir / "logits" / name
    d.mkdir(parents=True, exist_ok=True)
    for tag, arr in lg.items():
        np.save(d / f"{tag}.npy", arr)
    payload = dict(name=name, best_seed=best_seed, summary=summarize_runs(runs), env=env_info(),
                   per_seed={str(s): {k: v for k, v in r.items() if k not in ("model", "test_margin", "history")}
                             for s, r in runs.items()})
    payload.update(extra or {})
    save_json(results_dir / f"{name}.json", payload)
    return payload


def fmt_efficiency(rep):
    lines = [f"params {rep['params']:,} | disk {rep['disk_mb']:.2f} MB | load {rep['load_ms']:.1f} ms | "
             f"FLOPs/residue {rep['flops_per_residue']:,}" if rep.get("flops_per_residue") else
             f"params {rep['params']:,} | disk {rep['disk_mb']:.2f} MB | load {rep['load_ms']:.1f} ms"]
    lines.append("CPU 1 thread, median ms by length : " + "  ".join(f"L={L}: {v['median_ms']:.2f}" for L, v in rep["cpu_1thread"].items()))
    if "gpu" in rep:
        lines.append(f"GPU ({rep['gpu_name']}) median ms     : " + "  ".join(f"L={L}: {v['median_ms']:.2f}" for L, v in rep["gpu"].items())
                     + f"  | peak mem {rep['gpu_peak_mem_mb']:.0f} MB")
    return "\n".join(lines)
