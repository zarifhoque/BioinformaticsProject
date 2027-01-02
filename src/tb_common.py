"""Shared, torch-free code for the TransBind reproduction / distillation notebooks.

    data   : raw Zenodo files -> clean per-residue cache (data/processed/<tag>/)
    splits : one fixed, hashed train/val split of PDNA-543
    metrics: MCC / AUPR / AUROC ..., threshold tuning, protein-level bootstrap CIs
    io     : results/*.json
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import pickle
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEAT_DIM = 1024  # ProtT5-XL

# file names exactly as they appear in Zenodo record 10215073
DATASETS = {
    "pdna543": dict(seq="PDNA543_seq.txt", label="PDNA543_label.txt", feat="LLM_features_pdna543.pkl.gz"),
    "pdna316": dict(seq="pdna316_seq.txt", label="pdna316_label.txt", feat="LLM_features_pdna316.gz"),
    "pdna224": dict(seq="pdna224_seq_and_label.txt", label=None, feat="LLM_features_pdna224.gz"),
    "pdna41": dict(seq="PDNA_TEST_sequence.txt", label="PDNA-TEST_label.txt", feat="LLM_features_pdna_test.gz"),
}


# ------------------------------------------------------------------ paths
def find_root(start=None) -> Path:
    """Walk up from the notebook's folder until a folder with src/ and data/ is found."""
    p = Path(start or Path.cwd()).resolve()
    for d in [p, *p.parents]:
        if (d / "src").is_dir() and (d / "data").is_dir():
            return d
    raise FileNotFoundError("Open the notebook from inside the project (a folder that has src/ and data/).")


# ------------------------------------------------------------------ raw files
def read_records(path):
    """'>id' header followed by one or more body lines -> [(id, [lines])]."""
    recs, cur = [], None
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            cur = (line[1:].strip(), [])
            recs.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return recs


def parse_labels(s: str) -> np.ndarray:
    s = s.strip()
    toks = s.split(",") if "," in s else list(s.replace(" ", ""))
    return np.array([int(float(t)) for t in toks if t.strip() != ""], dtype=np.uint8)


def read_pickle_gz(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        return pickle.load(f)


def _as_feat(a):
    """-> float32 (L, 1024) ndarray or None. Accepts numpy arrays / torch tensors, with or without a leading 1."""
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    if not isinstance(a, np.ndarray):
        return None
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2 and a.shape[1] == FEAT_DIM:
        return a
    return None


def extract_features(obj, ids, _depth=0):
    """Find the per-protein (L, 1024) arrays inside whatever the pickle holds, in `ids` order."""
    if isinstance(obj, dict) and ids and all(i in obj for i in ids) and _as_feat(obj[ids[0]]) is not None:
        return [_as_feat(obj[i]) for i in ids]                       # keyed by protein id
    if isinstance(obj, (list, tuple)) and len(obj) and _as_feat(obj[0]) is not None:
        return [_as_feat(a) for a in obj]                            # plain list, assumed in file order
    if isinstance(obj, dict):
        vals = list(obj.values())
        if vals and all(_as_feat(v) is not None for v in vals):
            return [_as_feat(v) for v in vals]                       # dict with other keys, insertion order
        if _depth < 2:
            for v in vals:
                try:
                    return extract_features(v, ids, _depth + 1)
                except ValueError:
                    pass
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            for c in obj.columns:
                col = list(obj[c])
                if col and _as_feat(col[0]) is not None:
                    return [_as_feat(a) for a in col]
    except ImportError:
        pass
    raise ValueError(f"could not find per-protein (L,{FEAT_DIM}) arrays; top-level type is {type(obj).__name__}"
                     + (f", keys={list(obj)[:5]}" if isinstance(obj, dict) else ""))


def align_features(feats, seqs):
    """Require feature rows == residues. If every protein has exactly one extra row, drop the last (</s>)."""
    diff = collections.Counter(int(f.shape[0]) - len(s) for f, s in zip(feats, seqs))
    if set(diff) == {0}:
        return feats, "aligned (rows == residues)"
    if set(diff) == {1}:
        return [f[:-1] for f in feats], "had +1 row per protein (</s>); last row dropped"
    bad = [i for i, (f, s) in enumerate(zip(feats, seqs)) if f.shape[0] != len(s)][:5]
    raise ValueError(f"features not aligned with sequences. (rows - length) histogram: {dict(diff)}; first bad idx {bad}")


def load_raw(tag, raw_dir):
    spec, raw = DATASETS[tag], Path(raw_dir)
    recs = read_records(raw / spec["seq"])
    ids = [r[0] for r in recs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{tag}: duplicate ids in sequence file")
    seqs = [r[1][0] for r in recs]
    if spec["label"] is None:                                  # header / seq / label
        labels = [parse_labels(r[1][1]) for r in recs]
    else:
        lrecs = read_records(raw / spec["label"])
        if [r[0] for r in lrecs] != ids:
            raise ValueError(f"{tag}: ids/order in {spec['label']} differ from {spec['seq']}")
        labels = [parse_labels(r[1][0]) for r in lrecs]
    for i, (s, l) in enumerate(zip(seqs, labels)):
        if len(s) != len(l):
            raise ValueError(f"{tag}: protein {ids[i]} has {len(s)} residues but {len(l)} labels")
    obj = read_pickle_gz(raw / spec["feat"])
    feats = extract_features(obj, ids)
    del obj
    if len(feats) != len(ids):
        raise ValueError(f"{tag}: {len(feats)} feature arrays vs {len(ids)} sequences")
    feats, note = align_features(feats, seqs)
    return ids, seqs, labels, feats, note


# ------------------------------------------------------------------ processed cache
@dataclass
class ProteinSet:
    tag: str
    ids: list
    seqs: list
    X: np.ndarray          # (n_residues, D) float32
    y: np.ndarray          # (n_residues,) uint8
    offsets: np.ndarray    # (n_proteins + 1,)

    def __len__(self):
        return len(self.ids)

    @property
    def lengths(self):
        return np.diff(self.offsets)

    def subset(self, wanted_ids):
        pos = {p: i for i, p in enumerate(self.ids)}
        idx = [pos[i] for i in wanted_ids]
        ridx = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx])
        lens = self.lengths[idx]
        return ProteinSet(self.tag, [self.ids[i] for i in idx], [self.seqs[i] for i in idx],
                          self.X[ridx], self.y[ridx], np.r_[0, np.cumsum(lens)])


def process_dataset(tag, raw_dir, out_dir, verbose=True):
    ids, seqs, labels, feats, note = load_raw(tag, raw_dir)
    lengths = np.array([len(s) for s in seqs])
    offsets = np.r_[0, np.cumsum(lengths)]
    raw_dtype = str(feats[0].dtype)
    X = np.concatenate(feats).astype(np.float32, copy=False)
    del feats
    y = np.concatenate(labels).astype(np.uint8)
    assert X.shape[0] == y.shape[0] == offsets[-1]
    assert np.isfinite(X).all(), f"{tag}: NaN/inf in features"
    assert set(np.unique(y).tolist()) <= {0, 1}, f"{tag}: labels are not binary"
    d = Path(out_dir) / tag
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "X.npy", X)
    np.save(d / "y.npy", y)
    np.save(d / "offsets.npy", offsets)
    (d / "meta.json").write_text(json.dumps(dict(tag=tag, ids=ids, seqs=seqs, feature_note=note, raw_dtype=raw_dtype)))
    if verbose:
        print(f"{tag:8s} proteins={len(ids):4d} residues={len(y):7d} positives={int(y.sum()):6d} "
              f"({100 * y.mean():.2f}%)  X={X.shape} raw_dtype={raw_dtype}  [{note}]")
    return d


def load_processed(tag, processed_dir, X_dir=None, mmap=False) -> ProteinSet:
    """X_dir: alternative folder holding X.npy (e.g. ESM-2 embeddings); y/offsets/ids always from `processed`."""
    d = Path(processed_dir) / tag
    meta = json.loads((d / "meta.json").read_text())
    X = np.load(Path(X_dir) / "X.npy" if X_dir else d / "X.npy", mmap_mode="r" if mmap else None)
    y, offsets = np.load(d / "y.npy"), np.load(d / "offsets.npy")
    assert X.shape[0] == y.shape[0] == offsets[-1], f"{tag}: X/y/offsets disagree {X.shape} {y.shape} {offsets[-1]}"
    return ProteinSet(tag, meta["ids"], meta["seqs"], X, y, offsets)


# ------------------------------------------------------------------ splits
def make_splits(ids, val_frac=0.1, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_val = int(round(len(ids) * val_frac))
    return dict(seed=seed, val_frac=val_frac,
                train=[ids[i] for i in np.sort(perm[n_val:])], val=[ids[i] for i in np.sort(perm[:n_val])])


def get_or_make_splits(path, ids, val_frac=0.1, seed=42):
    """Create splits.json once, then only ever load it (and verify its sha256)."""
    path = Path(path)
    sha_path = path.with_suffix(".sha256")
    if path.exists():
        text = path.read_text()
        if sha_path.exists() and hashlib.sha256(text.encode()).hexdigest() != sha_path.read_text().strip():
            raise RuntimeError("splits.json was modified after creation (sha256 mismatch)")
        sp = json.loads(text)
        assert set(sp["train"]) | set(sp["val"]) == set(ids), "splits.json does not match the current PDNA-543 ids"
        return sp
    sp = make_splits(ids, val_frac, seed)
    text = json.dumps(sp, indent=1, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    sha_path.write_text(hashlib.sha256(text.encode()).hexdigest())
    return sp


# ------------------------------------------------------------------ metrics
def sigmoid(m):
    return 1.0 / (1.0 + np.exp(-np.clip(m, -500, 500)))


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def margin_from_logits(logits):
    """2-class logits -> log-odds of the positive class (float64). softmax prob = sigmoid(margin)."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[:, 1] - logits[:, 0]


def _counts_by_threshold(y, s):
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    idx = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[idx].astype(np.float64)
    fps = (1 + idx - tps).astype(np.float64)
    return tps, fps


def average_precision(y, s):
    y = np.asarray(y).astype(np.int64)
    if y.sum() == 0:
        return float("nan")
    tps, fps = _counts_by_threshold(y, np.asarray(s, dtype=np.float64))
    precision, recall = tps / (tps + fps), tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def auroc(y, s):
    y = np.asarray(y).astype(np.int64)
    P, N = y.sum(), (1 - y).sum()
    if P == 0 or N == 0:
        return float("nan")
    tps, fps = _counts_by_threshold(y, np.asarray(s, dtype=np.float64))
    tpr, fpr = np.r_[0.0, tps / P], np.r_[0.0, fps / N]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def mcc_from(tp, tn, fp, fn):
    denom = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    return 0.0 if denom == 0 else float((tp * tn - fp * fn) / denom)


def binary_report(y, margin, thr=0.5, full=True):
    """Metrics at probability threshold `thr` (0.5 == argmax). AUROC/AUPR are threshold-free."""
    y = np.asarray(y).astype(np.int64)
    pred = (margin > logit(thr)).astype(np.int64)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = dict(thr=float(thr), mcc=mcc_from(tp, tn, fp, fn), precision=prec, recall=rec,
               specificity=tn / (tn + fp) if tn + fp else 0.0,
               f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
               aupr=average_precision(y, margin), auroc=auroc(y, margin))
    if full:
        out.update(tp=tp, tn=tn, fp=fp, fn=fn, n=int(y.size), pos_rate=float(y.mean()))
    return out


def tune_threshold(y, margin, grid=None, metric="mcc"):
    """Pick the probability threshold on VALIDATION data only. Returns (thr, value, at_grid_edge)."""
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2) if grid is None else np.asarray(grid)
    y = np.asarray(y).astype(np.int64)
    vals = []
    for t in grid:
        pred = margin > logit(t)
        tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        vals.append(mcc_from(tp, tn, fp, fn))
    k = int(np.argmax(vals))
    return float(grid[k]), float(vals[k]), bool(k in (0, len(grid) - 1))


def bootstrap_ci(y, margin, offsets, thr=0.5, n_boot=1000, seed=0, metrics=("mcc", "aupr", "auroc")):
    """Resample whole proteins with replacement -> {metric: (mean, lo2.5, hi97.5)}."""
    rng = np.random.default_rng(seed)
    starts, lens, n = offsets[:-1], np.diff(offsets), len(offsets) - 1
    acc = {m: [] for m in metrics}
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
        if y[idx].sum() == 0:
            continue
        r = binary_report(y[idx], margin[idx], thr, full=False)
        for m in metrics:
            acc[m].append(r[m])
    return {m: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for m, v in acc.items()}


# ------------------------------------------------------------------ results io
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_jsonable))


def env_info():
    info = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__)
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return info


def fmt_ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fmt_metrics(r):
    return (f"MCC {r['mcc']:.3f} | AUPR {r['aupr']:.3f} | AUROC {r['auroc']:.3f} | "
            f"P {r['precision']:.3f} | R {r['recall']:.3f} | F1 {r['f1']:.3f}")


def mcc_at(y, margin, thr=0.5):
    """MCC only (fast) at probability threshold `thr`."""
    y = np.asarray(y).astype(bool)
    pred = margin > logit(thr)
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    fp, fn = int((pred & ~y).sum()), int((~pred & y).sum())
    return mcc_from(tp, tn, fp, fn)


def paired_bootstrap(y, base, other, offsets, n_boot=500, seed=0):
    """Paired protein-level bootstrap of (other - base), averaging each metric over seeds first.

    base / other: lists over seeds of (margin, val_threshold). Same protein resample for both, so shared noise cancels.
    Returns {metric: dict(diff, lo, hi, p_gt0)} for mcc@0.5, mcc@val_thr and aupr (differences of seed-means).
    """
    rng = np.random.default_rng(seed)
    starts, lens, n = offsets[:-1], np.diff(offsets), len(offsets) - 1
    keys = ("mcc_at_0_5", "mcc_at_val_thr", "aupr")

    def mean_metrics(runs, idx, yb):
        return np.array([
            np.mean([mcc_at(yb, m[idx], 0.5) for m, _ in runs]),
            np.mean([mcc_at(yb, m[idx], t) for m, t in runs]),
            np.mean([average_precision(yb, m[idx]) for m, _ in runs])])

    full = np.arange(len(y))
    point = mean_metrics(other, full, y) - mean_metrics(base, full, y)
    acc = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
        yb = y[idx]
        if yb.sum() == 0:
            continue
        acc.append(mean_metrics(other, idx, yb) - mean_metrics(base, idx, yb))
    acc = np.array(acc)
    return {k: dict(diff=float(point[j]), lo=float(np.percentile(acc[:, j], 2.5)),
                    hi=float(np.percentile(acc[:, j], 97.5)), p_gt0=float((acc[:, j] > 0).mean()))
            for j, k in enumerate(keys)}
