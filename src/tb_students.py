"""Sequence-only student models and the A (labels only) / B (labels + KD) experiment runner.

Every student maps an amino-acid sequence to per-residue logits and uses NO protein language model:
    forward(tokens (B, L) long, mask (B, L) bool) -> logits (B, L, 2)
Padding never influences real positions (activations are zeroed at padded positions before every convolution, norms
are per position, attention/LSTM are masked/packed), so a protein gives the same output alone or inside a batch.
"""
from __future__ import annotations

import copy
import dataclasses
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tb_common as C
from .tb_models import _timeit, best_seed_by_val, class_weights, count_params, set_seed, summarize_runs

# ------------------------------------------------------------------ tokens / datasets
AA = "ACDEFGHIKLMNPQRSTVWY"
VOCAB = 22                                   # 0 = pad, 1..20 = amino acids, 21 = anything else (X, U, B, Z, O)
_LUT = np.full(256, 21, dtype=np.int64)
for _i, _a in enumerate(AA):
    _LUT[ord(_a)] = _i + 1


def encode(seq: str) -> np.ndarray:
    return _LUT[np.frombuffer(seq.upper().encode("ascii", "replace"), dtype=np.uint8)]


@dataclass
class SeqSet:
    tag: str
    ids: list
    seqs: list
    tokens: np.ndarray               # (n_residues,) int64
    y: np.ndarray                    # (n_residues,) uint8
    offsets: np.ndarray              # (n_proteins + 1,)
    teacher: np.ndarray | None = None  # (n_residues, 2) teacher logits, optional

    def __len__(self):
        return len(self.ids)

    @property
    def lengths(self):
        return np.diff(self.offsets)

    def subset(self, wanted_ids):
        pos = {p: i for i, p in enumerate(self.ids)}
        idx = [pos[i] for i in wanted_ids]
        ridx = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx])
        return SeqSet(self.tag, [self.ids[i] for i in idx], [self.seqs[i] for i in idx], self.tokens[ridx], self.y[ridx],
                      np.r_[0, np.cumsum(self.lengths[idx])], None if self.teacher is None else self.teacher[ridx])


def load_seqset(tag, processed_dir) -> SeqSet:
    """Sequences + labels only (no feature matrix is read)."""
    d = Path(processed_dir) / tag
    meta = json.loads((d / "meta.json").read_text())
    y, offsets = np.load(d / "y.npy"), np.load(d / "offsets.npy")
    tokens = np.concatenate([encode(s) for s in meta["seqs"]])
    assert len(tokens) == len(y) == offsets[-1]
    return SeqSet(tag, meta["ids"], meta["seqs"], tokens, y, offsets)


def with_teacher(ss: SeqSet, logits) -> SeqSet:
    logits = np.asarray(logits, dtype=np.float32)
    assert logits.shape == (len(ss.y), 2), f"teacher logits {logits.shape} do not match {len(ss.y)} residues"
    return dataclasses.replace(ss, teacher=logits)


CONDITIONS = {                      # condition name -> teacher whose logits are distilled (None = labels only)
    "A_noKD": None,
    "B1_kd_transbind_retrain": "teacher_transbind_retrain",
    "B2_kd_esm2_35m": "teacher_esm2_35m",
    "B3_kd_esm2_8m": "teacher_esm2_8m",
    "B4_kd_transbind_official": "teacher_transbind_official",
}


def load_available_teachers(results_dir, n_res, log=print):
    """{condition: logits} for every teacher whose notebook has been run; missing ones are skipped with a message."""
    out = {}
    for cond, teacher in CONDITIONS.items():
        if teacher is None:
            continue
        f = Path(results_dir) / "logits" / teacher / "pdna543.npy"
        if not f.exists():
            log(f"  [skip] {cond}: {f} not found (run the {teacher} notebook first)")
            continue
        lg = np.load(f)
        assert lg.shape == (n_res, 2), f"{f}: shape {lg.shape}, expected ({n_res}, 2)"
        out[cond] = lg
    return out


# ------------------------------------------------------------------ batching
def make_batches(lengths, tokens_per_batch, rng=None, max_proteins=64):
    """Groups of protein indices with similar length. rng=None -> deterministic (sorted); else noisy-sorted + shuffled."""
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
    else:
        order = np.argsort(lengths * np.exp(rng.normal(0.0, 0.15, len(lengths))), kind="stable")
    batches, cur, longest = [], [], 0
    for i in order:
        L = int(lengths[i])
        if cur and ((len(cur) + 1) * max(longest, L) > tokens_per_batch or len(cur) >= max_proteins):
            batches.append(cur)
            cur, longest = [], 0
        cur.append(int(i))
        longest = max(longest, L)
    if cur:
        batches.append(cur)
    if rng is not None:
        batches = [batches[j] for j in rng.permutation(len(batches))]
    return batches


def collate_np(ss: SeqSet, batch, with_teacher=False):
    lens = ss.lengths[batch]
    B, Lmax = len(batch), int(lens.max())
    tok = np.zeros((B, Lmax), np.int64)
    lab = np.zeros((B, Lmax), np.int64)
    mask = np.zeros((B, Lmax), bool)
    tea = np.zeros((B, Lmax, 2), np.float32) if (with_teacher and ss.teacher is not None) else None
    for b, i in enumerate(batch):
        s, e = int(ss.offsets[i]), int(ss.offsets[i + 1])
        n = e - s
        tok[b, :n], lab[b, :n], mask[b, :n] = ss.tokens[s:e], ss.y[s:e], True
        if tea is not None:
            tea[b, :n] = ss.teacher[s:e]
    return tok, lab, mask, tea


def collate(ss, batch, device, with_teacher=False):
    tok, lab, mask, tea = collate_np(ss, batch, with_teacher)
    t = lambda a: torch.from_numpy(a).to(device)
    return t(tok), t(lab), t(mask), (None if tea is None else t(tea))


# ------------------------------------------------------------------ models
class LN1d(nn.Module):
    """LayerNorm over channels for (B, C, L): per-position, so padding cannot leak into real positions."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class SqueezeExcite(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, c // r)
        self.fc2 = nn.Linear(c // r, c)

    def forward(self, h, m):                       # h (B, C, L), m (B, 1, L) float
        s = (h * m).sum(2) / m.sum(2).clamp(min=1.0)            # mean over REAL positions only
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return h * g.unsqueeze(-1)


class ResDilatedBlock(nn.Module):
    def __init__(self, c, dilation, dropout, se=False):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.norm = LN1d(c)
        self.drop = nn.Dropout(dropout)
        self.se = SqueezeExcite(c) if se else None

    def forward(self, x, m):
        h = self.drop(F.relu(self.norm(self.conv(x * m))))
        if self.se is not None:
            h = self.se(h, m)
        return (x + h) * m


class DilatedCNN(nn.Module):
    """Embedding -> 5 residual dilated conv blocks (dilations 1,2,4,8,16; receptive field 63) -> per-residue head."""

    def __init__(self, c=144, dilations=(1, 2, 4, 8, 16), dropout=0.2, se=False, emb=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.inp = nn.Conv1d(emb, c, 1)
        self.blocks = nn.ModuleList([ResDilatedBlock(c, d, dropout, se) for d in dilations])
        self.out = nn.Conv1d(c, 2, 1)

    def forward(self, tokens, mask):
        m = mask.unsqueeze(1).float()
        x = self.inp(self.embed(tokens).transpose(1, 2)) * m
        for b in self.blocks:
            x = b(x, m)
        return self.out(x).transpose(1, 2)


class CNNAttn(nn.Module):
    """Embedding -> 2 residual conv (k=5) -> one self-attention + FFN block (global context) -> per-residue head."""

    def __init__(self, c=128, heads=4, ff=256, dropout=0.2, emb=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.inp = nn.Conv1d(emb, c, 1)
        self.conv1, self.norm1 = nn.Conv1d(c, c, 5, padding=2), LN1d(c)
        self.conv2, self.norm2 = nn.Conv1d(c, c, 5, padding=2), LN1d(c)
        self.attn = nn.MultiheadAttention(c, heads, dropout=0.1, batch_first=True)
        self.norm_a = nn.LayerNorm(c)
        self.ff = nn.Sequential(nn.Linear(c, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, c))
        self.norm_f = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(c, 2)

    def forward(self, tokens, mask):
        m = mask.unsqueeze(1).float()
        x = self.inp(self.embed(tokens).transpose(1, 2)) * m
        x = (x + self.drop(F.relu(self.norm1(self.conv1(x))))) * m
        x = (x + self.drop(F.relu(self.norm2(self.conv2(x))))) * m
        h = x.transpose(1, 2)                                              # (B, L, C)
        a, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        h = self.norm_a(h + self.drop(a))
        h = self.norm_f(h + self.drop(self.ff(h)))
        return self.out(h)


class SepBlock(nn.Module):
    def __init__(self, c, k, dropout):
        super().__init__()
        self.dw = nn.Conv1d(c, c, k, padding=k // 2, groups=c)             # depthwise
        self.pw = nn.Conv1d(c, c, 1)                                       # pointwise
        self.norm = LN1d(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m):
        h = self.drop(F.relu(self.norm(self.pw(self.dw(x * m)))))
        return (x + h) * m


class SeparableCNN(nn.Module):
    """Embedding -> 8 residual depthwise-separable conv blocks (k=9; receptive field 65) -> per-residue head."""

    def __init__(self, c=192, k=9, blocks=8, dropout=0.2, emb=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.inp = nn.Conv1d(emb, c, 1)
        self.blocks = nn.ModuleList([SepBlock(c, k, dropout) for _ in range(blocks)])
        self.out = nn.Conv1d(c, 2, 1)

    def forward(self, tokens, mask):
        m = mask.unsqueeze(1).float()
        x = self.inp(self.embed(tokens).transpose(1, 2)) * m
        for b in self.blocks:
            x = b(x, m)
        return self.out(x).transpose(1, 2)


class BiLSTM(nn.Module):
    """Embedding -> 2-layer bidirectional LSTM (packed, so padding is skipped) -> per-residue head."""

    def __init__(self, hidden=96, layers=2, dropout=0.2, emb=64):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, tokens, mask):
        x = self.embed(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        y, _ = self.lstm(packed)
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=tokens.shape[1])
        return self.out(self.drop(y))


def sinusoid(L, d, device):
    pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TinyTransformer(nn.Module):
    """Embedding + sinusoidal positions -> 4 pre-norm transformer encoder layers (d=96, 4 heads) -> per-residue head."""

    def __init__(self, d=96, heads=4, layers=4, ff=192, dropout=0.1):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(VOCAB, d, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)

    def forward(self, tokens, mask):
        x = self.embed(tokens) * math.sqrt(self.d) + sinusoid(tokens.shape[1], self.d, tokens.device)
        x = self.encoder(x, src_key_padding_mask=~mask)
        return self.out(self.norm(x))


STUDENTS = {
    "dilated_cnn": ("DilatedCNN", lambda: DilatedCNN()),
    "cnn_attn": ("CNNAttn", lambda: CNNAttn()),
    "separable_cnn": ("SeparableCNN", lambda: SeparableCNN()),
    "se_dilated_cnn": ("SEDilatedCNN", lambda: DilatedCNN(se=True)),
    "bilstm": ("BiLSTM", lambda: BiLSTM()),
    "tiny_transformer": ("TinyTransformer", lambda: TinyTransformer()),
}


def build_student(key):
    return STUDENTS[key][1]()


# ------------------------------------------------------------------ training / prediction
@torch.no_grad()
def predict_student(model, ss: SeqSet, device, tokens_per_batch=16384):
    """Logits for every residue of `ss`, in file order -> (n_residues, 2) float32."""
    model.eval()
    model.to(device)
    out = np.zeros((len(ss.y), 2), np.float32)
    lens = ss.lengths
    for batch in make_batches(lens, tokens_per_batch, None):
        tok, _, mask, _ = collate(ss, batch, device)
        lg = model(tok, mask).float().cpu().numpy()
        for b, i in enumerate(batch):
            out[ss.offsets[i]:ss.offsets[i] + lens[i]] = lg[b, :lens[i]]
    return out


def train_student(model, tr: SeqSet, va: SeqSet, device, *, alpha=0.5, temp=2.0, epochs=80, tokens_per_batch=4096,
                  lr=2e-3, weight_decay=1e-2, patience=10, seed=0, log=print):
    """Class-weighted CE on the labels. If `tr.teacher` is set, loss = alpha*CE + (1-alpha)*T^2*KL(teacher||student).
    Early stopping uses validation AUPR against the TRUE labels in both cases."""
    set_seed(seed)
    model.to(device)
    kd = tr.teacher is not None
    w = torch.tensor(class_weights(tr.y), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    best_score, best_state, best_ep, history = -np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for batch in make_batches(tr.lengths, tokens_per_batch, rng):
            tok, lab, mask, tea = collate(tr, batch, device, with_teacher=kd)
            opt.zero_grad(set_to_none=True)
            logits = model(tok, mask)[mask]                                   # (n_real_residues, 2)
            loss = F.cross_entropy(logits, lab[mask], weight=w)
            if kd:
                soft = F.kl_div(F.log_softmax(logits / temp, dim=-1), F.softmax(tea[mask] / temp, dim=-1),
                                reduction="batchmean") * temp ** 2
                loss = alpha * loss + (1.0 - alpha) * soft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n = int(mask.sum())
            total += loss.item() * n
            seen += n
        rep = C.binary_report(va.y, C.margin_from_logits(predict_student(model, va, device)), 0.5, full=False)
        history.append(dict(epoch=ep, train_loss=total / max(seen, 1), val_aupr=rep["aupr"], val_mcc_at_0_5=rep["mcc"]))
        if rep["aupr"] > best_score:
            best_score, best_ep = rep["aupr"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  ep {ep:2d}  loss {total / max(seen, 1):.4f}  val AUPR {rep['aupr']:.4f}  val MCC@0.5 {rep['mcc']:.4f}"
            + ("  *" if best_ep == ep else ""))
        if ep - best_ep >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), history, best_ep


def run_condition(name, build_fn, tr, va, te, device, seeds, hp, *, alpha=0.5, temp=2.0, verbose=False, log=print):
    """One experimental condition = one student per seed. Identical seeds give identical initialisation, batch order
    and dropout streams across conditions, so A vs B differ only through the loss."""
    runs = {}
    for seed in seeds:
        set_seed(seed)
        model = build_fn()
        model, hist, best_ep = train_student(model, tr, va, device, alpha=alpha, temp=temp, seed=seed,
                                             log=(log if verbose else (lambda *a, **k: None)), **hp)
        mv = C.margin_from_logits(predict_student(model, va, device))
        mt = C.margin_from_logits(predict_student(model, te, device))
        thr, val_mcc, edge = C.tune_threshold(va.y, mv)
        runs[seed] = dict(model=model, history=hist, best_epoch=best_ep, val=C.binary_report(va.y, mv, 0.5),
                          test_at_0_5=C.binary_report(te.y, mt, 0.5), test_at_val_thr=C.binary_report(te.y, mt, thr),
                          thr=thr, val_mcc_at_thr=val_mcc, thr_at_grid_edge=edge, test_margin=mt)
        r = runs[seed]
        log(f"  {name} seed {seed}: best epoch {best_ep:2d} | val AUPR {r['val']['aupr']:.3f} | "
            f"test MCC@0.5 {r['test_at_0_5']['mcc']:.3f}  AUPR {r['test_at_0_5']['aupr']:.3f}")
    return runs


# ------------------------------------------------------------------ reporting
def print_comparison(all_runs, te, base="A_noKD", n_boot=500, log=print):
    """Mean +- std over seeds for every condition, then paired protein-bootstrap differences vs `base`."""
    summary = {c: summarize_runs(r) for c, r in all_runs.items()}
    cell = lambda S, sec, m: f"{S[sec][m]['mean']:.3f}+-{S[sec][m]['std']:.3f}"
    log(f"{'condition':27s}{'val AUPR':>14s}{'MCC@0.5':>14s}{'MCC@val-thr':>14s}{'AUPR':>14s}{'AUROC':>14s}   (test = PDNA-41)")
    for c, S in summary.items():
        log(f"{c:27s}{cell(S, 'val', 'aupr'):>14s}{cell(S, 'test_at_0_5', 'mcc'):>14s}{cell(S, 'test_at_val_thr', 'mcc'):>14s}"
            f"{cell(S, 'test_at_0_5', 'aupr'):>14s}{cell(S, 'test_at_0_5', 'auroc'):>14s}")
    paired = {}
    if base in all_runs and len(all_runs) > 1:
        b = [(r["test_margin"], r["thr"]) for r in all_runs[base].values()]
        log(f"\npaired difference vs {base}  (seed-averaged; 95% CI from resampling proteins; * = CI excludes 0)")
        log(f"{'condition':27s}{'d MCC@0.5':>24s}{'d MCC@val-thr':>24s}{'d AUPR':>24s}")
        for c, runs in all_runs.items():
            if c == base:
                continue
            o = [(r["test_margin"], r["thr"]) for r in runs.values()]
            p = C.paired_bootstrap(te.y, b, o, te.offsets, n_boot=n_boot)
            paired[c] = p
            f = lambda d: f"{d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]" + ("*" if d["lo"] > 0 or d["hi"] < 0 else " ")
            log(f"{c:27s}{f(p['mcc_at_0_5']):>24s}{f(p['mcc_at_val_thr']):>24s}{f(p['aupr']):>24s}")
    return dict(summary=summary, paired=paired)


# ------------------------------------------------------------------ efficiency
def _lstm_flops(model, L):
    tot = 0
    for m in model.modules():
        if isinstance(m, nn.LSTM):
            dirs = 2 if m.bidirectional else 1
            for layer in range(m.num_layers):
                inp = m.input_size if layer == 0 else m.hidden_size * dirs
                tot += L * dirs * 2 * 4 * m.hidden_size * (inp + m.hidden_size)
    return tot


def student_efficiency(model, build_fn, lengths=(100, 355, 500, 1000), warmup=10, iters=50, gpu=True):
    """Full cost of the student (it has no encoder). CPU: fp32, 1 thread. GPU: fp32, synchronised."""
    from torch.utils.flop_counter import FlopCounterMode
    rep = dict(params=count_params(model))
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    rep["disk_mb"] = len(buf.getvalue()) / 1e6
    loads = []
    for _ in range(5):
        t0 = time.perf_counter()
        m2 = build_fn()
        m2.load_state_dict(torch.load(io.BytesIO(buf.getvalue()), map_location="cpu"))
        loads.append((time.perf_counter() - t0) * 1e3)
    rep["load_ms"] = float(np.median(loads))

    def inputs(L, dev):
        return torch.randint(1, 21, (1, L), device=dev), torch.ones(1, L, dtype=torch.bool, device=dev)

    cpu = copy.deepcopy(model).cpu().eval()
    # FLOPs are counted on a train-mode copy: eval/no_grad uses fused attention kernels that the counter cannot see.
    counter_model = copy.deepcopy(model).cpu().train()
    rep["flops"] = {}
    for L in lengths:
        with FlopCounterMode(display=False) as fc:
            counter_model(*inputs(L, "cpu"))
        rep["flops"][L] = int(fc.get_total_flops()) + _lstm_flops(counter_model, L)   # counter has no LSTM rule
    rep["flops_note"] = "2 x MACs of matmul/conv/attention (LSTM added analytically); elementwise ops not counted"
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    rep["cpu_1thread"] = {}
    with torch.inference_mode():
        for L in lengths:
            tok, mask = inputs(L, "cpu")
            rep["cpu_1thread"][L] = _timeit(lambda: cpu(tok, mask), warmup, iters, False)
    torch.set_num_threads(prev)
    if gpu and torch.cuda.is_available():
        g = copy.deepcopy(model).cuda().eval()
        rep["gpu"], rep["gpu_name"] = {}, torch.cuda.get_device_name(0)
        with torch.inference_mode():
            for L in lengths:
                tok, mask = inputs(L, "cuda")
                rep["gpu"][L] = _timeit(lambda: g(tok, mask), warmup, iters, True)
            torch.cuda.reset_peak_memory_stats()
            g(*inputs(max(lengths), "cuda"))
            torch.cuda.synchronize()
            rep["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return rep


def fmt_student_efficiency(rep):
    lines = [f"params {rep['params']:,} | disk {rep['disk_mb']:.2f} MB | load {rep['load_ms']:.1f} ms",
             "FLOPs by length       : " + "  ".join(f"L={L}: {v / 1e6:.1f}M" for L, v in rep["flops"].items()),
             "CPU 1 thread, median ms: " + "  ".join(f"L={L}: {v['median_ms']:.2f}" for L, v in rep["cpu_1thread"].items())]
    if "gpu" in rep:
        lines.append(f"GPU ({rep['gpu_name']}) median ms: " + "  ".join(f"L={L}: {v['median_ms']:.2f}" for L, v in rep["gpu"].items())
                     + f" | peak mem {rep['gpu_peak_mem_mb']:.0f} MB")
    return "\n".join(lines)


# ------------------------------------------------------------------ saving
def save_student(name, key, all_runs, cmp, results_dir, extra=None):
    """Checkpoints (every condition x seed), test-set margins (for later paired analyses) and one results JSON."""
    results_dir = Path(results_dir)
    for cond, runs in all_runs.items():
        for seed, r in runs.items():
            p = results_dir / "checkpoints" / name / cond / f"seed{seed}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state_dict=r["model"].state_dict(), student=key, condition=cond, seed=seed, thr=r["thr"]), p)
        pp = results_dir / "student_preds" / name
        pp.mkdir(parents=True, exist_ok=True)
        np.savez(pp / f"{cond}.npz", seeds=np.array(list(runs)), thr=np.array([r["thr"] for r in runs.values()]),
                 margins=np.stack([r["test_margin"] for r in runs.values()]))
    conditions = {}
    for cond, runs in all_runs.items():
        conditions[cond] = dict(
            summary=cmp["summary"][cond], best_seed=best_seed_by_val(runs),
            per_seed={str(s): {k: v for k, v in r.items() if k not in ("model", "test_margin", "history")} for s, r in runs.items()})
    payload = dict(name=name, student=key, display=STUDENTS[key][0], conditions=conditions, paired_vs_base=cmp["paired"],
                   env=C.env_info())
    payload.update(extra or {})
    C.save_json(results_dir / f"{name}.json", payload)
    return payload
