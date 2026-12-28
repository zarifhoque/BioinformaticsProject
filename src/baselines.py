"""The five published baselines from README §3, as runnable heads.

Every model here is a **head**: it takes per-residue PLM embeddings `(B, L, D)`
and returns one binding logit per residue `(B, L)`. The encoder is frozen and
lives outside, which is what makes the comparison in §4 possible at all.

`sigmoid(logit)` is exactly the binding probability for the two-class heads
(TransBind, CLAPE): `sigmoid(z1 - z0) == softmax([z0, z1])[1]`, so collapsing to
one logit changes no ranking and no probability.

Fidelity, per README §3's instruction to state what was done per row
-------------------------------------------------------------------
TransBind     EXACT. Architecture read off the released `residue_level_model.pth`
              state dict (Zenodo 10215073), which loads with strict=True, and the
              published weights run. Only the pool type and activation placement
              were not recoverable from the tensor shapes; max pooling with
              conv -> BatchNorm -> ReLU is the only combination that yields a
              working model (the alternatives collapse to AUC 0.5), so the
              defaults below are pinned down rather than guessed.
bindEmbed21   EXACT as published: Conv(1024->128, k=5) -> ELU -> Dropout(0.7) ->
              Conv(128->3, k=5), per the paper's "AI/Deep learning architecture".
CLAPE         LAYER SIZES EXACT (1024 -> 1024 -> 128 -> 64 -> 2 over four 1D conv
              layers, BN + ReLU + dropout, softmax head, class-balanced focal
              loss + contrastive loss). Kernel sizes are NOT stated in the paper
              beyond "padding for different convolutional kernel sizes", so the
              kernel schedule here is a choice of ours.
PDNAPred      RECONSTRUCTION. The paper is not open access; only the abstract's
              "designed CNN-GRU network" and "focal loss" are confirmed. Channel
              counts, kernel sizes and GRU width are ours. Differences are ours,
              not the authors'.
PRIMED        NOT IMPLEMENTED. No architecture could be found to reproduce, and
              README §3 itself lists its head as "—". Instantiating it raises,
              rather than inventing a model and labelling it with someone's name.

Sources checked (PubMed):
  TransBind    Commun Biol 2025   10.1038/s42003-025-07534-w
  bindEmbed21  Sci Rep 2021       10.1038/s41598-021-03431-4
  CLAPE        Brief Bioinform    10.1093/bib/bbad488
  PDNAPred     Int J Biol Macromol 2024  10.1016/j.ijbiomac.2024.136147
               (NB: README §3 lists the venue as Anal. Biochem. 2025, which is wrong)
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "TransBindHead",
    "BindEmbed21Head",
    "ClapeHead",
    "PDNAPredHead",
    "PrimedHead",
    "BASELINES",
    "build",
    "focal_loss",
    "supervised_contrastive_loss",
]


# --------------------------------------------------------------------------
# TransBind — exact, from the released checkpoint
# --------------------------------------------------------------------------


class ConvBN(nn.Module):
    """Conv1d + BatchNorm1d, named to match the released state dict."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, activation: str = "relu"):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=True)
        self.bn = nn.BatchNorm1d(out_ch)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(self.conv(x))
        if self.activation == "relu":
            x = F.relu(x, inplace=True)
        elif self.activation == "none":
            pass
        else:
            raise ValueError(self.activation)
        return x


class InceptionBlock(nn.Module):
    """Four-branch Inception block over a sequence.

    Branch widths and kernel sizes are fixed by the released checkpoint:
    branch1 is 1x1; branch2 is 1x1 then k=3; branch3 is 1x1 then k=5; branch4 is
    a parameter-free pool then 1x1. The four branches each emit `out_ch`
    channels and are concatenated, so the block's output is `4 * out_ch`.
    """

    def __init__(self, in_ch: int, out_ch: int, pool: str = "max", activation: str = "relu"):
        super().__init__()
        self.branch1 = ConvBN(in_ch, out_ch, 1, activation)
        self.branch2 = nn.Sequential(ConvBN(in_ch, out_ch, 1, activation), ConvBN(out_ch, out_ch, 3, activation))
        self.branch3 = nn.Sequential(ConvBN(in_ch, out_ch, 1, activation), ConvBN(out_ch, out_ch, 5, activation))
        pooling: nn.Module
        if pool == "max":
            pooling = nn.MaxPool1d(3, stride=1, padding=1)
        elif pool == "avg":
            pooling = nn.AvgPool1d(3, stride=1, padding=1)
        else:
            raise ValueError(pool)
        # index 0 is the parameter-free pool, index 1 the projection: this is
        # what makes the released keys `branch4.1.conv.*` with no `branch4.0.*`
        self.branch4 = nn.Sequential(pooling, ConvBN(in_ch, out_ch, 1, activation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)


class TransBindHead(nn.Module):
    """TransBind's residue-level head. 871,092 parameters.

    Three Inception blocks (1024 -> 512 -> 256 -> 128 channels) then
    Linear 128 -> 32 -> 2, matching README §3 and the released state dict.

    `pool` and `activation` are the two details the checkpoint cannot reveal;
    the defaults are the ones that reproduce the paper's PDNA-41 numbers.
    """

    input_dim = 1024

    def __init__(self, in_dim: int = 1024, pool: str = "max", activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        self.inception_1 = InceptionBlock(in_dim, 128, pool, activation)
        self.inception_2 = InceptionBlock(512, 64, pool, activation)
        self.inception_3 = InceptionBlock(256, 32, pool, activation)
        self.linear_1 = nn.Linear(128, 32)
        self.linear_2 = nn.Linear(32, 2)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, L, D) -> (B, D, L) for Conv1d
        h = self.inception_3(self.inception_2(self.inception_1(h)))
        h = h.transpose(1, 2)  # back to (B, L, 128)
        h = F.relu(self.linear_1(self.dropout(h)))
        out = self.linear_2(h)  # (B, L, 2)
        return out[..., 1] - out[..., 0]


# --------------------------------------------------------------------------
# bindEmbed21 — exact, from the paper
# --------------------------------------------------------------------------


class BindEmbed21Head(nn.Module):
    """bindEmbed21DL: a deliberately shallow two-layer CNN on ProtT5.

    From the paper: "The first CNN layer consisted of 128 feature channels with
    a kernel (sliding window) size of k = 5 mapping the input of size L x 1024 to
    an output of L x 128. The second layer created the final predictions by
    applying a CNN with k = 5 and three feature channels". The two layers are
    "connected through an exponential linear unit (ELU) and a dropout layer, with
    a dropout rate of 70%".

    The paper predicts three ligand classes (metal ion / nucleic acid / small
    molecule). This project is DNA-only, so `n_outputs` defaults to 1; pass 3 and
    `binding_channel=1` to keep the published output shape.
    """

    input_dim = 1024

    def __init__(self, in_dim: int = 1024, channels: int = 128, kernel_size: int = 5,
                 dropout: float = 0.7, n_outputs: int = 1, binding_channel: int = 0):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size, padding=pad)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, n_outputs, kernel_size, padding=pad)
        self.binding_channel = binding_channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.dropout(F.elu(self.conv1(h)))
        out = self.conv2(h)  # (B, n_outputs, L)
        return out[:, self.binding_channel, :]


# --------------------------------------------------------------------------
# CLAPE — layer sizes exact, kernels ours
# --------------------------------------------------------------------------


class ClapeHead(nn.Module):
    """CLAPE-DB's backbone: four 1D conv layers on ProtBert embeddings.

    From the paper: "Our CLAPE-DB model consisted of four 1DCNN layers as the
    backbone model. The raw dimension was 1024, and the output dimension of the
    four layers were 1024, 128, 64 and 2, respectively", stride 1 throughout,
    ReLU, with dropout and batch normalisation, and padding chosen to preserve
    length. The loss is a class-balanced focal loss plus a contrastive loss (see
    `focal_loss` and `supervised_contrastive_loss` below).

    Kernel sizes are not published; `kernel_sizes` is our choice and is the main
    place this differs from the authors' model.

    Note the encoder: CLAPE uses **ProtBert**, not ProtT5 (README §3 is emphatic
    about this). Running it on ProtT5 features, as the comparison here does,
    holds the encoder constant across baselines and is therefore not a
    reproduction of CLAPE's published numbers.
    """

    input_dim = 1024

    def __init__(self, in_dim: int = 1024, dims: tuple[int, ...] = (1024, 128, 64, 2),
                 kernel_sizes: tuple[int, ...] = (3, 3, 3, 3), dropout: float = 0.2):
        super().__init__()
        if len(dims) != len(kernel_sizes):
            raise ValueError("dims and kernel_sizes must be the same length")
        layers: list[nn.Module] = []
        prev = in_dim
        for i, (out_ch, k) in enumerate(zip(dims, kernel_sizes)):
            last = i == len(dims) - 1
            layers.append(nn.Conv1d(prev, out_ch, k, stride=1, padding=k // 2))
            if not last:  # no BN/ReLU/dropout on the classification layer
                layers.append(nn.BatchNorm1d(out_ch))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))
            prev = out_ch
        self.backbone = nn.Sequential(*layers)
        self.n_classes = dims[-1]

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate representation, for the contrastive term."""
        h = x.transpose(1, 2)
        for layer in list(self.backbone)[:-1]:
            h = layer(h)
        return h.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x.transpose(1, 2)).transpose(1, 2)  # (B, L, 2)
        if self.n_classes == 2:
            return out[..., 1] - out[..., 0]
        return out.squeeze(-1)


# --------------------------------------------------------------------------
# PDNAPred — reconstruction
# --------------------------------------------------------------------------


class PDNAPredHead(nn.Module):
    """PDNAPred: a CNN-GRU head trained with focal loss.

    RECONSTRUCTION, not a reproduction. The paper (Int J Biol Macromol 2024) is
    not open access; the abstract confirms only "two pre-trained protein language
    models with a designed CNN-GRU network" and the use of focal loss for class
    imbalance. Everything numeric below — channel counts, kernel size, GRU width,
    layer count — is ours.

    The published model concatenates features from two PLMs; with a single
    feature source `in_dim` is just that encoder's width.
    """

    input_dim = 1024

    def __init__(self, in_dim: int = 1024, conv_channels: int = 128, kernel_size: int = 5,
                 gru_hidden: int = 64, gru_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, conv_channels, kernel_size, padding=pad),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size, padding=pad),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            conv_channels, gru_hidden, num_layers=gru_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * gru_hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.classifier(self.dropout(h)).squeeze(-1)


# --------------------------------------------------------------------------
# PRIMED — deliberately not implemented
# --------------------------------------------------------------------------


class PrimedHead(nn.Module):
    """PRIMED (Front. AI 2026) — no reproducible architecture found.

    README §3 lists PRIMED's head as "—", and a PubMed search returns no indexed
    paper describing it. Writing a plausible network and calling it PRIMED would
    put a guess of ours under someone else's name in a results table, so this
    raises instead. Supply the architecture and it can be added.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "PRIMED has no architecture recorded in README §3 (its head is '—') and none "
            "was found in PubMed. Rather than invent one and report it as a baseline, this "
            "model is left unimplemented. Cite the published numbers instead, and only if "
            "the split and metric match exactly (README §3)."
        )


# --------------------------------------------------------------------------
# Losses used by the published methods
# --------------------------------------------------------------------------


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, *, alpha: float = 0.25,
               gamma: float = 2.0, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Class-balanced focal loss (Lin et al.), as used by CLAPE and PDNAPred."""
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - p_t) ** gamma * bce
    if mask is not None:
        loss = loss * mask
        return loss.sum() / mask.sum().clamp(min=1)
    return loss.mean()


def supervised_contrastive_loss(embeddings: torch.Tensor, targets: torch.Tensor, *,
                                temperature: float = 0.1, mask: torch.Tensor | None = None,
                                max_samples: int = 2048) -> torch.Tensor:
    """Supervised contrastive loss over residue embeddings, CLAPE's second term.

    The paper gives "a contrastive loss function guided by binary classification
    loss" without the exact formulation, so this is the standard supervised
    contrastive objective. Residues are subsampled to `max_samples` because the
    similarity matrix is quadratic in the number of residues.
    """
    emb = embeddings.reshape(-1, embeddings.shape[-1])
    lab = targets.reshape(-1)
    if mask is not None:
        keep = mask.reshape(-1) > 0
        emb, lab = emb[keep], lab[keep]
    if emb.shape[0] > max_samples:
        idx = torch.randperm(emb.shape[0], device=emb.device)[:max_samples]
        emb, lab = emb[idx], lab[idx]
    if lab.unique().numel() < 2:
        return emb.sum() * 0.0  # nothing to contrast in this batch

    emb = F.normalize(emb, dim=1)
    sim = emb @ emb.T / temperature
    n = sim.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    sim = sim.masked_fill(eye, float("-inf"))

    positive = (lab[:, None] == lab[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    counts = positive.sum(1)
    valid = counts > 0
    if not valid.any():
        return emb.sum() * 0.0
    # `log_prob` is -inf on the diagonal; multiplying by a False mask would give
    # -inf * 0 = NaN, so select instead of multiply
    masked = torch.where(positive, log_prob, torch.zeros_like(log_prob))
    mean_log_prob = masked.sum(1)[valid] / counts[valid]
    return -mean_log_prob.mean()


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

BASELINES: dict[str, dict] = {
    "TransBind": {
        "cls": TransBindHead,
        "encoder": "ProtT5-XL",
        "fidelity": "exact (architecture from released checkpoint)",
        "venue": "Commun Biol 2025",
        "doi": "10.1038/s42003-025-07534-w",
        "pretrained": "data/raw/pdna/other/residue_level_model.pth",
        "loss": "cross-entropy",
    },
    "bindEmbed21": {
        "cls": BindEmbed21Head,
        "encoder": "ProtT5",
        "fidelity": "exact (architecture published)",
        "venue": "Sci Rep 2021",
        "doi": "10.1038/s41598-021-03431-4",
        "pretrained": None,
        "loss": "weighted cross-entropy",
    },
    "CLAPE": {
        "cls": ClapeHead,
        "encoder": "ProtBert (ProtT5 used here)",
        "fidelity": "layer sizes exact, kernel sizes ours",
        "venue": "Brief Bioinform 2023",
        "doi": "10.1093/bib/bbad488",
        "pretrained": None,
        "loss": "focal + contrastive",
    },
    "PDNAPred": {
        "cls": PDNAPredHead,
        "encoder": "ProtT5/ESM",
        "fidelity": "reconstruction from the abstract",
        "venue": "Int J Biol Macromol 2024",
        "doi": "10.1016/j.ijbiomac.2024.136147",
        "pretrained": None,
        "loss": "focal",
    },
    "PRIMED": {
        "cls": PrimedHead,
        "encoder": "pre-trained PLMs",
        "fidelity": "NOT IMPLEMENTED — no architecture found",
        "venue": "Front. AI 2026",
        "doi": None,
        "pretrained": None,
        "loss": None,
    },
}


def build(name: str, **kwargs) -> nn.Module:
    """Instantiate a baseline by its name in `BASELINES`."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choose from {list(BASELINES)}")
    return BASELINES[name]["cls"](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
