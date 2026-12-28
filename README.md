# Distilling Protein Language Model Knowledge for DNA-Binding Residue Prediction

How much of a protein language model's contribution to residue-level DNA-binding
prediction survives in a student that runs no language model at inference?

**Status:** preliminary study complete (see `EXPERIMENTS.md`) where we ran a bunch of experiments by claude code not present here. Visit the bottom of the section for a list of confusing jargon.

---

## 1. Problem Statement

Current sequence-based DNA-binding residue predictors share one design: a large
frozen protein language model (PLM) turns each residue into a vector, and a small
trained head classifies each vector. The head is typically under 1M parameters;
the encoder is 10^8–10^9. On a consumer GPU the encoder accounts for ~99% of
inference time. We ask how much of that encoder's contribution is recoverable by
a model that never runs one.

---

## 2. Datasets

### 2.1 The PDNA benchmark family

All are sets of protein chains solved in complex with DNA, with per-residue
binding labels derived from atomic distance, redundancy-reduced at 30–40%
sequence identity. The numbers basically denote how many data points are in each dataset. 

| Dataset | Chains | Binding | Non-binding | % pos | Typical role |
|---|---|---|---|---|---|
| **PDNA-543** | 543 | 9,549 | 134,995 | 6.6% | training |
| **PDNA-41**  | 41  | 734   | 14,021  | 5.0% | independent test (pairs with 543) |
| ***PDNA-316***<-- | 316 | 5,609 | 67,109  | 7.7% | training (older protocol) |
| PDNA-224<-- | 224 | —     | —       | —    | training (older protocol) |
| PDNA-335 | 335 | 6,461 | 71,320  | 8.3% | alternative split |
| PDNA-52  | 52  | 973   | 16,225  | 5.7% | alternative test |

**Canonical pairings.** PDNA-543 → PDNA-41 is the modern pairing and what
TransBind, PDNAPred and ULDNA report on. PDNA-316 and PDNA-224 come from an older
protocol and are usually evaluated by cross-validation rather than a held-out set.
Do not mix protocols in one table without saying so.

**Selected for this project:**
1. **PDNA-543 / PDNA-41** — primary. Train/val from 543, test on 41.
2. **PDNA-316** — secondary, cross-validation. Confirms results are not an
   artifact of one split.
3. **DNA-129 / RNA-117** — transfer check. Already in the TransBind release.

### 2.2 Known problem with the benchmark (Claimed by Claude Code)

The published <30% identity guarantee does not hold under local alignment.
MMseqs2 exhaustive Smith-Waterman finds 3 PDNA-41 chains with >30%-identity
homologs in PDNA-543: 

| Test chain | Homolog | Identity | Coverage |
|---|---|---|---|
| 4WUH_B | 1ZG5_E (train) | 49% over 57 aa | ~84% |
| 4XVI_A | 1TAU_A (val)   | 33% over 497 aa | — |
| 4X0P_D | 1TAU_A (val)   | 31% over 525 aa | — |

**Always report both the full 41-protein test set (for comparability with
published numbers) and the clean 38-protein subset.** In the preliminary study
the maximum change in any model's MCC was 0.015. Basically, there is a data leakage issue. Look up induvidual papers for more detail. 

### 2.3 Distillation corpus

UniProt reviewed entries with GO:0003677 (DNA binding), length 50–1000.
Filtered against test *and* validation by MMseqs2 exhaustive search, then
clustered at 50% identity / 80% coverage.

Last build: 38,664 → 35,406 after homology filter → 9,705 cluster
representatives, 3.96M residues, median length 355.

In short, there is a shortage of labelled data. Thereforce, we may additionally need to label more data to solve this problem.


### 2.4 Sources

| What | Where | Note |
|---|---|---|
| PDNA-* raw + ProtT5 features | Zenodo record `10215073` | 2.3 GB; MD5-verify, downloads have truncated silently |
| UniProt corpus | REST API, `reviewed:true AND go:0003677 AND length:[50 TO 1000]` | pin the release (e.g. 2026_04) |
| AAindex | GenomeNet `aaindex1` | parse, never hardcode the scales |
| ProtT5-XL | HF `Rostlab/prot_t5_xl_half_uniref50-enc` | pin the commit |
| ESM-2 8M/35M | HF `facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t12_35M_UR50D` | pin the commit |

**Download them from here**, with `src/download.py` — it fetches every row of the
table above, so you do not need to visit Zenodo, UniProt, GenomeNet or the HF hub
by hand:

```bash
pip install requests huggingface_hub   # the only two deps download.py needs
python -m src.download --list          # show every source, no network traffic
python -m src.download --all           # everything (~5.3 GB: 2.1 data + 2.5 encoders)
```

Everything lands under `data/` (override with `--data-dir` or `$PROJECT_DATA_DIR`):

```
data/raw/pdna/pdna543/   sequences.fasta  labels.pkl.gz  labels.txt  features.pkl.gz
data/raw/pdna/pdna41/    same four files
data/raw/pdna/pdna316/   same four files
data/raw/pdna/other/     the rest of the record (PDNA-224, pdb_*, TransBind checkpoints)
data/raw/uniprot/        distillation corpus FASTA (gzipped)
data/raw/aaindex/        aaindex1 flat file
data/encoders/<name>/    one directory per PLM checkpoint
data/download_manifest.json   what was fetched, when, which commit — pin from this
```

The record ships everything in one flat namespace under inconsistent names
(`PDNA_TEST_sequence.txt` vs `pdna316_seq.txt`; `.gz` files that are really
pickles), so the three datasets §2.1 selects are sorted into a folder each with
uniform filenames. The sort is idempotent and deletes nothing — rerunning
`--only zenodo` verifies files in place rather than re-fetching them.

**Format differences that survive the rename**, and that any loader has to handle:

- `labels.pkl.gz` is a list of per-residue labels in FASTA order with no chain ids
  of its own, so alignment is by index. PDNA-543 and PDNA-41 store a plain
  character list; **PDNA-316 stores the same thing comma-separated** with a
  trailing comma and newline.
- `features.pkl.gz` is `{'ProtBert_features': [...]}` — the key is a misnomer, the
  contents are ProtT5-XL (§7). One `float32` array per chain, shape `(1, L, 1024)`
  with `L` the chain's **exact** length: unpadded, and with no extra row for a
  special token, consistent with the release being embedded without `</s>`.

**Choosing which embedding to download.** The encoders are the bulk of the
download and you rarely want all three at once, so pick them by name:

| `--embeddings` | Repo | Size | When you need it |
|---|---|---|---|
| `prott5` | `Rostlab/prot_t5_xl_half_uniref50-enc` | ~2.4 GB | teacher reproduction, embedding the distillation corpus |
| `esm2-8m` | `facebook/esm2_t6_8M_UR50D` | ~30 MB | the decisive baseline (§3) |
| `esm2-35m` | `facebook/esm2_t12_35M_UR50D` | ~150 MB | larger ESM-2 baseline |
| `all` / `none` | — | — | every encoder / skip them entirely |

```bash
python -m src.download --embeddings esm2-8m             # one encoder, nothing else
python -m src.download --embeddings esm2-8m esm2-35m    # both ESM-2 sizes
python -m src.download --all --embeddings none          # datasets only, no encoders
python -m src.download --only zenodo uniprot aaindex    # same thing, said differently
```

Note that the released Zenodo features are already ProtT5-XL, so you only need
`prott5` to embed *new* sequences (the distillation corpus) — training a head on
PDNA-543 does not require it. Students need no encoder at all.

Other flags: `--only {zenodo,uniprot,aaindex,embeddings}` to select components,
`--dry-run` to list what would be fetched with live file sizes, `--force` to
re-download, `--data-dir` for the destination.

The script handles the §7 gotchas: every Zenodo file is MD5-verified against the
checksum the Zenodo API reports and written via a `.part` file, so a silent
truncation can never masquerade as a complete download; re-running skips anything
already present and verified, and repairs anything whose hash no longer matches.
Encoder snapshots are restricted to `*.safetensors`, and the resolved commit of
each is written to `data/download_manifest.json`. **`Rostlab/prot_t5_xl_half_uniref50-enc`
publishes no safetensors at all** — only `pytorch_model.bin`, which transformers 5.x
refuses under torch ≥ 2.5 — so for that one the script fetches the `.bin`, reads it
with `torch.load(weights_only=True)` (tensor data only, the pickle is never
executed), clones the tensor T5 ties between `shared` and `encoder.embed_tokens`,
writes `model.safetensors` and deletes the `.bin`. An encoder that ends up with no
usable weights is now a hard error rather than a warning. **Pin from the manifest, not
from memory.** The UniProt release (e.g. 2026_04) is read off the response header
and recorded there too.

See §7 for the gotchas that cost time last run.

---

## 3. Baselines

Every sequence-based method below is a small trained head on a frozen PLM.
**The PLM differs between them** — do not write "they all use ProtT5".

| Method | Encoder | Head | Venue | Role here |
|---|---|---|---|---|
| **TransBind** | ProtT5-XL | 3 Inception blocks → Linear 128→32→2 | Commun. Biol. 2025 | teacher |
| **bindEmbed21** | ProtT5 | small CNN | Sci. Rep. 2021 | multi-ligand reference |
| **CLAPE** | **ProtBert** | CNN + contrastive | 2023 | baseline |
| **PDNAPred** | PLM (ProtT5/ESM) | CNN-GRU + focal loss | Int J Biol Macromol 2024 | baseline |
| **PRIMED** | pre-trained PLMs | — | Front. AI 2026 | baseline |
| **ULDNA** | ESM-2 + ProtTrans + ESM-MSA | LSTM-attention | Brief. Bioinform. 2024 | strong recent baseline |
| **EquiPNAS** | ESM-2 + structure | equivariant GNN | 2024 | structure-based upper bound |
| **ESM-2 8M / 35M + head** | ESM-2 | our head | — | **the decisive comparison** |
| all-negative | — | — | — | floor (MCC 0, AUPR = prevalence) |

**On the ESM-2 baselines.** These are not a test of whether distillation
works — condition 1 (labels only) is that test. They are a competing route
to the same deployment goal, and the paper must show the student sits on a
better point of the accuracy/cost frontier: currently equal MCC at 19x fewer
parameters and 14x lower CPU latency. What they do threaten is the claim
that a billion-parameter teacher was necessary. The sharper control for that
is distilling from ESM-2 8M itself; run it.

**On reproducing the published baselines.** Most do not ship runnable
checkpoints in a uniform format. Budget for: re-implementing from the paper
(slow, and differences are yours not theirs), or citing published numbers
(fast, but only valid if the split and metric match exactly). State which you did
per row. Published numbers on PDNA-41 are comparable; cross-validation numbers
on PDNA-316 are not comparable to held-out numbers.

---

## 4. Efficiency measurements

This is the axis the paper is actually about, so measure it properly. Parameter
count alone is not an efficiency claim.

### 4.1 What to record for every model

| Metric | Unit | Why it matters | Gotcha |
|---|---|---|---|
| **Params (task head)** | count | what you trained | exclude auxiliary heads dropped at inference |
| **Params (total at inference)** | count | what you must ship | includes the frozen encoder |
| **FLOPs / MACs** | per residue, and per protein at L | hardware-independent cost | **attention is O(L²)** — one number is wrong, see §4.2 |
| **CPU latency** | ms/protein, batch 1, 1 thread | the deployment story | state threads; PyTorch emulates fp16 matmul on CPU, so fp32 only |
| **GPU latency** | ms/protein | honest comparison | report alongside CPU or a reviewer will say you hid it |
| **Throughput** | proteins/s, residues/s | genome-scale feasibility | at a realistic batch size, not batch 1 |
| **Peak memory** | MB RSS (CPU), MB VRAM (GPU) | what actually blocks deployment | measure at the longest test protein, not the median |
| **Disk size** | MB | distribution cost | fp32 and int8 |
| **Load time** | s | one-off use | ProtT5 load dominates for single queries |
| **Energy** | J/protein | the real cost at scale | optional; NVML on GPU, RAPL on Intel CPU |

### 4.2 Important things to consider

**1. FLOPs depend on length, non-linearly.** A dilated CNN is O(L); a single
attention layer is O(L²·d) for the score matrix plus O(L·d²) for projections. At
L=100 attention looks free; at L=1000 it dominates. **Report FLOPs at a fixed
reference length (we use L=355, the corpus median) and give the curve over
L ∈ {100, 300, 500, 1000}.** Never quote a single FLOP number without its length.

**2. CPU-to-CPU and CPU-to-GPU ratios differ by ~50×.** In the preliminary study
the teacher was 10,653 ms/protein on CPU and ~193 ms/protein on GPU. Against a
10.2 ms student that is 1,044× or 19×. Both are honest; they answer different
questions. **Always label which comparison a speedup figure is.**

**3. Parameters are not latency.** A 276k dilated CNN ran at 4.3 ms while a 409k
CNN+attention ran at 10.2 ms — 1.5× the params, 2.4× the time, because attention
adds an O(L²) term. Report both axes separately; do not use params as a proxy.

### 4.3 The deliverable plot

Accuracy (MCC and AUPR, separately) against:
- parameters at inference, log x-axis
- CPU latency ms/protein, log x-axis
- FLOPs at L=355, log x-axis

with the teacher, the ESM-2 baselines, every student, and the all-negative floor
on the same axes. The Pareto frontier is the result.

### 4.4 Protocol

```python
from src.efficiency import efficiency_report
df = efficiency_report(models, lengths=[100, 355, 500, 1000], device="cpu", threads=1)
```

Fix before measuring: `torch.set_num_threads(1)`, 10 warmup iterations, 50 timed
iterations, report median and p95 (not mean — the tail is what users feel), and
pin the CPU governor if you can. Record machine spec in the results file.

---

## 5. Candidate student models

All in `src/models.py`. Common interface, so the comparison harness is uniform.

**Sequence-only** (no PLM at inference — the actual students):

| Model | ~Params | Context | Notes |
|---|---|---|---|
| `DilatedCNN` | 276k | 127 residues (dilations 1–32) | fastest; O(L) |
| `CNNAttn` | 409k | whole sequence | primary student; conv + 1 attention layer |
| `SeparableCNN` | ~90k | 127 residues | depthwise-separable, param-efficient variant |
| `SEDilatedCNN` | ~300k | 127 residues | squeeze-excitation channel gating |
| `BiLSTMStudent` | ~600k | unbounded in theory | sequential, slow on CPU |
| `TinyTransformer` | ~850k | whole sequence | 4 layers, d=128 |

**On PLM embeddings** (references and the teacher reproduction):

| Model | ~Params | Notes |
|---|---|---|
| `LinearProbe` | 2,050 | **reaches 93% of teacher MCC** — the strongest single finding so far |
| `MLPHead` | 132k | matches the 868k Inception head within CI |
| `TransBindHead` | 868k | teacher reproduction |
| `PLMWrapper` | encoder + head | frozen ESM-2 8M/35M + any head above |

---

## 6. Repo layout

```
.
├── README.md                  this file
├── EXPERIMENTS.md             everything run, in order, with outcomes
├── requirements.txt
├── src/
│   ├── config.py              paths, dataset registry, constants
│   ├── download.py            fetch Zenodo + UniProt + AAindex + chosen encoders
│   ├── datasets.py            parsing, splits, torch Datasets
│   ├── featurize.py           vocab + AAindex scales
│   ├── models.py              every candidate, one interface
│   ├── efficiency.py          params / FLOPs / latency / memory harness
│   ├── metrics.py             MCC, AUPR, threshold tuning, bootstrap CIs
│   └── baselines.py           the §3 published baselines, as heads
├── notebooks/
│   ├── 00_sanity_check.ipynb  the 3 datasets load and count right; the 3 encoders run
│   ├── 01_data_setup.ipynb    download, parse, verify counts, build splits
│   ├── 02_baselines_pdna41.ipynb   the §3 baselines evaluated on PDNA-41
│   ├── 02_model_comparison.ipynb   all models, all efficiency axes
│   └── 03_distillation.ipynb  the knowledge distillation experiment
├── scripts/                   long-running jobs (corpus embed, sweeps)
├── data/                      gitignored; see data/README.md
└── results/                   CSVs and figures, committed
```

---

## 7. Setup

```bash
git clone <repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download --all          # needs network; Zenodo is slow
python -m src.datasets --verify       # checks counts against §2.1
```

If you do not need the 2.3 GB ProtT5 encoder yet, start with
`python -m src.download --all --embeddings esm2-8m` — see §2.4 for the full list
of encoders and how to select them.

**Gotchas that cost time in the preliminary run — all handled in `download.py`:**

- Zenodo downloads truncated silently twice. Every file is MD5-verified.
- The Zenodo file named `*_protbert.pkl` actually contains **ProtT5-XL-UniRef50**
  features. The filename is a leftover from the original notebook.
- The released features were computed **without the `</s>` EOS token**. Adding it
  drops cosine similarity to the released features to 0.94 and teacher MCC to
  0.405. Embed without EOS everywhere, including the distillation corpus.
- `transformers` 5.x refuses `pytorch_model.bin` under torch ≥2.5 (CVE-2025-32434);
  use the safetensors conversion. The HF tokenizer conversion also fails in 5.x,
  so tokenization is a fixed lookup built from `spiece.model`.
- 8.37 GB of fp16 embeddings for ~10k proteins. Check disk before starting.

---

## 8. Reproducibility rules

1. **PDNA-41 is opened once.** All development on validation. The split file
   `splits.json` is committed with its sha256.
2. Five seeds minimum, report mean ± std, plus bootstrap CI over proteins
   (residues within a protein are correlated — seed SD understates uncertainty).
3. **Never report plain accuracy as a headline.** PDNA-41 is 5.0% positive, so
   all-negative scores 95.0% — above some published accuracies. Use MCC and AUPR.
4. Decision thresholds are tuned on validation only, never on test. Record whether
   the tuned threshold hit a grid boundary; the preliminary students did, which
   means they are badly calibrated and must not be used at 0.5.
5. Pin every checkpoint by commit hash. Log package versions per run.

## 9. Confusing Jargon

1. UniProt - this is some sort of a database for this task. 