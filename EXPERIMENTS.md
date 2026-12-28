# Experiment log

These are some experiments claude ran on its own. Look into it for help. 

Everything run, in order. Preliminary study (Nov–Dec 2026) followed by the formal
restart. Each entry: what was run, what came out, what it means.

Legend: ✅ done · ⚠️ done but caveated · ❌ negative result · ⏳ open

---

## Preliminary study

Run on an RTX 4060 (8 GB). Code in a separate working tree, not this repo.
Results below are carried forward as the baseline to beat and the design
constraints to respect.

### P1 — Data preparation ✅

- Parsed PDNA-543 and PDNA-41; counts match published benchmarks exactly
  (543 / 9,549 / 134,995 and 41 / 734 / 14,021)
- Split frozen at seed 0: train 477 / val 53 / test 41;
  `splits.json` sha256[:16] = `ad753fa152737ed3`
- 13 training proteins over 1000 aa dropped; all 4 such test proteins kept so the
  test set stays the published one
- No exact overlap between train and test by sequence, chain ID, PDB entry or substring
- ⚠️ Zenodo downloads truncated silently twice → all files now MD5-verified

### P2 — Teacher reproduction (gate: PASS) ✅

- Released TransBind weights + released features: MCC **0.423** (95% CI 0.341–0.511),
  sensitivity 0.422, specificity 0.976, AUROC 0.884, AUPR 0.407
- Published paper reports ≈0.44 MCC / 0.41 sensitivity / 0.86 AUROC
- Own fp16 ProtT5 reproduces this to four digits; cosine 1.000 to released features
- **ProtT5 is ~99% of GPU inference time** (7.9 s vs 0.08 s head, over all of PDNA-41)

Findings about the released model that differ from the paper's description:

- The released head has **no self-attention layer and no dense-128 layer**. It is
  3 Inception blocks (1024→512→256→128) → Linear 128→32→2, 868,386 params.
  The paper's Figure 1b "self-attention" is ProtT5's own.
- **The head sees one residue at a time.** Each residue is a length-1 sequence, so
  k=3 and k=5 filters use only their centre tap. All context comes from ProtT5.
- Released features were computed **without the EOS token** (with EOS: cosine 0.94,
  teacher MCC falls to 0.405)
- The Zenodo "ProtBert" features are actually ProtT5-XL-UniRef50 fp32
- Quirks kept because the released weights depend on them: MaxPool2d on a 3-D
  tensor pools over feature channels; ReLU on final logits; argmax = p≥0.5 in
  every run observed

### P3 — Label-only baselines ✅ (validation, 5 seeds)

| model | params incl. PLM | AUPR | MCC@tuned |
|---|---|---|---|
| dilated CNN | 276k | 0.243 ± 0.006 | 0.249 ± 0.005 |
| CNN + attention | 409k | 0.270 ± 0.009 | 0.280 ± 0.005 |
| frozen ESM-2 8M | 7.9M | 0.391 ± 0.006 | 0.370 ± 0.008 |
| frozen ESM-2 35M | 33.8M | 0.449 ± 0.005 | 0.414 ± 0.005 |

- **Class weighting is a threshold shift, not a better model.** AUPR, AUROC and
  MCC@tuned barely move. At p=0.5 weighted models over-call (sens 0.65–0.72) and
  unweighted under-call (sens 0.04–0.22).
- Everything overfits by epoch 2–6; training loss still falling while val AUPR peaks
- Padding-invariance unit test passes (≤1e-5 alone vs in a padded batch)
- ⚠️ **No LR or regularization sweep was run on the label-only baseline.** This is
  the main threat to the distillation gain below.

### P4 — Distillation corpus ✅

- UniProt 2026_04, `reviewed AND GO:0003677 AND length 50–1000` → 38,664 entries
- MMseqs2 exhaustive Smith-Waterman, no prefilter:
  - 510 removed for PDNA-41 homology (29 of 41 test chains have a UniProt homolog)
  - 2,783 removed for **validation** homology (extra filter, not in the original brief:
    the teacher was trained on those proteins, so its soft labels on their homologs
    would leak validation labels into model selection)
  - 3,258 removed in total
- Clustered at 50% identity / 80% coverage → **9,705 representatives**,
  3.96M residues, median length 355
- Embedding 10,182 proteins / 4.07M residues: 24.1 min on the 4060, 8.37 GB on disk
- **The teacher is very sharp**: at T=1, 97.7% of corpus residues have p<0.1 or
  p>0.9, so KL at T=1 ≈ training on hard labels. At T=4, 15.5% land in [0.1, 0.9].
- Teacher predicts 4.4% of corpus residues binding vs 7.2% true rate on train
  (distribution shift between PDB-derived and SwissProt proteins)
- Teacher scores MCC 0.943 on its own training proteins (memorized)
- ⚠️ **Resolved P1's open question:** 3 test chains *do* have >30%-identity homologs
  in PDNA-543 under local alignment (see README §2.2)

### P5 — Distillation ⚠️ (validation, 5 seeds)

**v1 was flawed and is superseded.** Batches of 12 corpus + 4 training proteins with
CE averaged over labelled residues only meant the 477 labelled proteins were seen
~7× per epoch with as much loss mass as the whole corpus. The student memorized
them: conditions 2 and 3 fell *below* labels-only, best epoch ≈ 1, CE fell
0.61→0.13 while val AUPR peaked at epoch 0. Design error, not evidence about labels.

**v2 (current):** every protein sampled once per epoch, batches of 16, loss averaged
per residue over all residues, CE added only where a label exists.

| condition | T | AUPR | MCC@tuned | best epoch |
|---|---|---|---|---|
| 1 labels only | – | 0.270 ± 0.009 | 0.280 ± 0.005 | 5.8 |
| 2 labels + logits | 4 | 0.362 ± 0.008 | 0.349 ± 0.009 | 13.4 |
| 3 + embedding MSE | 2 | 0.344 ± 0.009 | 0.325 ± 0.018 | 8.6 |
| 4 logits + emb, no labels | 4 | 0.363 ± 0.005 | 0.344 ± 0.005 | 13.0 |

- ✅ **Distillation clearly helps**: +0.09 AUPR, +0.07 MCC over labels-only;
  closes ~75% of the AUPR gap to ESM-2 8M and ~50% to ESM-2 35M
- ⚠️ Conditions 2 and 4 are indistinguishable. **This is not evidence that labels
  are useless** — at α=1 labelled residues are only ~3% of the loss mass, so one
  point was tested, not the claim.
- ❌ **The embedding-MSE term does not help and may hurt** (c3 < c2 by 0.018, ~2 SD).
  Confounded by T=2 vs T=4; at seed 0, c3 scored 0.352 at T=2 and 0.348 at T=4,
  inside seed noise — so T selection from one seed is itself noisy.
- ⚠️ Several T=4 runs peaked at epoch 17–19 of a 20-epoch cap; possibly undertrained
  by ~0.01

### P6 — Test set ✅ (PDNA-41, opened once)

| model | params | CPU ms | test MCC | test AUPR |
|---|---|---|---|---|
| TransBind teacher | 1,209,010,210 | 10,653 | 0.423 | 0.407 |
| frozen ESM-2 35M | 33,834,899 | 431 | 0.354 ± 0.008 | 0.373 ± 0.007 |
| frozen ESM-2 8M | 7,913,019 | 142 | 0.313 ± 0.013 | 0.324 ± 0.008 |
| **distilled c4** | **408,578** | **10.2** | **0.307 ± 0.013** | **0.308 ± 0.005** |
| distilled c2 | 408,578 | 10.2 | 0.270 ± 0.016 | 0.287 ± 0.013 |
| distilled c3 | 408,578 | 10.2 | 0.261 ± 0.013 | 0.274 ± 0.020 |
| CNN+attn, labels only | 408,578 | 10.6 | 0.210 ± 0.021 | 0.201 ± 0.006 |
| dilated CNN, labels only | 276,098 | 4.3 | 0.175 ± 0.013 | 0.164 ± 0.005 |
| all-negative | 0 | — | 0.000 (acc 0.950) | 0.050 |

**Headline: 73% of teacher MCC at 1,044× lower CPU latency and 2,959× fewer
parameters, with no PLM at inference.** Closes 46% of the labels-only→teacher gap
in MCC, 52% in AUPR measured above the random floor.

- ⚠️ "Matches ESM-2 8M" is true on MCC (z = 0.33) but not quite on AUPR
  (0.308 vs 0.324, z = 1.70)
- ⚠️ The 1,044× is **CPU-to-CPU**. Teacher on GPU is ~193 ms/protein, so
  student-CPU vs teacher-GPU is 19×. Report both.
- ⚠️ c4 > c2 on test at z ≈ 1.8 — suggestive, not decisive
- ❌ **Validation did not predict the c2-vs-c4 ordering** (val said equal). With 53
  val proteins and correlated residues, effective n is far below what seed SDs imply.
- ⚠️ **Calibration is broken**: tuned threshold hit the grid floor (0.02) in 4/5
  seeds for c4. Oracle 0.313 vs achieved 0.307, so the cost is small, but these
  students must not be used at p=0.5.
- Homology-clean 38-protein subset: max ΔMCC 0.015, conclusions unchanged
- All models lose AUPR from val to test roughly uniformly (PDNA-41 is 5.0% positive
  vs 7.2% on the train split)
- ProtT5 CPU latency measured in fp32 by necessity: PyTorch emulates fp16 matmul on
  CPU (131 s vs 5.9 s for one 231-aa protein), so an fp16 number would time the emulation

### P7 — PCA / intrinsic dimensionality ❌ (validation only)

Hypothesis tested: the binding signal occupies far fewer than 1024 dimensions, so
a reduced MSE target would transfer better. **Falsified, four independent ways.**

- **7a — no rogue dimension.** PC1 = 2.05% standardized (1.81% raw). Top-5:
  2.05 / 1.38 / 1.27 / 1.03 / 0.98%. Spectrum is flat: **573 PCs for 90% of
  variance**, 727 for 95%, 921 for 99%. Reported PLM anisotropy looks like a
  per-dimension scale/offset effect — even the raw spectrum here is flat.
- **7b — no knee.** MLP val AUPR by k: 4→0.248, 8→0.357, 16→0.419, 32→0.435,
  64→0.490, 128→0.501, 256→0.514, 512→0.524, 1024→0.532 ± 0.001. As a fraction of
  full: k=32 is 82%, k=64 92%, k=256 97%, k=512 98%. By the stated criterion
  (within 1 SD of k=1024) **the answer is k=1024**.
- The linear probe never beats the MLP at any k but reaches 94% of it at k=1024 and
  93% at k=64 — the task is mostly, not entirely, linearly decodable; the
  non-linear head buys ~6%.
- **7c — top directions carry no task signal.** Dropping top 1 PC: +0.000.
  Top 2: −0.000. Top 5: −0.008 (~1.9 SD). Small because nothing dominates.
- **7d — negative.** γ=0.1 → 0.3427, γ=1 → 0.3410, both well below condition 2's
  0.362. γ=10 crashed at epoch 5 on a host-RAM allocation failure while tracking
  worse. A PCA-truncated MSE target does not beat the no-MSE control.
  (k*=256 came from a relaxed ≥95% criterion, a documented deviation, since no knee exists.)

**Interpretation.** The embedding geometry is not the bottleneck. The full-1024 MLP
reaches 0.532 val AUPR against 0.363 for the distilled student — the gap is the
student's inability to reconstruct a *distributed, non-compressible* representation
from sequence alone. That is the mechanism behind the plateau, not a failed experiment.

⚠️ Probe AUPRs (0.42–0.53) are **not** comparable to the P6 test table: different
set, no sequence context, and seed SDs understate uncertainty.

### P8 — Side experiment: is the PLM enough? ✅

Question: how much of TransBind's accuracy comes from its head architecture?

| head after ProtT5 | params | test MCC | test AUPR | AUROC |
|---|---|---|---|---|
| Linear(1024, 2) | **2,050** | 0.392 ± 0.007 | 0.401 ± 0.003 | 0.908 |
| MLP 1024→128→2 | 131,714 | 0.398 ± 0.012 | 0.420 ± 0.009 | 0.909 |
| MLP, teacher widths | 695,074 | 0.395 ± 0.005 | 0.420 ± 0.004 | 0.905 |
| TransBind head, retrained | 868,386 | 0.390 ± 0.016 | 0.415 ± 0.004 | 0.908 |
| TransBind head, no logit ReLU | 868,386 | 0.396 ± 0.007 | 0.415 ± 0.002 | 0.908 |
| released TransBind head | 868,386 | 0.423 | 0.407 | 0.884 |

- ✅ **The head architecture does not matter.** Paired bootstrap over proteins,
  plain 1-hidden-layer MLP vs retrained Inception head: ΔMCC +0.008
  (CI −0.006, +0.021), ΔAUPR +0.005 (CI −0.007, +0.016). 131k plain parameters
  match 868k of Inception machinery.
- ✅ **A bare linear layer gets 93% of teacher MCC with 2,050 parameters.** It loses
  to the retrained head only on AUPR (Δ = −0.013, CI −0.029, +0.004).
- ⚠️ Nothing is resolved against the *published* head: its own CI (0.341–0.511)
  contains every arm.
- The published head keeps the best MCC even at the oracle threshold (0.424 vs our
  0.406–0.409) while having the **worst AUROC** (0.884 vs 0.905–0.909) — better at
  the decision boundary, worse at ranking. Uncontrolled difference: it was trained
  on all 543 proteins, including our 53 validation proteins.
- Evaluation path verified: own ProtT5 features match released at cosine 1.00000 on
  all 41 proteins; released head reproduces the P6 teacher row exactly (0.4225 / 0.4069)
- Large heads peak at epoch 0–2 then overfit: 114k training residues cannot support
  868k parameters

---

## Open from the preliminary study

| ⏳ | Item | Why it matters |
|---|---|---|
| 1 | **α sweep** (α ∈ {1, 10, 30}) never run | The only thing that settles whether labels help. "Labels add nothing" is currently unsupported. |
| 2 | **Label-only baseline never tuned** (no LR/regularization sweep) | Part of the +0.09 distillation gain may be measured against a weak baseline. **Biggest threat to the headline.** |
| 3 | Student calibration unaddressed | Threshold hits the grid floor; Platt or temperature scaling on validation would fix it cheaply |
| 4 | Phase 7d γ=10 and the 5-seed stage incomplete | Re-run with PAR=1 |

---

## Formal restart (this repo)

### R0 — Scaffold ✅
- Repo structure, README, this log, src modules, three notebooks

### R1 — Data ⏳
- [ ] Download PDNA-543/41/316/224 with MD5 verification
- [ ] Verify counts against README §2.1
- [ ] Rebuild splits from the committed `splits.json` and confirm the sha256
- [ ] Rebuild the homology report (full 41 and clean 38 subsets)

### R2 — Baselines ⏳
- [ ] Decide per baseline: re-implement vs cite published numbers; record which
- [ ] Label-only baselines **with a proper hyperparameter sweep** (closes open item 2)
- [ ] ESM-2 8M / 35M + head

### R3 — Efficiency harness ⏳
- [ ] Params, FLOPs at L ∈ {100, 355, 500, 1000}, CPU/GPU latency, peak memory,
      disk size, load time, for every model
- [ ] Pareto plots (README §4.3)

### R4 — Distillation ⏳
- [ ] Reproduce P5 v2 in the clean codebase
- [ ] **α sweep** (closes open item 1)
- [ ] Relational / geometric loss instead of pointwise MSE (EmbedDistill-style),
      motivated by P7's negative result
- [ ] Calibration (closes open item 3)
