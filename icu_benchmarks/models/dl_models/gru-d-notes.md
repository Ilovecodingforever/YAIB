# GRU-D implementation diagnostics — December 8, 2026

## Purpose

These short runs were **implementation diagnostics**, not a search for a new GRU-D architecture or a basis for selecting a baseline using test-set performance. The research goal is to compare established EHR prediction models under measurement-frequency shift. We plan to use a documented external GRU-D implementation as a reference and limit YAIB changes to necessary integration and verified engineering optimizations.

## Setup

- **Task:** mortality24; mixed-frequency HiRID training/validation, held-out 15-minute HiRID testing.
- **Runs:** one fold, two training epochs; hidden dimension 54, three recurrent layers, dropout approximately 0.1751, batch size 64, fixed selected optimizer settings.
- **Controls:** the archived `train_config.gin` files are byte-identical across all five runs, as are the patient split manifests. Changes in initialization were made in Python code rather than Gin.
- **Files:** `icu_benchmarks/models/dl_models/grud.py`; original author's code: <https://github.com/PeterChe1990/GRU-D>; PyTorch reference: <https://github.com/fteufel/PyTorch-GRU-D>.

## Sources: paper and three implementations

**The paper is the methodological reference; the GitHub repositories are different implementations of it.** The versions below should not be treated as interchangeable or as proven exact reproductions of one another.

| Source | Role and provenance | What it provides | Important qualification |
|---|---|---|---|
| **Che et al. (2018), *Recurrent Neural Networks for Multivariate Time Series with Missing Values*, Scientific Reports 8:6085** | Original GRU-D publication; [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/), [DOI](https://doi.org/10.1038/s41598-018-24271-9), preceded by [2016 arXiv version](https://arxiv.org/abs/1606.01865) | Equations for masks, per-feature time gaps, input/hidden decays, and GRU-D recurrence; experimental reference | Does not specify a decay-parameter initializer; its experimental setup is not the same as our HiRID/MIMIC-IV frequency-shift task |
| **[PeterChe1990/GRU-D](https://github.com/PeterChe1990/GRU-D)** | Later **Keras/TensorFlow reimplementation** by a paper author | GRU-D recurrent cell, timestamps/masking, fixed recurrent/input dropout masks; default zero decay initialization | Not the original 2018 experimental code. There are substantive differences from written equations and legacy framework requirements |
| **[fteufel/PyTorch-GRU-D](https://github.com/fteufel/PyTorch-GRU-D)** | Independent PyTorch implementation; README says it builds on [Han-JD/GRU-D](https://github.com/Han-JD/GRU-D) | PyTorch GRU-D cell, random-uniform initialization, optional optimized upper `nn.GRU` | Not an exact equation-by-equation or training-pipeline reproduction; the example includes known/inferred defects and a missing data-loader dependency |
| **[Ilovecodingforever/YAIB, `development`](https://github.com/Ilovecodingforever/YAIB/tree/development)** | Our integration in YAIB with custom HiRID/MIMIC-IV tasks | Paper-style GRU-D recurrence, training-only reference means, real-hour elapsed times, static input branch, mixed-frequency support | Local 2026-12-08 runs use edits not reflected in the inspected remote branch; our random initializer currently applies **only to decay parameters**, not all model parameters |

### Technical differences

Here, "paper" means the published mathematical formulation and its explicitly described experiments; "not specified" does **not** mean an error. For current YAIB, the last tested/selected local changes are assumed: uniform decay initialization and optimized upper `nn.GRU`.

| Property | Che et al. paper | Che Keras code | fteufel PyTorch code | Our YAIB adaptation |
|---|---|---|---|---|
| Input-decay mapping | **Diagonal**, each feature's elapsed time controls its own input decay | Diagonal vector | **Full linear mapping** (`Linear(D,D)`) | Diagonal vector |
| Hidden-decay mapping | **Full** feature-to-hidden mapping | Full matrix | Full linear mapping | Full matrix |
| Decay function | `exp(-ReLU(...))` | Same | Same | Same |
| Initialization of decay weights/biases | **Not specified** | Zero kernels and (by default) zero biases | Uniform `U(-1/sqrt(H), +1/sqrt(H))` for **all trainable parameters** | Same uniform distribution for **four decay parameter groups only** |
| Input imputation | Last observed value decays toward **observed training mean** | Last observed value decays toward **zero in standardized coordinates** | Last observed value toward supplied `x_mean`; example calculates means from zero-filled arrays | Last observed value toward means from **observed training values**, in model-value space |
| Last-observed start | Not explicitly specified | Zero | Zero | Training mean |
| Missingness gate input | Observation mask `m=1` when observed | Uses `1-m` in recurrent gates | Uses `m` | Uses `m` |
| Candidate activation | `tanh` (Eq. 15) | **Sigmoid** in `models.py` | `tanh` | `tanh` |
| Gate activation | Sigmoid | **Hard sigmoid** by default | Sigmoid | Sigmoid |
| Final hidden-state carry-over | **Decayed** previous state (Eq. 16) | **Undecayed** previous state in carry term | Decayed previous state | Decayed previous state |
| First recurrent layer | GRU-D | GRU-D | GRU-D | GRU-D |
| Higher layers | Primarily **one layer** in principal experiments | Optional Keras GRUs | Optional optimized PyTorch `nn.GRU` | Optional optimized PyTorch `nn.GRU` (local edit) |
| Recurrent/input dropout | Mortality experiments report **0.3 recurrent dropout** with masks fixed across timesteps; top regressor dropout **0.5** | Sets `dropout=0.3` **and** `recurrent_dropout=0.3` on GRU-D and GRU layers, plus `Dropout(0.3)` before classifier | Default `dropout=0`; provided `mloss` recurrent branch creates dropout object but does not apply it to the hidden candidate | No locked dropout inside GRU-D cell; dropout after optional upper GRU layers |
| Prediction head | Final-state classifier; top-layer batch normalization and dropout described in experiments | Configurable dense head; batch normalization optional/off by default | Per-timestep sigmoid output | Per-timestep logits; static features separately encoded and concatenated |
| Loss in example | Classification (softmax/sigmoid) | Loss selected with activated output | **Sigmoid before `BCEWithLogitsLoss`** in example script: incompatible pairing | Raw logits with cross-entropy |
| Handling padding | Variable-length sequences | Keras masking | Selects indexed valid timestep for loss | Explicit sequence masks; packed upper GRUs in local optimized version |

**Interpretation and caveats:**

- **Paper versus Che Keras code:** the Keras final-state carry uses `h_tm1`, whereas paper Eq. 16 uses the decayed `h_hat_(t-1)`; the Keras model constructor requests sigmoid candidates, whereas Eq. 15 uses tanh. The Keras repository is therefore not a literal implementation of every published equation. Its default all-zero decay weights/biases may also prevent decay learning under the zero derivative of ReLU at zero; this is a **code-based risk**, not a verified observation from trained Che checkpoints. The paper reported recurrent dropout 0.3, but its experiments used Keras/Theano as described in the article; the public Keras/TensorFlow repo should not automatically be identified with those original runs.
- **Paper versus fteufel:** fteufel has a full input-decay layer, rather than the paper's diagonal mapping. A redundant first input-imputation assignment is immediately overwritten by the correct one ([issue #3](https://github.com/fteufel/PyTorch-GRU-D/issues/3)); this is unnecessary computation, not itself a changed final output. The example script's sigmoid plus `BCEWithLogitsLoss` is a more consequential loss mismatch. The [missing `data_loader_oo` dependency (issue #1)](https://github.com/fteufel/PyTorch-GRU-D/issues/1) also means the example is not a ready-to-run training pipeline.
- **YAIB versus fteufel:** we follow the *uniform initializer's distribution* for decay weights/biases, **not its initialization of all trainable parameters**, its full input-decay matrix, or its training script. We deliberately retain the paper-style diagonal input decay, decayed hidden carry-over, observed-only training means, YAIB classification loss, and explicit padding behavior. These are **documented adaptations**, so the model should be described as a **YAIB GRU-D implementation using fteufel-style decay initialization**, not as an unmodified reproduction of fteufel.
- **Training protocol:** in the paper, RNN models were trained with Adam and validation early stopping; the principal experiments used one recurrent layer and controlled parameter counts. Our two-epoch, one-fold diagnostics do not evaluate convergence or reproduce those experiments. The paper used MIMIC-III and PhysioNet Challenge 2012, whereas our work concerns HiRID/MIMIC-IV measurement-frequency changes. Performance numbers are **not directly comparable** across these settings.

### Why we chose the current baseline convention

Our study is about **robustness to measurement-frequency shift**, not improving GRU-D. Consequently, the two-epoch results below are an implementation sanity check, **not** justification to select the variant with the highest held-out test score. For subsequent study runs, we intend to **predeclare an external-reference initialization convention**, use the same validation-based training/tuning protocol as other baselines, and document every necessary departure from the selected implementation. The fteufel-style random uniform initializer was chosen as a documented external PyTorch convention; retaining only that initializer does **not** imply we adopted the complete external model.

## What we tried

In the table below, `Wx`/`bx` are input-decay weights/biases and `Wh`/`bh` are hidden-decay weights/biases. “Uniform” means sampling each decay parameter from `U(-1/sqrt(hidden_dim), +1/sqrt(hidden_dim))`.

| Archived run (Dec 8, 2026) | Decay initialization (`Wx`, `bx`; `Wh`, `bh`) | Upper recurrent layers | Val AUROC | Val AUPRC | Test AUROC | Test AUPRC | Overall execution |
|---|---|---|---:|---:|---:|---:|---:|
| `14:27:48` (`yaib_logs.zip`) | `+.1, +.1; +.1, +.1` | Python `GRUCell` loops | 0.6575 | 0.1571 | 0.6698 | 0.1740 | 477.65 s |
| `14:59:01` | `+.1, +.1; 0, +.1` | Python `GRUCell` loops | 0.6991 | 0.1838 | 0.7241 | 0.2025 | 476.02 s |
| `15:15:20` | `+.1, +.1; 0, +.1` | Optimized `nn.GRU` | 0.6991 | 0.1838 | 0.7241 | 0.2025 | 318.11 s |
| `15:32:24` | `Uniform, Uniform; Uniform, Uniform` | Optimized `nn.GRU` | 0.6576 | 0.1719 | 0.6852 | 0.1723 | 314.65 s |
| `15:41:06` | `0, +.1; 0, +.1` | Optimized `nn.GRU` | 0.6936 | 0.1760 | 0.7184 | 0.1824 | 315.73 s |

Values are taken from the archived `val_metrics.json`, `test_metrics.json`, and `accumulated_test_metrics.json` files. Each row is one fold; no across-fold uncertainty can be inferred. The comparison is preliminary because all runs used only two training epochs. The tuned hyperparameters were kept fixed rather than retuned for each variant.

## Observations

1. **Hidden-decay initialization mattered for early training.** Replacing all-positive `Wh` with zeros, keeping `bh=0.1`, increased test AUROC from 0.6698 to 0.7241 and test AUPRC from 0.1740 to 0.2025. This does not establish which initializer would be best after convergence.
2. **Optimizing upper GRU layers was beneficial.** Replacing the two ordinary `GRUCell` timestep loops with optimized PyTorch `nn.GRU` reduced overall execution from 476.02 s to 318.11 s (33.2%), with identical reported train/validation/test ranking metrics and essentially unchanged losses. The first custom GRU-D layer remains sequential.
3. **Random-uniform decay initialization did not win in two epochs.** Its test AUROC/AUPRC were 0.6852/0.1723. Since it changed all four decay parameter groups together, this is not a causal attribution to any single group.
4. **Zeroing input-decay weights too did not improve validation AUPRC.** That variant achieved 0.1760 validation AUPRC and 0.1824 test AUPRC.

## Baseline decision and limitations

- Use the **fteufel-style random-uniform initializer for decay parameters** as a prespecified, external-reference convention, rather than selecting the higher-scoring custom initialization based on held-out test results.
- Keep the optimized upper `nn.GRU` implementation, subject to numerical-equivalence and padding tests.
- This is **not an exact port** of fteufel's code: their `reset_parameters()` applies the uniform rule to all model parameters, while our tested variant applies it only to the four decay parameter groups. Other code differences (including input-decay connectivity, classification loss, and data handling) remain and should be documented before describing the model as an external reproduction.
- Che's Keras reimplementation defaults to zero-initialized decay kernels and zero biases and provides recurrent dropout, but differs from the paper equations in the candidate activation and hidden-state carry-over. We did **not** test that Keras implementation directly in these runs.
- Further model selection should use a prespecified training and validation protocol, not these short test-set comparisons. Retain the archives and commit hash/configuration for reproducibility.

## Source pointers and archived evidence

Primary source: Che et al. (2018), [Scientific Reports full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/), particularly Eqs. 1–2, 10–16, the network/training setup, and the mortality-experiment dropout statement. Repositories were inspected at their `master` or `development` heads on December 8, 2026; for final reproducibility, record the exact commit hashes used for any code import or integration.


- <https://github.com/fteufel/PyTorch-GRU-D/blob/master/src/GRUD_layer.py> (`reset_parameters`, original uniform initialization)
- <https://github.com/PeterChe1990/GRU-D/blob/master/nn_utils/grud_layers.py> (Keras GRU-D implementation)
- <https://github.com/Ilovecodingforever/YAIB/blob/development/icu_benchmarks/models/dl_models/grud.py> (repository implementation; local variants may not be committed)
- Locally supplied archives: `yaib_logs.zip`, `2026-12-08T14-59-01.zip`, `2026-12-08T15-15-20.zip`, `2026-12-08T15-32-24.zip`, `2026-12-08T15-41-06.zip`
