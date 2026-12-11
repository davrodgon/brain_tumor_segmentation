# brain_tumor_segmentation — Merged Repository Review & Remediation Plan

**Repo:** `/home/drodrig/desarrollo/brain_tumor_segmentation` (branch `main`, clean tree, HEAD `bc7b1f2`)
**Reviewed:** 2026-12-11
**Scope:** all 51 tracked files, ~6,200 lines of Python under `src/`
**Verified against:** Python 3.13.13, torch 2.12.0+cu130, numpy/scipy current (no GPU on the review machine)
**Provenance:** merge of two independent reviews (`oc_iiia_default_Analysis.md` and `claude_analysis.md`). The first is the base; the second contributed the README/paper-claim checks (§6.7) and §5.10. Where the two disagreed, the disputed claims were re-checked and the corrections are listed in Appendix A.

---

## 1. Summary

Research companion code for the *BTS U-Net* paper: BraTS 2020 brain-tumour segmentation
(ET / TC / WT regions) plus an LGG-vs-HGG glioma classifier. The model definitions in
`src/models/` are clean and readable. What is missing is everything that makes research
code runnable by anyone other than its author: **no tests, no CI, no LICENSE, no pinned
environment, no "how to run" documentation.**

**Assessment: a paper artifact, not a maintained library.** Nothing here is architecturally
wrong. The problems are toolchain drift, hardcoding, copy-paste, and a handful of silent
failures. All are fixable incrementally without redesigning the project.

The single biggest risk is not that the code is broken — it is that **several failure modes
are silent** (§3.1). A wrong architecture name, an empty prediction, or a mis-parsed flag
today produces a result that looks valid rather than an error.

### Severity legend

| | Meaning |
|---|---|
| **P0** | Does not run / crashes immediately on a current toolchain |
| **P1** | Runs but produces silently wrong or unreproducible results |
| **P2** | Correct today but fragile; blocks reuse or extension |
| **P3** | Maintainability, duplication, hygiene |

### Verified vs. read-only

Findings marked **[V]** were reproduced empirically during the review (the `ReduceLROnPlateau`
signature, the empty-prediction Hausdorff result and the dead-code references were re-run
independently for this merge). Unmarked findings were established by reading the code only. `monai` is not installed locally, so no
claim in this document depends on MONAI's API surface.

---

## 2. Phase 1 — Make it run (P0)

> Goal: `python src/train.py --help` and a debug-mode training run succeed on a fresh
> install, on CPU as well as GPU.

### 2.1 [P0][V] Import-time `torch.cuda.set_device` kills CPU execution

`train.py:19`, `train_folds.py:21`, `train_classifier.py:20` all call
`torch.cuda.set_device('cuda:0')` at **module import time**; `train_without_valset.py:16`
hardcodes `'cuda:1'`.

```
RuntimeError: No CUDA GPUs are available
```

Reproduced with `python -c "import src.train"`. This also makes the module unimportable,
which is why no test harness can currently touch these files.

**Fix.** Delete the module-level calls. Select the device inside `main()` via a shared
helper (the `device = torch.device('cuda') if torch.cuda.is_available() else ...` line
already exists a few lines below each one — use it), and honour `--devices` (see 2.6)
by setting `CUDA_VISIBLE_DEVICES` *before* torch is imported, or by using
`torch.cuda.set_device(n)` inside `main()` guarded by `torch.cuda.is_available()`.
Remove the hardcoded `'cuda:1'` in `train_without_valset.py:16` (the `device` there is
also hardcoded to `cuda:1`).

### 2.2 [P0][V] `ReduceLROnPlateau(verbose=...)` raises `TypeError`

All four training scripts:

```python
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10,
                              min_lr=1e-6, verbose=True)
```

```
TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'
```

Only `verbose` was removed. `min_lr` is **still a valid argument** (checked against torch 2.12's
`ReduceLROnPlateau.__init__` signature). Training dies before the first epoch on any recent PyTorch.

**Fix.** Drop `verbose` (log the LR yourself — `get_lr()` in `utils/models.py:174` already
exists and is unused) and keep `min_lr`. Centralize scheduler construction in `utils/models.py` next to
`optimizer_loading()` so all four scripts share it — see Phase 5.

### 2.3 [P0][V] Classifier loss has mismatched shapes and is logically wrong

`train_classifier.py:299`:

```python
output = model(inputs)                                  # (B, 2)  — classes=2
loss = criterion(output, ground_truth.unsqueeze(1))     # (B, 1)
```

```
ValueError: Target size (torch.Size([1, 1])) must be the same as input size (torch.Size([1, 2]))
```

On older PyTorch this **broadcast silently**, which was also incorrect: neuron 1 was trained
against a duplicated copy of the same label, while `miscellany.py:424` and
`train_classifier.py:311` only ever read `torch.sigmoid(output)[0][0]` — neuron 0.

**Fix.** Pick one head and be consistent:
- *Single logit (recommended, matches the inference code):* `classes=1` in
  `init_model_classification(...)` at `train_classifier.py:134`, keep
  `BCEWithLogitsLoss`, threshold at 0.5. Also replace the `.int()` truncation at
  `miscellany.py:424` / `train_classifier.py:311` with an explicit `(x > 0.5)`. **`.int()` is a
  real bug, not a harmless shortcut:** it truncates every probability below 1.0 to 0
  (`sigmoid` outputs of 0.62, 0.88 and 0.99 all become 0), so the logged and reported
  classifier predictions are almost always "LGG" regardless of the model.
- *Two logits:* use `CrossEntropyLoss` with `target.long()` and `argmax` at inference.

`train_classifier.py` passes `dense_neurons=128`, which matches the default of
`FullyConnectedClassifier` (`layers.py`) and the `BTSUNetClassifier` smoke test. The `1280`
default exists only in `init_model_classification`'s signature and is never used by the training
script, so there is no ambiguity about the published configuration.

**Status: fixed** on `devstage/phase0` (§2.1–2.3 together). The classifier now uses a single
logit (`classes=1`). Checkpoints trained with the old two-logit head will not load into it
because the output layer shape differs.

### 2.4 [P0][V] The command-line path is dead — only the JSON config works

`train.py` (and its three siblings) read attributes that are never declared in the
`add_argument` block. Confirmed by diffing the `args.*` uses against the declared dests:

| Read at runtime | Declared in argparse? |
|---|---|
| `deep_supervision` (`train.py:135`) | **no** |
| `auto_cast_bool` (`train.py:186`) | **no** |
| `max_patience` (`train.py:233`) | **no** |
| `path_dataset` (`BraTS_dataset.py:184`) | **no** |
| `clipping` (`BraTS_dataset.py:187`) | **no** |
| `histogram_equalization` (`BraTS_dataset.py:192`) | **no** |
| `production_training` (`BraTS_dataset.py:196`) | **no** |
| `oversampling` (`BraTS_dataset.py:195`) | **no** |
| `postprocessing_threshold` (`miscellany.py:222`) | **no** |

In `train.py`, `train_folds.py` and `train_classifier.py` the no-config branch never calls
`parse_args()` and never assigns `arguments`, so `load_parameters` fails with
`UnboundLocalError` on its `return` before any of these attributes is read. Only
`train_without_valset.py` calls `parse_args()` first, so there each row above surfaces as an
`AttributeError` when the config file is absent. The `--help` text is also
actively misleading: it offers `--architecture {3DUNet,VNet,ResidualUNet,ShallowUNet,DeepUNet}`,
but `init_model_segmentation` (`utils/models.py:46-65`) accepts
`{3DUNet, monai_vnet, monai_segresnet, monai_unet, ResidualUNet, BTSUNet, nnUNet2021}` —
**`ShallowUNet` and `DeepUNet` do not exist**, and `BTSUNet`, the paper's own contribution,
is not offered.

**Fix.** Declare all nine arguments with defaults matching `arguments_experiment.txt`.
Generate the `--architecture` choices from a single registry dict shared with
`init_model_segmentation` so the two can never drift again. Replace the
`arguments.__dict__ = json.load(f)` overwrite (`train.py:36`) with a merge onto the parsed
namespace so JSON and CLI can coexist, and so a key missing from the JSON falls back to the
argparse default instead of vanishing.

### 2.5 [P0][V] `requirements.txt` is incomplete and unpinned

`ranger` and `ranger21` are imported at `utils/models.py:10-11` but **absent from
`requirements.txt`** → `ImportError` on a fresh install. `torchsummary` is listed but never
imported anywhere. No package is version-pinned. `monai` and `torchio` are unpinned and both
have broken APIs before.

**Fix.** Add `ranger`, `ranger21`; drop `torchsummary`; pin every dependency (a
`constraints.txt` or `environment.yml` from the environment that produced the paper's
numbers is ideal). Record the CUDA version. Add a `python_requires`. Consider vendoring
Ranger — it is ~200 lines and the PyPI packages are unmaintained.

### 2.6 [P0] `--devices` is documented but never used

`train.py:79-80` says "Set the CUDA_VISIBLE_DEVICES env var from this string". It is read
nowhere. Combined with 2.1 this means GPU selection is entirely by hardcoding.
**Fix:** implement it, or delete the flag.

---

## 3. Phase 2 — Stop the silent failures (P1)

> Goal: every misconfiguration raises. This phase is small, cheap, and the highest
> value-per-line in the whole plan.

### 3.1 [P1][V] `assert "string"` never raises — three sites

```python
assert "The model selected does not exist. Please, chose some of the following..."
```

A non-empty string literal is truthy, so this is `assert True`. Locations:
`utils/models.py:64`, `utils/models.py:108`, `utils/miscellany.py:132`.

The consequence at `models.py:62-65` is severe: an unknown architecture assigns
`model = torch.nn.Module()` — an empty module with zero parameters — and training proceeds.
This is live: `arguments_experiment.txt` sets `"architecture": "nnUNet2021"`, which
`init_model_classification` does **not** handle, so `train_classifier.py` run with the
shipped config builds a no-op model and reports a loss.

**Fix.** Replace all three with `raise ValueError(f"...")` listing valid options. Add a
`assert count_parameters(model) > 0` guard in `init_model_*` as a backstop.

### 3.2 [P1][V] `oversampling: "None"` is the string `"None"`

`arguments_experiment.txt` sets `"oversampling": "None"`. The guard at
`BraTS_dataset.py:138` is `if oversampling is not None:` — a non-empty string passes — then
no branch in `oversampled_dataset` (`:216-231`) matches and the frame is returned unchanged.
Correct outcome, pure accident.

**Fix.** Parse `"None"`/`""`/`"none"` to `None` at config load; validate the strategy against
`{None, 'LGG', 'few_ET', 'both'}` and raise otherwise.

### 3.3 [P1][V] `--postprocessing` with `type=bool` is always `True`

`train.py:86` (`--postprocessing`, `type=bool`). Verified:

```
--postprocessing 'False' -> True      --postprocessing '0'  -> True
--postprocessing 'false' -> True      --postprocessing 'no' -> True
```

**Fix.** Use `action="store_true"` / `argparse.BooleanOptionalAction`. Audit the other
boolean flags: `--normalization`, `--fit_boundaries`, `--inverse_seq`, `--debug_mode` use
`action="store_true"` and are fine on the CLI, but they are *inverted-by-default* relative
to the JSON, so a JSON key of `false` and a CLI omission mean different things.

### 3.4 [P1] `FileExistsError` on any rerun or resume

`train.py:119`, `train_without_valset.py:57`, `train_folds.py:143` use
`os.mkdir(args.save_folder / "Progress/")` after the parent was created with
`exist_ok=True`; `miscellany.py:159` (`generate_boxplot_metrics`) uses a bare `os.mkdir(path)`.
Any resume, or any run whose timestamp collides, crashes.

**Fix.** `Path(...).mkdir(parents=True, exist_ok=True)` at all four sites.

### 3.5 [P1] Duplicate log handlers

`miscellany.py:453` appends a `StreamHandler` to the root logger on every `init_log()` call
(`train_folds.py` calls it once per run, but the function is re-entrant-unsafe).
**Fix:** clear handlers first, or attach to a named logger created once.

### 3.6 [P1] `--regions` is validated by an assert that cannot fire

`miscellany.py:132` (see 3.1) is the only validation of `regions`. With `len(regions) == 2`
the code falls through to `np.zeros(segmentation[0].shape)` and writes a plausible-looking
label map. **Fix:** validate `regions ⊆ {et, tc, wt}` once at config load.

---

## 4. Phase 3 — Correctness of metrics and evaluation (P1)

> These directly affect reported numbers and model selection.

### 4.1 [P1][V] Hausdorff distance rewards a completely empty prediction

`utils/metrics.py:186`:

```python
hd = directed_hausdorff(np.argwhere(seg), np.argwhere(gt))[0]
```

When the model predicts nothing, `np.argwhere(seg)` is empty and scipy returns **`0.0`** —
a perfect score. Verified. This is worse than a crash: it silently inflates the headline
Hausdorff numbers for exactly the failure mode you most want to expose.

Three further problems in the same function:
- It is **one-directioned** (`seg → gt`), not the symmetric Hausdorff distance, and not
  HD95, which is the BraTS convention.
- It is computed on **voxel indices**, ignoring physical spacing, so it is not comparable
  across datasets or to published figures.
- It is unguarded when `seg` is empty but `gt` is not.

**Fix.** Return `np.nan` (matching how the other undefined metrics are handled) when either
mask is empty; compute the symmetric maximum of both directions; multiply by the image
spacing; add HD95. Consider replacing this with `monai.metrics.compute_hausdorff_distance`,
which already handles spacing and percentiles.

### 4.2 [P1] Random crop at validation and test time

`BraTS_Dataloader.py:159` and `:171` both call `random_pad_or_crop`, which uses
`random.randint` (`utils/dataset.py:172,194`) — **including on the evaluation path**, since
`data_augmentation=False` only skips the flips, not the crop.

Consequences:
- The validation crop moves every epoch, so validation loss is noisy. Validation loss drives
  **best-checkpoint selection** (`train.py:209`) and **early stopping** (`train.py:233`).
  Model selection is therefore partly luck.
- The test crop depends on how much randomness training already consumed, so test results are
  not reproducible across runs.

**Fix.** Add a `training: bool` flag to `Brats` (or use `self.data_augmentation`) and take a
deterministic **center** crop/pad when it is false. This is the single most important change
in this phase.

### 4.3 [P1] Validation and test ignore `args.crop_or_pad`

`BraTS_Dataloader.py:167` and `:173` hardcode `max_dims=(160, 224, 160)` and
`target_size=(160, 224, 160)` on the non-augmented path, while training uses
`self.crop_or_pad`. They agree only because `arguments_experiment.txt` happens to set
`crop_or_pad: [160, 224, 160]`. Change that value and train/eval shapes silently diverge.

**Fix.** Use `self.crop_or_pad` in both branches; the two branches then collapse into one
with the flag from 4.2.

### 4.4 [P1][V] Metric tensors hardcoded to CUDA

`loss/DICE.py:26,28` return `torch.tensor(1., device="cuda")` / `torch.tensor(0., ...)`.
Any CPU evaluation raises. **Fix:** use `inputs.device`.

### 4.5 [P1] `cudnn.deterministic` and `cudnn.benchmark` both set to `True`

`miscellany.py:464-465`. These contradict each other; benchmark mode selects non-deterministic
algorithms and defeats the determinism requested on the line above. **Fix:** set `benchmark =
False` when `deterministic` is requested, and gate both behind a `--deterministic` flag so
the speed-vs-reproducibility trade is explicit.

### 4.6 [P1] Inconsistent deep-supervision loss weighting between scripts

`train.py:306` weights the heads `1/(n+1)`:

```python
loss = torch.sum(torch.stack([criterion(s, ground_truth.double()) / (n + 1)
                              for n, s in enumerate(reversed(segmentation))]))
```

`train_folds.py:317` does **not** weight and does **not** cast the target:

```python
loss = torch.sum(torch.stack([criterion(s, ground_truth) for s in segmentation]))
```

`train_without_valset.py:184` has the same unweighted form. So the fold and production experiments
optimize a different objective from the main experiment, and they feed a `bool` target into
MONAI's `DiceLoss`. Even in `train.py` the weights (1, 1/2, 1/3) are not normalized and the
choice is undocumented. **Fix:** extract one shared `step()` —
Phase 5 makes this a single edit instead of four.

### 4.7 [P1][V] `save_metrics` builds a tensor from a list of tensors

`miscellany.py:111` — `torch.tensor(metric, ...)` where `metric` is a tuple of 0-dim tensors.
Still works on torch 2.12 with a deprecation warning; will break. **Fix:**
`torch.stack(metric).cpu().numpy()` or `np.array([t.item() for t in metric])`.

Also note `save_metrics` mixes all three deep-supervision heads into one average
(`train.py:318-320` extends `metrics` once per head), so the logged validation DICE is not
the DICE of the output that is actually used at inference.

### 4.8 [P1] `torch.load` without `map_location` or `weights_only`

`utils/models.py:166`. Cannot load a GPU-saved checkpoint on a CPU box, and brittle under the
torch 2.6+ `weights_only=True` default. **Fix:**
`torch.load(path, map_location="cpu", weights_only=True)`.

### 4.9 [P1] Metric edge cases disagree with each other

`metrics.py:133` — `sentitivity` returns `NaN` when `tp == 0` even if `fn == 0`, i.e. a
correct all-empty prediction scores `NaN`, while `dice_score` (`:165`) correctly returns `1`
for the same case. `precision` has the same asymmetry. Meanwhile `accuracy` (`:160`) over
~9M voxels with a few thousand tumour voxels is ≈0.999 regardless of quality and should not
be reported as a segmentation metric. **Fix:** define one consistent convention for the
empty/empty case across all metrics and document it; drop voxel accuracy or replace it with
a balanced metric.

---

## 5. Phase 4 — Preprocessing and data pipeline (P1/P2)

### 5.1 [P1][V] `cleaning_outlier_voxels` raises all background to the 1st percentile

`utils/dataset.py:53-55`:

```python
non_zeros = image > 0
low, high = np.percentile(image[non_zeros], [low_norm_percentile, high_norm_percentile])
image = np.clip(image, low, high)          # <-- clip applies to the WHOLE image
```

The percentile is computed on non-zero voxels but applied to everything. Verified: with a
background of 7,000 zeros and tissue in [200, 1000], **all 7,000 background voxels become
209.74**. `min_max_scaler` then maps that value back to 0, so the final tensor *looks*
correct — but the distinction between true background and low-intensity tissue has been
destroyed, and `fit_brain_boundaries`, which detects the brain by `sum(sequences, axis=0) != 0`
(`utils/dataset.py:121`), depends on that distinction.

**Fix:**
```python
out = image.copy()
nz = image > 0
low, high = np.percentile(image[nz], [low_norm_percentile, high_norm_percentile])
out[nz] = np.clip(image[nz], low, high)
return out
```
Then re-run the boundary-fitting check, because it may change which voxels count as brain.

### 5.2 [P1][V] `image_histogram_equalization` returns the un-normalized image

`utils/dataset.py:257-274` computes `image_equalized`, then normalizes **`image`** (the
original) into a local that is discarded, and returns `image_equalized.reshape(...)`.
Verified: output range was `[223.12, 255.0]`, not `[0, 1]`. Currently disabled
(`histogram_equalization: false`), so it is a latent landmine rather than a live bug.

**Fix.** Normalize `image_equalized`, or delete the function — it is only reachable through a
flag that is off in the shipped config.

### 5.3 [P1][V] `Brats.__init__` mutates the caller's `args.sequences`

`BraTS_Dataloader.py:66`: `self.sequences += ["_seg"]`. Because `self.sequences = sequences`
(`:63`) aliases the caller's list, `+=` mutates `args.sequences` **in place**. Verified: after
constructing one dataset, `args.sequences` is `['_t1','_t1ce','_t2','_flair','_seg']`, so a
model built afterwards gets `in_channels=5`.

`train_folds.py:131-132` compensates with a `args.sequences.remove("_seg")` hack. `train.py`
survives only because `init_model_segmentation` happens to be called *before*
`dataset_loading` — an undocumented ordering dependency that will break the first time someone
reorders those lines.

**Fix.** `self.sequences = list(sequences)` at `:63`, then append. Delete the `remove()` hack
in `train_folds.py`.

### 5.4 [P2] `BTSUNetClassifier` hardcodes the flattened feature-map size

`layers.py:180`: `nn.Linear(in_features=width * 5 * 7 * 5, ...)`. The `5 × 7 × 5` is valid
only for a `(160, 224, 160)` input with exactly five `MaxPool3d(2,2)` steps. Any other
`crop_or_pad` → `mat1 and mat2 shapes cannot be multiplied`.

**Fix.** Replace the final conv + flatten + `Linear` with `nn.AdaptiveAvgPool3d(1)` before
the flatten, making the classifier input-resolution independent. If that changes the published
numbers, instead compute `in_features` from the configured `crop_or_pad` and assert at
construction time.

### 5.5 [P2] `recover_initial_resolution` hardcodes BraTS geometry

`BraTS_dataset.py:259,262,265` bake in `155 / 240 / 240` as the source volume size.

**Verified correct** — I ran the full crop → pad → predict → reconstruct round-trip with the
repo's own functions and recovered 100% of tumour voxels (IoU 1.0000) for both
`(160,224,160)` and `(155,240,240)` targets, including when the boundary crop truncated. The
arithmetic is sound. It is simply BraTS-only.

**Fix.** Pass the source shape through in the batch dict (the `Brats` item already carries
`cropped_indexes` and `random_indexes`; add `original_shape`) instead of hardcoding.

### 5.6 [P2] NIfTI geometry copied from one hardcoded training patient

`miscellany.py:196` and `:294`:

```python
ref_path = ['./../datasets/BRATS2020/TrainingData/BraTS20_Training_001/BraTS20_Training_001_seg.nii.gz']
```

Every exported segmentation gets patient 001's affine, whatever patient is being processed.
Correct only because BraTS is pre-registered to a common geometry — which is exactly why it
has not bitten yet. It also means the file must exist at that exact relative path.

**Fix.** Load the reference geometry from the patient's *own* `_seg`/`_t1` file (the batch
already carries `seg_path`), and resolve paths from a config value.

### 5.7 [P2] `regions_to_labels` sniffs `locals()`

`miscellany.py:135-140` decides what to write with `if "et" in vars():`. This works by
CPython accident and is unreadable. It also silently resolves overlapping predictions:
`net = tc AND NOT et`, `ed = wt AND NOT tc` imposes the ET ⊂ TC ⊂ WT hierarchy at write time
but nothing enforces it in the network output or the loss.

**Fix.** Explicit dict/flags. If the hierarchy is a hard constraint, enforce it in the loss
or by construction (`et`, `tc & ~et`, `wt & ~tc`) and say so in the README.

### 5.8 [P2] `DataAugmenter` is dead, and stateful if revived

`dataset/DataAugmenter.py` is imported nowhere (the flips are done inline at
`BraTS_Dataloader.py:187-192`). If revived: it is an `nn.Module` used as a function, and
`self.toggle` makes `reverse()` depend on call history — it will desynchronize under any
`enumerate`/loop restructuring. **Fix:** delete, or rewrite as a pure function returning
`(x, transform_applied)`.

### 5.9 [P2] Augmentation is only three independent 50% flips

`BraTS_Dataloader.py:187-192`. No rotation, scale, intensity or contrast perturbation. The
intended MONAI `Compose` block is commented out at `:176-185`. Worth stating as a limitation
in the README rather than leaving the commented block as a suggestion, and worth an
ablation if the paper claims augmentation robustness.

### 5.10 [P2] `production_training` is only half-wired

With `production_training=True`, `dataset_loading` (`BraTS_dataset.py:197-200`) returns a single
`DataLoader` over `ConcatDataset([train, val, test])`. `train_without_valset.py` (which sets the
flag at `:81`) is the script designed for that, so the intended path is fine. But `train.py` also
reads `args.production_training` from the JSON and unpacks three loaders, so setting the flag
there crashes. Two further caveats:

- The concatenated datasets mix train items (augmented, randomly cropped to `crop_or_pad`) with
  val/test items (no augmentation, fixed `(160, 224, 160)` crop, see 4.3). With `batch_size > 1`
  and a different `crop_or_pad` the collate step fails on mismatched shapes.
- The model trains on the test split by design, so no test metric from such a run is valid. The
  oversampling branch also duplicates val/test rows (`BraTS_dataset.py:146-150`).

**Fix.** Make the loader return type consistent (always a dict or a 3-tuple with `None`s), reject
`production_training` in `train.py` with a clear error, and document that production runs have no
held-out evaluation.

---

## 6. Phase 5 — Reproducibility of the paper's results (P1)

> Without these, the published numbers cannot be regenerated by anyone else.

### 6.1 [P1] The dataset split file is not in the repo

`BraTS_dataset.py:40` reads `./../datasets/BRATS2020/TrainingData/name_mapping.csv` — the
HGG/LGG labels that drive the **stratified** split (`:134-135`) and the `grade` target for the
classifier. `datasets/` is in `.gitignore`. The file is absent, so nothing runs.

Note `.gitignore` currently ignores `datasets/` while `datasets/comparison_trained_on_hgg_all.csv`,
`datasets/dataset_features_extracted_for_classification.csv` and two `.gitkeep` files *are*
tracked — the ignore rule is already inconsistent with reality.

**Fix.** Commit `name_mapping.csv` (it is BraTS metadata, redistributable), or add a script
that regenerates it from the official BraTS distribution. Add an explicit `!datasets/*.csv`
un-ignore so the ignore rule matches what is actually tracked.

### 6.2 [P1] Oversampling patient list hardcoded in code

`BraTS_dataset.py:220-230` and `:227-230` inline a 44-entry list of patient IDs for the
`few_ET` strategy, duplicated verbatim across two branches. **Fix.** Move to a CSV in
`datasets/` with the criterion that selected them, and de-duplicate the two branches.

### 6.3 [P1] Everything is CWD-relative

`./../experiments/` and `./../datasets/` appear throughout (`train.py:115,125`,
`BraTS_dataset.py:40`, `miscellany.py:196`, `inference.py:22,29`, `ensembler_labels.py:34-39`).
Code only works when launched from `src/`. **Fix.** Resolve from a project root
(`Path(__file__).resolve().parents[1]`) with `--experiments_dir` / `--datasets_dir` overrides.

### 6.4 [P1] `inference.py` executes on import and deletes directories

`inference.py` is entirely module-level code: a hardcoded experiment path at `:22`, then
`shutil.rmtree(args.save_folder)` at `:36` and `:41`. Importing it for any reason wipes output.
**Fix.** Wrap in `def main()` + `if __name__ == "__main__"`, take `--experiment` and
`--data` as arguments, and require `--force` before removing a non-empty directory.

### 6.5 [P1] `ensembler_labels.py` — same shape, plus O(N) Python loops

Hardcoded experiment paths at `:34-38`, module-level side effects, and a triple-nested Python
loop over voxels (`:20-29`, ~9M iterations per image × 3 labels). Also `if set(preds) == 1`
(`:26`) compares a `set` to an `int` — always `False`, so that fast path is dead code.
**Fix.** Vectorize with `np.stack(...)` + `np.round`/mode, or `scipy.stats.mode`. Same
`main()`/argparse treatment as 6.4.

### 6.6 [P1] No LICENSE

No `LICENSE` file. For a paper artifact that others are expected to build on, this is both a
legal gap and a citation/credit gap. **Fix.** Add one, and a `CITATION.cff` with the paper reference.

### 6.7 [P2] README claims are inconsistent or not supported by its own table

Checked against the README's results table (BTS U-Net 168 s/epoch, 5M params, 1.41 TFLOPs):

| README claim | What the table supports |
|---|---|
| Overview Dice ET/TC/WT = **0.811 / 0.878 / 0.908** | The table gives **0.790 / 0.841 / 0.901** and labels it "Val Cohort". Neither number is tied to a split. |
| "Reduces training time by up to **79.2%**" | 168 s vs 301 s (3D U-Net) is **44%**; vs V-Net 187 s about **10%**; vs nnU-Net 230 s about **27%**. 79.2% is not derivable from the table. It may come from another table in the paper, but then the README should say so. |
| "Significantly lower training and computational requirements" | Holds against 3D U-Net, V-Net and nnU-Net. It does **not** hold against SegResNet, which has fewer FLOPs (0.91 vs 1.41) and similar training time (228 s) and accuracy. |
| "Reduced the number of trainable parameters by at least half" | Consistent (5M vs 11M for SegResNet, the closest). |

Other README problems:

- **Selection on the evaluation split.** Checkpoints are chosen on validation loss (`train.py:209`), and the table reports validation-cohort Dice, so the numbers are optimistically biased. Report test-split results for model comparison.
- **Citations don't resolve.** The text cites "U-Net [7]" and "V-Net [8]", but the reference list is unnumbered, has three entries and contains no V-Net paper.
- **No usage instructions.** There is no install step, dataset layout, training command or inference command, and no pointer to `arguments_experiment.txt`.
- **Image links are mixed.** Some are relative (`./paper_imgs/...`), two are absolute `github.com/.../blob/...` URLs pointing at another repository.
- **The shipped config does not reproduce the headline model.** `arguments_experiment.txt` specifies `nnUNet2021`, not `BTSUNet`.

**Fix.** Label every number with its cohort and split; recompute or source the 79.2% figure; qualify the SegResNet comparison; number the references; add a quick-start; and ship a `BTSUNet` config that matches the reported experiment.

### 6.8 [P2] No environment capture, deprecated APIs

`from torch.cuda.amp import autocast, GradScaler` (all four training scripts,
`miscellany.py:16`) emits `FutureWarning` on torch 2.12. `autocast(enabled=...)` is likewise
deprecated in favour of `torch.amp.autocast('cuda', enabled=...)`. **Fix.** Pin the working
environment *and* migrate to `torch.amp`, so both the old reproduction and a current install
are possible.

### 6.9 [P2] No tests, no CI

Zero test files, no CI config, no `pyproject.toml`/`setup.cfg`, no `src/__init__.py` (imports
work via namespace packages plus a `sys.path.append` hack repeated in every entry point).
The model files have `if __name__ == "__main__"` smoke blocks that assert output shapes —
those are genuinely good tests, just unreachable.

**Fix, in order of value:**
1. `tests/test_geometry.py` — crop → reconstruct round-trip (§5.5 shows this is testable
   without a GPU or the dataset).
2. `tests/test_metrics.py` — empty-pred, empty-GT, perfect-pred, and disjoint cases for every
   metric. This alone would have caught 4.1, 4.9 and 3.1-class bugs.
3. `tests/test_labels.py` — `labels_to_regions` ↔ `regions_to_labels` round-trip on synthetic
   BraTS labels {1,2,4}.
4. `tests/test_models.py` — promote the existing `__main__` shape asserts into parametrized
   tests over every architecture × width.
5. `tests/test_config.py` — every declared arg parses, JSON+CLI merge, unknown architecture
   raises.
6. CI running 1–5 on CPU with a 2-patient synthetic fixture. No GPU needed for any of it.

---

## 7. Phase 6 — Structure and deduplication (P3)

> Do this **after** Phases 1–5, and it becomes cheap: most fixes above are currently
> four-line edits *because* of the duplication below.

### 7.1 The four training scripts are one script

Measured after whitespace normalization:

| Pair | Differing lines (of ~350) |
|---|---|
| `train.py` vs `train_folds.py` | **57** (~84% identical) |
| `train.py` vs `train_without_valset.py` | 219 |

`step()` is copy-pasted four times, and has already drifted (see 4.6). `load_parameters()` is
copy-pasted four times with the same missing-argument bug in each (2.4).

**Fix.** One `src/training/loop.py` holding `step()` and `train(...)`, one shared
`build_parser()`. The four entry points become thin configurations: `{holdout, folds,
no-val, classifier}`. Expect to delete ~900 lines.

### 7.2 The three fold-dataset modules are one module

`BraTS_dataset_folds.py`, `BraTS_dataset_folds_oversampled_hgg.py`,
`BraTS_dataset_folds_oversampled_lgg.py` — three near-identical ~150-line files differing in
the split and the oversampling strategy. **Fix.** One module with a `strategy` parameter
(`oversampled_dataset` at `BraTS_dataset.py:211` already *is* that parameter).

### 7.3 Other duplication

- `generate_segmentations` vs `generate_segmentations_pretrained` (`miscellany.py:170-265` vs
  `:267-382`) — ~100 duplicated lines; the pretrained variant is **never called**.
- `labels_to_regions` defined twice: `BraTS_Dataloader.py:212` (method) and
  `miscellany.py:526` (function).
- `get_datasets` (`BraTS_dataset.py:63-108`) — three 15-argument `Brats(...)` calls differing
  by one line. Use a `**common` dict or a `functools.partial`.
- `init_model_segmentation` / `init_model_classification` (`models.py:22-120`) — same body,
  different constructor table. Collapse into one registry dict (also fixes 2.4).

### 7.4 Dead code

Each defined and never called anywhere in `src/`: `stats_tensor`, `pad_power_two`,
`flip_image`, `get_lr`, `generate_segmentations_pretrained`, and all of `DataAugmenter.py`.
`visualizations.py` (308 lines) and `ensembler_labels.py` are imported by nothing — they are
one-off analysis scripts. Also: the commented-out MONAI `Compose` block
(`BraTS_Dataloader.py:176-185`), commented `DataParallel` lines (`train.py:137`,
`train_classifier.py:136`), commented `CosineAnnealingLR` (three files), and the commented
`ref_path` alternatives in `miscellany.py`.

**Fix.** Delete. If `visualizations.py` is what produced `paper_imgs/`, move it to
`analysis/` with a README saying so — that is genuinely useful provenance.

### 7.5 `miscellany.py` is 552 lines of unrelated concerns

Logging setup, seeding, inference, metrics export, NIfTI I/O, label conversion, plotting, and
two meter classes. **Fix.** Split into `logging_utils.py`, `seed.py`, `inference.py`,
`nifti_io.py`, `labels.py`, `meters.py`.

### 7.6 Unbounded memory growth

`patients_perf` (`train.py:167`, appended at `:309`) accumulates one dict per patient per
epoch for the whole run — ~3.3M rows over 400 epochs × 330 patients × 3 splits, then
`DataFrame.from_records` at `:248`. Harmless at this scale, but it is also the reason the
scripts cannot be parallelized across folds. **Fix.** Aggregate per epoch, or write
incrementally.

### 7.7 Minor

- Typos, several in **public API names**: `witdh` is the actual kwarg of `resunet_3d`
  (`ResidualUNet.py:14`, called at `models.py:56`); `sentitivity` (`metrics.py:74,128,130`);
  "weather" for "whether" (×9); `crutial` (`miscellany.py:232,350`); `allowd` / `non-xero`
  (`dataset.py:117,120`); "Time spend" (`train.py:263`); `seq_ouput` (every model file);
  `inverse_sec` (`BraTS_Dataloader.py:75`) vs `inverse_seq` everywhere else.
- Docstring contradicts code: `BraTS_Dataloader.py:218` says "TC is composed by the labels 2
  and 4"; the code correctly uses 1 and 4. Same error in `miscellany.py:532`.
- `datetime.now().strftime('%Y%m%d_%T')` (`train.py:105`) — `%T` is glibc-only, not portable
  to macOS. Use `%H%M%S`.
- `arguments_experiment.txt` is JSON; rename to `.json`.
- Unused imports: `DataLoader` and `save_metrics` in `train_classifier.py`; `DataLoader` in
  `train.py:18`; `List`/`Tuple` in several files.
- Git history: seven consecutive commits titled "Readme updated". Cosmetic, but a
  `rebase -i` before publishing the artifact would help reviewers.

---

## 8. Suggested execution order

| Step | Contents | Est. effort | Depends on |
|---|---|---|---|
| **1** | 2.1, 2.2, 2.3 — unblock import and first epoch | ~2 h | — |
| **2** | 3.1, 3.2, 3.3 — raise instead of silently proceeding | ~1 h | — |
| **3** | 2.4, 2.5, 2.6 — a CLI that actually works, installable deps | ~3 h | 2 |
| **4** | 6.1, 6.3, 6.6 — split file committed, paths anchored, LICENSE | ~2 h | — |
| **5** | 4.2, 4.3 — deterministic eval crop, honour `crop_or_pad` | ~2 h | 1 |
| **6** | 6.9 items 1–3 — geometry, metrics, labels tests + CI | ~4 h | 5 |
| **7** | 4.1, 4.4–4.9 — metric and evaluation correctness | ~3 h | 6 |
| **8** | 5.1, 5.2, 5.3 — preprocessing fixes | ~2 h | 6 |
| **9** | 7.1, 7.2, 7.3 — collapse the duplication | ~1 day | 1–8 |
| **10** | 5.4–5.10, 6.4, 6.5, 6.7, 6.8 — robustness + docs | ~1 day | 9 |
| **11** | 7.4–7.7 — dead code, renames, typos | ~2 h | 9 |

Steps 1–4 are the minimum to make the repo usable by a collaborator: **~1 day**.
Steps 1–8 are the minimum to trust the reported numbers: **~2.5 days**.

⚠️ **Re-running after steps 5, 7 and 8 will change the metrics.** The deterministic eval crop
(4.2), the Hausdorff fix (4.1) and the clipping fix (5.1) each alter reported values. Do them
together, re-run the headline BTS U-Net experiment once, and record the corrected table in the
README with a note on what changed and why — rather than fixing them one at a time against the
old numbers.

---

## 9. What is already good

Worth preserving through any refactor:

- **The model definitions are clean.** `BTSUNet.py`, `layers.py` and the sibling architectures
  are readable, consistently styled, and usefully documented.
- **BraTS region logic is correct.** ET = {4}, TC = {1,4}, WT = {1,2,4}
  (`BraTS_Dataloader.py:230-232`) matches the convention. Only the docstrings are wrong.
- **The geometry round-trip is correct.** `recover_initial_resolution` + `fit_brain_boundaries`
  + `random_pad_or_crop` reconstruct the source volume exactly — verified at IoU 1.0000,
  including when the boundary crop truncates. This is the fiddliest code in the repo and it is right.
- **The `__main__` blocks in `src/models/segmentator/*.py` are real shape tests** with asserts.
  They just need promoting into `pytest` (6.9 item 4).
- **The stratified split is stratified on grade** (`BraTS_dataset.py:134-135`) — the right call
  given the LGG/HGG imbalance, and consistent with the paper's thesis.
- **AMP, gradient scaling, NaN guarding, deep supervision, and per-patient metric logging** are
  all present and thoughtfully wired — the training code shows real care, it has just drifted
  from the library versions it was written against.

---

## Appendix A — Corrections made while merging

| Source | Original statement | Resolution |
|---|---|---|
| oc analysis §2.2 | "`min_lr` has also been removed from the signature" | **False.** `min_lr` is still accepted by torch 2.12. Only `verbose` was removed. Fixed in §2.2. |
| oc analysis §2.4 | Missing args give `AttributeError` when the config is absent | Only true for `train_without_valset.py`. The other three fail earlier with `UnboundLocalError`. Fixed in §2.4. |
| claude analysis item 5 | "Production mode crashes" | **Overstated.** The single-loader path is intended for `train_without_valset.py`; `train.py` is the only crash site. Reframed as §5.10. |
| claude analysis | `ReduceLROnPlateau(verbose=True)` "deprecated" | **Understated.** It raises `TypeError` on torch 2.12 (§2.2). |
| claude analysis | Reviewed only `train.py`'s deep-supervision loss | The other two scripts weight it differently (§4.6). |
| claude analysis | README claims checked against the table | Not in the oc analysis. Added as §6.7. |

Corrections found later, while implementing Phase 1:

| Where | Original statement | Resolution |
|---|---|---|
| §2.3 | `.int()` on the sigmoid output "happens to agree with a 0.5 threshold" | **False.** It maps every value below 1.0 to 0, so predictions are nearly always 0. Verified on sample probabilities and fixed. |
| §2.3 | `dense_neurons` default is `1280` in `layers.py`, so the published value is unclear | **Wrong location.** `layers.py` defaults to 128. The 1280 is only a signature default in `init_model_classification` and is overridden by the training script. |

The two source documents were removed from `devdocs/` after this merge.
