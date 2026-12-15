# Review — `devstage/phase0` after Phase 1 step 1

**Repo:** `/home/drodrig/desarrollo/brain_tumor_segmentation`
**Branch:** `devstage/phase0` @ `d9bd58a`, clean tree, 4 commits ahead of `main` (`bc7b1f2`)
**Reviewed:** 2026-12-15
**Scope:** the four commits added since `main`, plus a re-check of the repo state against
[`merged_analysis.md`](./merged_analysis.md)
**Verified against:** Python 3.13.13, torch 2.15.0, numpy 2.5.5, monai 1.6.2, torchio 1.2.1,
uv 0.13.9 — **no GPU on the review machine**
**Follows:** `merged_analysis.md` (the remediation plan). Severity legend and the `[V]`
"empirically verified" marker are reused from that document.

| | Meaning |
|---|---|
| **P0** | Does not run / crashes immediately |
| **P1** | Runs but produces silently wrong or unreproducible results |
| **P2** | Correct today but fragile; blocks reuse or extension |
| **P3** | Maintainability, duplication, hygiene |

---

## 1. Summary

The three code commits on this branch do exactly what their messages say, and the fourth
(`4968194`) is the plan they implement. **Every claim in all three commit messages was
re-run and held.** No regressions were introduced. This is a clean, well-scoped increment
and is good to merge.

**Verdict: approve.** The findings below are seven P2/P3 follow-ups and one new P1 that the
original plan missed — none of them block the merge, and all of them are cheaper to fix now
while the context is fresh.

The important caveat is about *coverage*, not correctness: Phase 1 is not finished. Step 1
made the modules importable, but `--help` still crashes on three of the four training
scripts, the dataset files are absent, and the shipped config still builds a
zero-parameter model and reports a loss on it. **Nothing can be run end-to-end yet.**

### The four commits

| Commit | Contents | Assessment |
|---|---|---|
| `4968194` | `devdocs/merged_analysis.md` — 743-line review + 6-phase plan | Sound. Spot-checked ~15 of its findings against the current code; all still accurate. |
| `ba8d8d8` | Phase 1 step 1: import-time CUDA, `scheduler verbose`, classifier head | Correct. Closes §2.1, §2.2, §2.3. |
| `410b6eb` | `requirements.txt` → `pyproject.toml` + `uv.lock`; Python 3.13 | Correct. Closes §2.5. |
| `d9bd58a` | Vendored Ranger 20.4.11; dropped `torchsummary` and dead `ranger21` | Correct. Closes the rest of §2.5. |

---

## 2. Verification log

Everything in this section was executed, not read. Full commands and raw output are in
Appendix B.

### 2.1 Import-time CUDA is genuinely fixed **[V]**

```
$ for m in src.train src.train_folds src.train_classifier src.train_without_valset; do python -c "import $m"; done
src.train                (no output)
src.train_folds          (no output)
src.train_classifier     (no output)
src.train_without_valset (no output)
```

All four import on a machine with no CUDA device. Previously all four raised
`RuntimeError: No CUDA GPUs are available`. `grep` confirms **zero** remaining
`set_device`, `verbose=`, `torchsummary` or `ranger21` occurrences anywhere under `src/`.

### 2.2 The classifier fix is correct end-to-end **[V]**

This was the only change with real numerical consequences, so it was checked as a shape
problem, not a diff:

| Step | Before | After |
|---|---|---|
| `init_model_classification(classes=…)` | `2` → output `(B, 2)` | `1` → output `(B, 1)` |
| `criterion(output, ground_truth.unsqueeze(1))` (`train_classifier.py:298`) | shape mismatch — raises on current torch, broadcast silently on old torch | `(B,1)` vs `(B,1)` — matches `BCEWithLogitsLoss` |
| Predicted label | `sigmoid(x).int()` → **every value < 1.0 became 0** | `(sigmoid(x) > 0.5).int()` |

The head is consistent all the way down: `FullyConnectedClassifier` (`src/models/layers.py:176`)
already defaults to `classes=1`, so `classes=1` is the shape the module was written for.
Both read sites were fixed together (`train_classifier.py:310`, `miscellany.py:425`), so
training-time and post-hoc evaluation now agree.

The commit message's claim that `ranger21` was unreachable is **true**: all three scripts
offer only `--optimizer {adam, sgd, ranger, adamw}` (`train.py:54`, `train_folds.py:55`,
`train_classifier.py:54`).

### 2.3 The vendored Ranger is a faithful copy **[V]**

The one risky edit in `d9bd58a` is the rewrite of the tensor ops, because a wrong `alpha`
vs `value` keyword changes trained weights *silently*. Each conversion was checked against
upstream semantics:

| `src/optimizers/ranger.py` | Form | Correct? |
|---|---|---|
| `:148` | `exp_avg_sq.mul_(β2).addcmul_(grad, grad, value=1-β2)` | ✅ `value=` is right for `addcmul_` |
| `:150` | `exp_avg.mul_(β1).add_(grad, alpha=1-β1)` | ✅ `alpha=` is right for `add_` |
| `:171` | `p_data_fp32.add_(p_data_fp32, alpha=-wd*lr)` | ✅ |
| `:177` | `p_data_fp32.addcdiv_(exp_avg, denom, value=-step_size*lr)` | ✅ `value=` is right for `addcdiv_` |
| `:180` | `p_data_fp32.add_(exp_avg, alpha=-step_size*lr)` | ✅ |
| `:190` | `slow_p.add_(p.data - slow_p, alpha=self.alpha)` | ✅ |
| `:143` | `grad.add_(-grad.mean(...))` | ✅ single-tensor form, no scalar — unchanged from upstream |

It then steps under torch 2.15 with `-W error::UserWarning` and raises nothing (the only
warning that appeared came from my own `float()` in the test harness, not the optimizer).
License and upstream commit SHA are pinned in the file header — good.

### 2.4 The uv migration works as documented **[V]**

`uv lock --check` passes; all 12 declared dependencies resolve in `.venv`; and
`uv run python src/train.py --help` resolves `from src.…` imports correctly — the
`sys.path.append(...)` at `src/train.py:3` is what makes the README's command work, so the
Setup section is accurate as written.

---

## 3. Findings on the new code

All are P2/P3. None blocks the merge.

### 3.1 [P3] `optimizer_loading()` keeps two dead parameters

`src/utils/models.py:180-185` still declares `num_epochs` and `num_batches_per_epoch`,
which existed **only** to feed the removed `ranger21` branch. All three callers still
compute and pass them (`train_classifier.py:144` passes `num_batches_per_epoch=len(train_loader)`,
which forces the train loader to be built before the optimizer).

**Fix.** Drop both parameters and the three call sites' kwargs. Cheapest fix in this
document; do it before the next commit touches this file.

### 3.2 [P2] `optimizer_loading()`'s `else` silently substitutes SGD

`src/utils/models.py:195-196` — an unrecognized optimizer name trains with SGD and logs
nothing. This is the same failure class as §3.1 of `merged_analysis.md` (misconfiguration
that looks like a result). Argparse `choices` mask it today, but the JSON config path
(`arguments.__dict__ = json.load(f)`) bypasses argparse entirely, so `"optimizer": "rangr"`
would train SGD and be recorded in the config as Ranger.

**Fix.** `raise ValueError(f"Unknown optimizer {optimizer!r}; choose from …")`. Same fix
belongs on the loss loader (`models.py:218-221`), which currently `print()`s and `sys.exit()`s.

### 3.3 [P3] Vendored Ranger ignores its own `use_gc` flag (inherited)

`src/optimizers/ranger.py:142` applies gradient centralization whenever
`grad.dim > self.gc_gradient_threshold` — `self.use_gc` (`:80`) is stored and printed
(`:85-90`) but **never read in `step()`**. So `Ranger(..., use_gc=False)` still centralizes.

This is **faithful to upstream**, not a regression, and the default is `use_gc=True`, so
behaviour matches the paper. Flagged because a future reader will reasonably assume the
flag works.

**Fix.** Add a `# NB: upstream bug — use_gc is not honoured in step(); kept for fidelity`
comment rather than silently diverging from the vendored version.

Two related hygiene notes on the same file: it `print()`s in `__init__` (`:85-90`) and in
`__setstate__` (`:93`), which writes to stdout outside the logging system that every
experiment redirects to `execution.log`. Consider routing through `logging` — but that is a
divergence from upstream, so note it in the header's modification list if changed.

### 3.4 [P2] The classifier fix is still batch-size-1 only

`train_classifier.py:310-311` and `miscellany.py:425` index `[0][0]` / `ground_truth[0]`,
so with `batch_size > 1` validation scores **only the first sample of each batch** and
`accuracy_score` is computed over that subset. The shipped config uses `batch_size: 1`, so
the published numbers are unaffected, but the flag is exposed and silently lies.

The fix touched exactly these lines and could have been made batch-correct at no extra cost:

```python
probs = torch.sigmoid(output).detach().cpu().numpy().ravel()
gts  += ground_truth.detach().cpu().numpy().ravel().astype(int).tolist()
outs += (probs > 0.5).astype(int).tolist()
```

**Fix.** Either apply the above, or assert `data_loader.batch_size == 1` in `step()` so the
constraint is enforced instead of assumed.

### 3.5 [P2] Old classifier checkpoints will not load, and nothing says so

The output layer changed from 2 logits to 1, so any `classes=2` checkpoint from before
`ba8d8d8` raises `RuntimeError: size mismatch for classifier.Out.weight` on
`load_state_dict`. `merged_analysis.md` §2.3 records this; the README and a commit-visible
note do not. Anyone resuming a published run hits it cold.

**Fix.** One line in the README (or a `CHANGELOG.md`) naming the breaking change, plus a
clear error in `load_checkpoint` (`models.py:152`) that says "this checkpoint was
trained with a 2-logit head; retrain" instead of the raw size-mismatch traceback.

### 3.6 [P3] `pyproject.toml` relies on implicit non-package detection

There is no `[build-system]` and no `[tool.uv] package = false`. It works — `uv sync`
installs only the dependencies and never tries to build the repo — but that is uv's
fallback, not a stated intent. Since `src/` is imported via a `sys.path` hack rather than
as an installed package, say so explicitly:

```toml
[tool.uv]
package = false
```

### 3.7 [P3] `.venv` is not byte-identical to `uv.lock`

`uv sync --locked` reports it *would* swap `nvidia-cusparselt-cu13==0.8.1`. Cosmetic
(platform-wheel selection), but it means "I ran `uv sync --locked`" is not quite
"my environment equals the lockfile". Worth one `uv sync --locked` to settle.

---

## 4. New finding — not in `merged_analysis.md`

### 4.1 [P1] `BraTS_dataset.py:40` unconditionally reads the BRATS2020 mapping

`merged_analysis.md` §6.1 correctly reports that this file is not in the repo. It does not
report that the read is in the **wrong place**, which is a second, independent bug:

```python
# src/dataset/BraTS_dataset.py
39   # Mapping
40   mapping = pd.read_csv("./../datasets/BRATS2020/TrainingData/name_mapping.csv")  # <-- unconditional
41   mapping = mapping[['BraTS_2020_subject_ID', 'Grade']]
42   mapping.replace({"Grade": {"HGG": 1, "LGG": 0}}, inplace=True)
43   name_grade = dict(zip(mapping.BraTS_2020_subject_ID, mapping.Grade))
44
45   # Splitting the path into train_path, val_path and test_path
46   if "BRATS2021" in str(path_images):
...
53       mapping = pd.read_csv(f"{path_images}/name_mapping.csv")
```

Three consequences:

1. **BRATS2020 runs read the same file twice** — once CWD-relative (`:40`) and once from the
   already-resolved `path_images` (`:53`). The two can disagree if the CWD is not `src/`.
2. **BRATS2021 runs crash on a file they never use.** `BraTS_Dataloader.py:91` guards
   `if self.has_ground_truth and '2021' not in str(patients_path)` and sets `grade = ""`
   otherwise, so `name_grade` is dead for 2021 — yet a BRATS2021-only setup dies with
   `FileNotFoundError` on the BRATS2020 CSV. The dataset is unusable without an unrelated
   dataset present.
3. It ignores `path_images`, which was resolved two lines above (`:34`) and is asserted to
   exist (`:35`), and it is CWD-relative — §6.3 again, but this instance is load-bearing
   rather than merely inconvenient.

**Fix.** Move the read into the `else` branch at `:52` and derive `name_grade` from the same
`mapping` frame that `:53` already loads:

```python
else:
    mapping = pd.read_csv(path_images / "name_mapping.csv")
    name_grade = dict(zip(mapping.BraTS_2020_subject_ID, mapping.Grade))
    name_grade = {k: {"HGG": 1, "LGG": 0}.get(v, v) for k, v in name_grade.items()}
    train_path, val_path, test_path = train_test_val_split_BraTS_2020(...)
```

Then pass `name_grade=None` on the 2021 path and make `Brats` assert it is present when
`has_ground_truth` and the split is 2020, so a future wiring mistake raises instead of
yielding `torch.tensor(None)`.

Fold into §6.1 / §6.3 when those steps are taken.

---

## 5. What still blocks a run

Re-confirmed against the current tree — these are the plan's own open items, unchanged:

| Blocker | Evidence | Plan item |
|---|---|---|
| `--help` crashes on 3 of 4 scripts | `UnboundLocalError: cannot access local variable 'arguments'` at `train.py:88`, `train_folds.py:89`, `train_classifier.py:88`. Only `train_without_valset.py:32` reaches the help text. | §2.4 |
| No dataset, no split file | `datasets/BRATS2020/` and `datasets/BRATS2021/` contain only `.gitkeep`; `name_mapping.csv` absent | §6.1 |
| Shipped config builds an **empty model** | `arguments_experiment.txt` sets `"architecture": "nnUNet2021"`; `init_model_classification` does not handle it, falls to `models.py:105-106` → `model = torch.nn.Module()` + `assert "…"` (`assert True`) → training proceeds on a zero-parameter model and reports a loss | §3.1 |
| `inference.py` destroys output on import | module-level body; `shutil.rmtree` at `inference.py:36` and `:41` | §6.4 |
| No LICENSE, no tests, no CI | no `LICENSE*`, no `test/`/`tests/`, no `.github/` | §6.6, §6.9 |
| Reruns crash on `os.mkdir` | `train.py:118`, `train_folds.py:141`, `train_classifier.py:118`, `train_without_valset.py:59`, `miscellany.py:159` | §3.4 |

The empty-model row is the one to worry about: it is reachable with the repository's own
committed config, and it produces a plausible-looking loss curve.

## 6. Recommended next step

**Step 2 of the plan (§3.1, §3.2, §3.3 — ~1 h) before anything else.** It is the
highest value-per-line item remaining, and it closes the empty-model hole above.
Concretely:

1. Replace the three `assert "string"` sites (`models.py:62`, `models.py:106`,
   `miscellany.py:132`) with `raise ValueError(...)` listing valid options.
2. Add a `count_parameters(model) > 0` backstop in both `init_model_*` functions.
3. Parse `"None"` → `None` for `oversampling` at config load and validate against
   `{None, 'LGG', 'few_ET', 'both'}`.
4. Replace `type=bool` on `--postprocessing` with `BooleanOptionalAction`.
5. While in `models.py`: the §3.1/§3.2 cleanups from this document (dead optimizer kwargs,
   silent SGD fallback, silent loss fallback).

Then step 3 (§2.4) to make the CLI usable, and only after that is a debug training run
actually observable — which is the first point at which the remaining phases can be verified
rather than reasoned about.

⚠️ Unchanged from `merged_analysis.md` §8: re-running after steps 5, 7 and 8 **will move the
reported metrics**. Batch those, re-run the headline experiment once, record the corrected
table.

---

## Appendix A — What this review adds to `merged_analysis.md`

| Where | Nature |
|---|---|
| §4.1 here | New P1: the `name_mapping.csv` read is misplaced, not merely uncommitted. BRATS2021 runs are broken by a file they do not need. |
| §3.1 here | New P3: `optimizer_loading` kept two dead parameters after the `ranger21` removal. |
| §3.3 here | New P3: vendored Ranger does not honour `use_gc` (inherited from upstream). |
| §3.4 here | New P2: the classifier fix is batch-size-1 only. |
| §2.1–2.4 here | Empirical confirmation of §2.1–2.3 and §2.5 of the plan, which were partly marked read-only. |
| §3.6, §3.7 | Confirmations that the uv migration is correct but implicit. |

No finding in `merged_analysis.md` was contradicted.

## Appendix B — Commands run

```bash
# 2.1 imports (no GPU present)
for m in src.train src.train_folds src.train_classifier src.train_without_valset \
         src.utils.models src.utils.miscellany; do .venv/bin/python -c "import $m"; done
# -> all silent; src.inference -> FileNotFoundError from module-level code (see §5)

# leftovers
grep -rn "set_device\|verbose=\|torchsummary\|ranger21" src/ --include='*.py'   # -> no matches

# 2.2 CLI
.venv/bin/python src/train.py --help            # UnboundLocalError (train.py:88)
.venv/bin/python src/train_without_valset.py --help   # prints help

# 2.3 vendored optimizer, warnings as errors
.venv/bin/python -W error::UserWarning -c "
import torch, torch.nn as nn
from src.optimizers.ranger import Ranger
m = nn.Conv2d(2,3,3); o = Ranger(m.parameters(), lr=1e-3)
x = torch.randn(4,2,8,8); m(x).sum().backward()
for _ in range(3):
    o.zero_grad(); m(x).sum().backward(); o.step()
"                                              # -> steps cleanly

# 2.4 environment
uv lock --check                                # -> Resolved 79 packages
uv sync --locked --dry-run                     # -> would swap nvidia-cusparselt-cu13==0.8.1
env -u PYTHONPATH uv run --no-sync python src/train.py --help   # imports resolve

# deprecated-AMP check (torch 2.15): warns, does not fail
.venv/bin/python -c "
import warnings, torch
from torch.cuda.amp import autocast, GradScaler
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    with autocast(enabled=False):
        x = torch.randn(2,2) @ torch.randn(2,2)
    print('autocast(enabled=False) OK'); print([str(i.message)[:80] for i in w])
"
# -> OK, one deprecation warning: "`torch.cuda.amp.autocast(args...)` is deprecated.
#    Please use `torch.amp.autocast('cuda', ...)`. GradScaler() still constructs and enables.
```

Note for the plan: the deprecated `torch.cuda.amp` imports are still present in all four
training scripts. On torch 2.15 they warn but work, so this is a §6.8 P3, not a P0.
