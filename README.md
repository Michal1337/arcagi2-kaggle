# ARC Prize 2026 — ARC-AGI-2

Workspace for the [ARC Prize 2026: ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
Kaggle competition. Goal: induce the transformation rule of each abstract-reasoning
task from a few input/output examples and predict the held-out test output(s).

- **Reward:** $700,000 · **Deadline:** 2026-11-02 · **Type:** code competition (offline notebook).
- **Metric:** per test input you submit two grids (`attempt_1`, `attempt_2`); the
  output is solved if *either* matches exactly. Score = fraction of test outputs solved.

## What runs

Qwen3.8-Flash-Next (NVIDIA's NVFP4 checkpoint, 160 routed experts pruned per layer) in our agentic session
harness, served by vLLM on Kaggle's 4 x L4 at TP2 x PP2. The submission kernel installs the arcagi3 vLLM runtime,
applies our serving patches, boots the server and runs one session per task until the 12-hour deadline.

## Layout

```
kaggle/flashnext_submission/   the submission kernel: build_kernel.py writes kernel.py (+ kernel-metadata.json)
kaggle/flashnext_probe/        probe.py: the tested helpers build_kernel.py copies into the kernel
kaggle/flashnext_l4_probe/     build_probe.py: the submission kernel as a 2-h Kaggle L4 probe on 40 eval tasks (tok/s,
                               preemptions, KV, MTP acceptance, memory, the pins' misses, the eval score)
kaggle/flashnext_patches/      the serving patches; registry.py lists every patch and the profiles (kaggle = the
                               shipped kernel's set, eval = the Eden eval runs); apply_patches.py applies a profile
kaggle/src_dataset/            the session harness (the Kaggle dataset majkel1337/arcagi-harness-src-v26)
scripts/eden/                  Eden: the eval launcher (fn_eval_submitb.sh -> fn_session_eden.sbatch), the serving
                               checks (crash_repro_eden.*), the expert-pruning loop, the MTP overlay converter
scripts/helios/                Helios: the same checks in the arm64 image (crash_repro_helios.sbatch), eval launcher
scripts/                       probes the checks run (kv_probe, decode_ckpt_probe, cache_hit_check, replay_gen, ...)
                               and kaggle_log_only.py (a kernel's stdout log in one API request)
tests/                         unit tests (tests/eden_*.py: GPU checks run by the sbatch scripts)
docs/                          test reports and references
```

Build and check the kernel:

```bash
cd kaggle/flashnext_submission && python build_kernel.py     # rewrites kernel.py from the tree
python -m pytest -q tests/test_flashnext_kernel.py tests/test_patch_registry.py
```

`tests/test_patch_registry.py` reads the shipped kernel's patch order, arcagi3 ids and serving switches and checks
that the `kaggle` profile matches them.

## History

Everything before the 2026-10-30 consolidation is kept as git tags: `archive/<branch>` for every former branch
(`archive/v27-dev` = the last dev line, `archive/submission-vNN` = each submitted kernel's branch,
`archive/harness-*` = the harness branches). `git checkout archive/<name>` restores any of them.

## Data

Downloaded with the Kaggle CLI into `data/raw/` (git-ignored):

```bash
kaggle competitions download -c arc-prize-2026-arc-agi-2 -p data/raw
unzip data/raw/arc-prize-2026-arc-agi-2.zip -d data/raw
```

| File | Contents |
|------|----------|
| `arc-agi_training_challenges.json` | 1000 training tasks (`train`/`test` pairs) |
| `arc-agi_training_solutions.json`  | ground-truth test outputs for training |
| `arc-agi_evaluation_challenges.json` | 120 evaluation tasks |
| `arc-agi_evaluation_solutions.json`  | ground-truth for evaluation (local scoring) |
| `arc-agi_test_challenges.json` | 240 hidden test tasks (no solutions) — what you submit on |
| `sample_submission.json` | submission format reference |

**Task JSON:** `{task_id: {"train": [{"input": grid, "output": grid}...], "test": [{"input": grid}...]}}`
where a `grid` is a 2D list of ints 0-9 (colors). Train has 2-10 demos; test usually 1 input.

> **The local `test_challenges.json` is a placeholder** (240 tasks, IDs disjoint
> from evaluation) with no real solutions. At notebook rerun it is swapped for the
> actual hidden test set. **Do all local validation on `evaluation` (120 tasks,
> with solutions); never tune on the test file.**

**Submission JSON:** `{task_id: [{"attempt_1": grid, "attempt_2": grid}, ...]}` — one entry per test input.
