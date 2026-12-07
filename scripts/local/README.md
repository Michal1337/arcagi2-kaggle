# Eval runs and expert pruning on the RTX PRO 6000 server

The Eden eval (`scripts/eden/fn_session_eden.sbatch`) on our own server (4 x RTX PRO 6000 Blackwell 96 GB, SM120, no
slurm), and the arcagi3 pruning method on top of it. Plan (user 2026-10-30): **2 clean runs without quantization, 2
runs with quantization, then pruning** in iterations.

## What a run is

Same as the eval references (`fn_eval_submitb.sh` defaults, `h100x2` layout):
- **Tasks:** eval-120 (`data/raw/arc-agi_evaluation_*.json`).
- **Server:** one TP2 server on a GPU pair, so two runs at a time on the four GPUs. 16 sessions, 7200 s per task,
  64k context (`--max-model-len 139264`), MTP 3, Marlin MoE.
- **Harness:** `kaggle/src_dataset/scripts/eval_session.py`, fixed schedule, thinking sampling (T 0.6), final feedback.
- **Duration:** Eden's H100 pairs took 3.7-4.3 h per run. Ours is unmeasured: the first run tells.
- **Score:** the sum over tasks of solved / total test outputs (pass@2), out of 120. Run-to-run noise is ~3 points,
  so use 2 runs per arm.

`progress.py` scores live from the per-task traces, and `status` says where a run is.

## The two arms

| arm | weights | KV | what it answers |
|---|---|---|---|
| `noq` | only the checkpoint's own formats: NVFP4 routed experts on Marlin W4A16 (BF16 activations), every projection / dense / LM head / vision BF16, MTP experts block FP8 (drafts only) | BF16 (`--kv-cache-dtype auto`) | the model's score without any of our quantization (the repo's "PURE recipe") |
| `q` | the eval references' stack (`--profile eval --add fullstack` = "fsvq8arq8"): attention / GDN / dense INT8 g128 on Marlin W8A16, 96k-id LM head INT8, FP8 draft head, INT8 vision, INT8 all-reduce numerics (TP2) | INT K5/V6 (`VLLM_ARC3_QSA_KV_INT=5,6,1`) | what our quantization costs; the base the pruning builds on |

- **Both arms:**
  - all 512 experts, no mask (`nvidia512`);
  - the indexer's K cache FP8 (as the PURE recipe kept it);
  - `VLLM_ARC3_SM120_GEMM=0` (Eden's parity setting);
  - `kernel_report_patch` on: the vLLM log names each quantized layer's kernel.
- **SM120 never ran this stack** (Marlin W8A16 / FP4-Marlin MoE / online INT8): read the kernel report of the first
  run.
- **The checkpoint must be NVIDIA's** (`nvidia/qwen3-8-flash-next-nvfp4`, BF16 projections). arcagi3's
  `hf-mixed-mtp-nvfp4` stores the attention / GDN projections as offline FP8 W8A8 and cannot give the `noq` arm.

## Setup (CPU only, once)

```bash
source ~/arc3/arcagi/scripts/local/env.sh
$ARCAGI/scripts/local/setup.sh venv data      # harness venv, eval-120 (Kaggle CLI, ~/.kaggle token)
$ARCAGI/scripts/local/setup.sh model          # NVIDIA's checkpoint, ~124 GB into $AMODEL (checks the free disk)
$ARCAGI/scripts/local/setup.sh check          # patch both arms (+ stats) into scratch copies; CHECK OK
```

## Runs

Each run needs a GPU pair: production Gemma must be paused (it holds GPUs 0-3 at TP4).

```bash
S=$ARCAGI/scripts/local
# smoke first (2 tasks, 10 min each): the server comes up, the harness talks to it, the kernels are the expected ones
A_LIMIT=2 A_BUDGET=600 A_CONC=2 setsid nohup $S/eval.sh smoke_q q 0,1 > /dev/null 2>&1 < /dev/null &
# round 1: no quantization
STATS=1 setsid nohup $S/eval.sh noq_a noq 0,1 > /dev/null 2>&1 < /dev/null &
STATS=1 setsid nohup $S/eval.sh noq_b noq 2,3 > /dev/null 2>&1 < /dev/null &
# round 2: quantized (also pruning step 0: their router stats choose step 1)
STATS=1 setsid nohup $S/eval.sh q_a q 0,1 > /dev/null 2>&1 < /dev/null &
STATS=1 setsid nohup $S/eval.sh q_b q 2,3 > /dev/null 2>&1 < /dev/null &
python3 $S/progress.py                         # every run: tasks done, score, hours, status lines
$S/stop.sh NAME GPUS                           # stop a run
```

- **Outputs:** `$AOUT/runs/NAME/` holds:
  - `status`;
  - `vllm.log` (KV size, kernel report, throughput);
  - `shard_0.{json,log}`;
  - `traces/`;
  - with `STATS=1`, `rstats.pt` (+ `.start.pt`, `.snaps/`);
  - `rt/` (the patched vllm copy).
- **Ports:** 18300 + the pair's first GPU.

## Pruning (arcagi3's method, decided 2026-10-30)

- **Ranking:** router mass (the sum of the renormalized top-10 weights an expert got), per layer.
- **Allocation:** global, in blocks of 32 experts per layer. A greedy pass takes the block with the least share of its
  layer's mass.
- **No specialist guard.**
- **Iterations:**
  - 3072 experts per step (the same KV as 64 per layer);
  - each step is chosen only from the previous step's eval stats;
  - 2 runs per step;
  - stop when the score drops beyond the noise.
- **The mask stays a router mask here** (`ARC_EXPERT_MASK`, all weights loaded), so the stats keep original expert
  ids and `masks.py --prev` needs no renumbering.

```bash
M=$AOUT/masks; mkdir -p $M      # (apy: env.sh's runtime python with torch, CPU)
# step 1 from the q runs (unpruned, quantized: the served precision)
apy $S/prune/masks.py --stats $AOUT/runs/q_a/rstats $AOUT/runs/q_b/rstats --total 3072 --out $M/s1.json --json-report $M/s1.rep.json
python3 $S/prune/to_arc_mask.py $M/s1.json $M/s1_arc.json
STATS=1 setsid nohup $S/eval.sh s1_a q 0,1 $M/s1_arc.json > /dev/null 2>&1 < /dev/null &
STATS=1 setsid nohup $S/eval.sh s1_b q 2,3 $M/s1_arc.json > /dev/null 2>&1 < /dev/null &
# step 2 from step 1's runs (+3072 on top of s1)
apy $S/prune/masks.py --prev $M/s1.json --stats $AOUT/runs/s1_a/rstats $AOUT/runs/s1_b/rstats --total 3072 --out $M/s2.json
apy $S/prune/compare.py masks $M/s2.json $M/s1.json      # nesting / overlap
```

- **The prune tools** (`prune/rstats.py`, `masks.py`, `compare.py`) are copied from arcagi3, where the decision
  tables live: per layer beats uniform at every size, and the guard is off.
- **The KV figures `masks.py` prints use arcagi3's constants** (`--mib-per-expert 2.453 --bytes-per-token 11320`: a
  96 GB TP1 server). Kaggle's are different (per GPU at TP2 x PP2 with EP; ~0.53 GB per GPU per 16 experts per layer,
  `build_kernel.py`). Pass Kaggle's numbers when they matter.
- **Checks worth keeping from this repo's own loop** (`scripts/eden/prune_loop.sh`):
  - each new set contains the previous one (`compare.py masks`);
  - the masked experts get 0% of the routing in the next run's stats;
  - `degrade_check.py`-style mangled / junk / loop counts against the unpruned references.

## Open before shipping a per-layer mask to Kaggle

- **`expert_prune_patch` (load-time, Kaggle) accepts only one count for every layer** (`config.num_experts` is one
  number). A per-layer allocation needs that patch extended: per-layer FusedMoE size, gate rows, the EP filter.
  Alternatively, load-prune the per-layer minimum and router-mask the rest, which frees memory only for the minimum.
- **EP2 needs an even kept count per layer.** Blocks of 32 satisfy that. `prune_balance.py` reorders for EP after
  the drops are chosen.
- **PP2: Kaggle's KV pool is set by the tighter stage** (stage 1 = layers 0-24 at `VLLM_PP_LAYER_PARTITION=25,23`). A
  global allocation that prunes mostly one stage's layers buys little unless the layer split is re-tuned. Make the
  allocation stage-aware, or re-balance the split.
- **The MTP draft's experts stay out of it.** They live in the NVFP4 overlay's 384-expert id space
  (`mtp_nvfp4_convert.py --drop`), are judged on acceptance only, and are already pruned 512 -> 384.

## 2026-11-01: 2-submit, its pruning chain, the 500k reruns, the Kaggle plan

All runs 64k, quant weights, INT KV unless noted; scores per 120 tasks at a 200k token budget.

- **2-submit** (`eval.sh` `A_SUBMITS=2`): 111.00 / 106.17 / 101.33 against single submit's 101.11 (mean).
- **The 2-submit pruning chain** (3072 experts per step, each from the previous step's three runs' router stats;
  `prune/q2mask.sh`): s1 109.50 / 98.50 / 103.50, s2 99.83 / 99.33 / 97.33, s3 106.50 / 102.50 / 100.67. Its s3 mask
  is `kaggle/flashnext_patches/prune_t9216_s3_q2chain.json` (9216 pruned, 96-288 per layer; 2.40% of the routings,
  1.92% of the mass in its sample). The pushed `prune_t9216_s3eq_qc.json`: 100.00 / 105.83 / 99.00; s3 + singleton
  (`ROUTE_SINGLE=0.12`): 98.17 / 96.50 / 100.33. Its s2.5, `prune_t7680_s25_q2chain.json` (s2 + 1536 from the s2
  runs' stats: 7680 pruned, 64-256 per layer, inside the s3; no EP order): on the v29 layout (24/24, TP2 x PP2, EP2)
  0.91 / 1.06 GiB more weights per stage-1 / stage-2 GPU than `prune_t9216_s3eq_qc` -> KV pin ~7.011e9 (2,077,023
  tokens, ~65k per session at 32).
- **MTP acceptance over a whole run** (`analysis/accstat.sh`): 2.77-2.82 with INT KV at every prune level, 2.73-2.75
  with NVFP4 KV. `eval.sh`'s "mean acceptance length" averages the last 30 log intervals only (the run's tail), and its
  "preemptions" also sums a timestamp metric.
- **The 500k reruns** (`rerun500/`): every finished run's 200k-capped tasks at 500k under the run's own config. First
  7 jobs (21 runs, 144 sessions): half finished under 200k the second time; the sessions that ran past 200k won +0.44
  per run, 2-submit ones past 250k ~0; two tasks (abc82100, e12f9a14) took 77% of the tokens past 200k.
- **The Kaggle plan** (`rerun500/r5plan.py`, 13.85M tokens per 120 tasks): 2-submit pass 1 + single-submit repeats
  beats 2x single submit by +2.0 to +4.6; 2-submit repeats tie. A 300k cap on both passes: +0.2 / +0.7 / +0.4 (tasks
  0 / 20 / 40% harder), more than on pass 1 or the repeats alone -> `kaggle_session_run.py --submits 2 --budget-tokens
  300000`; capped tasks are not repeated; TAIL_ORDER unchanged.
- **KV** (`analysis/kvdump.py`, `kvagg.py`): ~68-74k KV per session at 64k context in every config; s3 (3.35M) at 32
  sessions peaks at 64-69%, 2-submit unpruned at 20 sessions at 96-99%.

```bash
R=$ARCAGI/scripts/local/rerun500      # its state (ids/, queue, runs/, lanes.log): ~/arc3/rerun500
python3 $R/r5ids.py                                   # ids/RUN.json: each finished run's capped tasks
R5_DRY=1 bash $R/rerun500.sh r5_x 1 clean_a clean_b   # a job's shared server config, nothing started
setsid nohup bash $R/r5lane.sh WAIT_RUN 1 > /dev/null 2>&1 < /dev/null &   # GPU 1 runs the queue's jobs
python3 $R/r5sum.py                                   # per source run: @200k vs @500k
python3 $R/r5dump.py > host.json                      # on each host; then r5ana.py / r5plan.py / r5ends.py *.json
```

## Files

| file | what |
|---|---|
| `env.sh` | paths, defaults, the two arms (`arm_config`), `start_server` / `stop_server` |
| `setup.sh` | venv / data / model / check (CPU) |
| `eval.sh` | one eval run (patched runtime copy, server, harness, score) |
| `stop.sh` | stop a run |
| `progress.py` | live and final scores |
| `prune/` | `rstats.py`, `masks.py`, `compare.py` (from arcagi3), `to_arc_mask.py` (the mask in this repo's schema), `q2mask.sh` (one chain step's mask) |
| `rerun500/` | the 500k reruns: `r5ids.py`, `rerun500.sh` (one job), `r5lane.sh` (a GPU lane over the queue), `r5sum.py`; their analysis `r5dump.py`, `r5ana.py`, `r5plan.py`, `r5ends.py` |
| `analysis/` | `ens.py` / `ens2.py` (ensembles), `strat.py` (Kaggle plan simulations), `firstcut.py` (tokens to the first submit), `accstat.sh` (whole-run MTP acceptance), `kvdump.py` / `kvagg.py` (KV and token use) |
| `../../kaggle/flashnext_patches/router_stats_patch.py` | the router statistics (`ARC_ROUTER_STATS`, group `stats`) |
