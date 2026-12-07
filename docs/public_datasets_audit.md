# Public ARC puzzle-dataset audit — 2026-08-30

Scope: **pure puzzle datasets only** (input/output grids). Natural-language-description sets
(LARC, MC-LARC), human-behavior logs (H-ARC, ARCTraj, arc_agi_2_human_testing), and ARC-AGI-3
agent environments are out of scope. NVARC SDG and our own SDG are audited separately — this
document covers the third option: everything public.

Method: four parallel research sweeps (LLM-synthetic corpora / procedural generators /
community sets / 2025–26 releases). Items marked **[measured]** were verified at the
ID- or content-hash level (cloned repos, hashed all train+test IO pairs per task), not
taken from READMEs.

---

## 1. Ground truth: the ARC-1 ↔ ARC-2 leakage map [measured]

Content-hash comparison of fchollet/ARC-AGI (400 train + 400 eval) vs arcprize/ARC-AGI-2
(1000 train + 120 public eval):

- **ARC-2 public train absorbs 767 ARC-1 tasks**: 392/400 ARC-1-train (391 same-ID, 1 renamed
  `40853293`) + 375 ARC-1-eval pair-identical + 1 more with a modified pair set.
  Only 233 ARC-2 training tasks are new content.
  ⇒ *"seeded from ARC-1 eval" is NOT leakage for this competition* — 94% of ARC-1-eval is
  official ARC-2 training data.
- **6 of the 120 ARC-2 public-eval tasks are verbatim ARC-1 public-eval tasks**:
  `0934a4d8, 136b0064, 16b78196, 981571dc, aa4ec2a5, da515329`.
  Training on the full ARC-1 eval set = direct 5% contamination of local eval-120.
- **26 ARC-1 tasks vanished from ARC-2 public entirely** (absent by name AND content) —
  plausibly moved to semi-private/private eval. Treat as radioactive:
  - 18 from ARC-1 eval: `08573cc6, 1e97544e, 3ed85e70, 477d2879, 47996f11, 4aab4007,
    55783887, 604001fa, 67b4a34d, 79fb03f4, 903d1b4a, 929ab4e9, af22c60d, c663677b,
    ca8f78db, e66aafb8, e95e3d8e, f4081712`
  - 8 from ARC-1 train (all mosaic/symmetry-inpainting types — suspicious pattern):
    `0dfd9992, 29ec7d0e, 3631a71a, 73251a56, 9ecd008a, a3df8b1e, c3f564a4, dc0a314f`

**DO-NOT-TRAIN list = 6 recycled + 26 vanished = 32 task IDs (content-level, any derived
generator/regeneration counts too).** The safe ARC-1 subset is exactly the 767 already inside
ARC-2 train.

**Our blend verified clean**: `scripts/serialize_sft.py` builds the real tier from
`data/raw/arc-agi_training_challenges.json` only; no ARC-1-eval pull exists in the repo.

Also [measured]: **zero exact IO-pair matches vs ARC-2 eval-120 and ARC-1 eval-400 across all
18 non-official datasets in the neoneye collection** (exact-match only; rule-level not tested;
semi-private/private unverifiable by anyone).

---

## 2. Procedural generators (the strong tier)

### ARC-GEN (Google) — the headline item ★
- https://github.com/google/arc-gen · arXiv:2511.00162 · **Apache-2.0**, actively maintained
  (v1.0.0 Jan 2026; ARC-AGI-2 expansion 2026-03-25).
- **900 hand-written mimetic generators** [measured, file-by-file]: 400 ARC-1-train +
  328 ARC-1-eval + 172 new-in-ARC-2-train. **891/900 inside ARC-2 public train;
  intersection with eval-120 = 0.** The 9 outsiders are ⊂ the vanished-26 → drop them
  (exact ID diff at download time).
- "Mimetic" = explicitly tuned to match each original task's grid-size/color/pair-count
  distribution (the paper positions this against RE-ARC's documented distribution drift).
  Google-QA'd, `generate`/`validate` CLI, parameterized generators.
- Pre-generated dump **ARC-GEN-100K** (Kaggle `arcgen100k/the-arc-gen-100k-dataset`,
  Apache-2.0): 250/task over the A1-train-400 only. **The other 500 generators have no dump —
  we run the Python ourselves** (better anyway: volume + distribution control).
- Verdict: **2.25× RE-ARC's coverage incl. 172 genuinely-new ARC-2 task families, zero eval
  contact, permissive license. Top candidate for the external tier.**

### RE-ARC (Hodel)
- https://github.com/michaelhodel/re-arc · MIT · frozen (last commit Feb 2025, no v2
  expansion, issue asking for one went nowhere). 400 A1-train generators, 400k-pair dump
  (1000/task, difficulty metrics), up to ~10k/task fresh.
- Known minor verifier bugs (issues #13/#14, partially fixed). Distributional drift vs
  originals documented by the ARC-GEN paper. Already in our external tier (July decision)
  and already QA-scored: **d→eval 0.316 — best clean style match we've measured**.
- reasoning-gym (open-thought) ships a deterministic seed-controlled port (`ReArcDataset`)
  if reproducible sampling matters.
- Verdict: keep, but ARC-GEN supersedes it for coverage; using both = two independent
  authors' input distributions for overlapping rules (diversity, NVARC used RE-ARC).

### ARC-TGI (Omega-Reasoning, KDD 2026)
- https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory · arXiv:2603.05099 ·
  **Apache-2.0 (verified directly — an earlier report of CC BY-NC-SA was wrong).**
- Human-validated task-family generators, LLM-drafted then hand-refined over 14 months, each
  with `create_task()` (unlimited resampling) + input/transformation **reasoning-chain
  templates** (unique among all sources). Current repo [measured]: 286 A1-train + 15 A1-eval
  + 55 A2-train + **11 A2-EVAL** + ~180 ARC-Mini (novel elementary).
- **LEAKAGE: the 11 `ARC-AGI-2/Eval` generators re-implement public eval-120 tasks**
  [measured by ID intersection]: `0934a4d8, 135a2760, 136b0064, 142ca369, 1818057f,
  195c6913, 1ae2feb7, 20270e3b, 221dfab4, 291dc1e1, 3e6067c3` — drop that folder entirely.
  The 15 A1-eval generators are all inside ARC-2 train → safe.
- Verdict: **highest quality-per-task; +55 A2-train families beyond ARC-GEN's coverage style,
  plus ~180 novel Mini families. Use minus the Eval folder.**

### neoneye (Simon Strandgaard) family
- **tama**: 50 human-reviewed categories × 20 = 1000 tasks, MIT, "big-grid" difficulty pitched
  between ARC-1 and ARC-2; **some grids up to 64×100 violate 30×30** → filter. (ironbar used
  the 50; TRM-TTA paper cites it.) Windows checkout trap: 120 files fail on filename length.
- **simon-arc-combine-v212** (+588 sibling HF datasets): procedural per-transform sets, MIT;
  rows are RLE-text for his tiny-LM but carry an `arc_task` field with full ARC JSON →
  recoverable. Small per-version; union many for volume. Activity stopped Nov 2024.
- **arc-bad-prediction** (HF, Jan 2025): wrong-prediction pairs — not SFT data, but directly
  relevant to the **denoiser/verifier** line.
- **diva**: 1200 tasks but 1–2 px grids — toy.

### Small/toy procedural (collection-audited, all 0 exact eval overlap [measured])
| set | n | verdict |
|---|---|---|
| 1D-ARC | 901 (18 cats) | widths 7–93 violate 30-cap; MIT; marginal (we have the tier already) |
| arc_1d (optozorax) | 738 | 1×12 grids, MIT, reverse-engineered 1D-ARC gens |
| ARC_synthetic_extend | 419 | MIT, ≤26×26, 1 known-unsolvable task |
| Sequence_ARC | 25 | Apache-2.0, 1×N |
| Sort-of-ARC | 20 | **license unknown** → skip |
| PQA (curated) | 70 | Gestalt-principle tasks, ARC-compatible grids, **license unspecified** → skip |
| IPARC | 600 | 15×15/4-color morphology chains, ~5/600 human-solvable — **off-distribution, exclude** |
| synth_riddles | 53 (~310k full) | author: "majority are garbage" — skip |
| arc-dataset-bad | 2 | intentional counter-examples — exclude |

---

## 3. LLM-generated static corpora

### BARC / ARC-Heavy (Li et al. 2024, arXiv:2411.02272)
- HF `barc0` org, **MIT**. Raw puzzle repos (grids directly extractable from `examples`):
  - `200k_HEAVY_gpt4o-description-gpt4omini-code_generated_problems` (= ARC-Heavy, 2×~100k jsonl, 6.2 GB)
  - `100k-gpt4-description-...` and `100k-gpt4omini-description-...` (~103k each)
  - "ARC-Potpourri" is the training *mixture* (~400k), not a repo.
- Generation: 160 hand-written seed programs for **A1-train tasks only** → GPT-4/4o-mini remix
  descriptions (~5 seeds/row, `seeds` field) → code → execute+filter. No A1/A2-eval seeding.
- Weaknesses: concept diversity bottlenecked by 160 seeds; 4–59 examples/row; some grids up to
  48×108; no cross-dedup; **ironbar measured only small gains** (9.2% BARC-only vs 12.8%
  combined). NVARC used it as an SDG *source*, not directly.
- **Trap:** `transduction_formatted_test_time_finetune_for_evaluation` is built from ARC-1
  EVAL for TTT — never in a training mix (contains the 6 recycled + 18 radioactive).
- **QA-SCORED 2026-08-31 [measured]** (downloaded to Helios `$S/arcagi/arc_heavy/`, job
  21455144; per-puzzle CSVs in `results/metrics/arc_heavy_*.csv`, table in
  `results/metrics/style_comparison_v2.txt`):
  - True size: **199,728 rows** (95,273 + 104,455) — the paper's ~200k was right, HF's 139k
    estimate was a partial-conversion artifact.
  - Clean on hard defects: 0 contradictions, 0 exact eval-pair contamination, ~1% malformed
    (mostly >30×30 grids), ~1% constant-output.
  - **trivial_rule 13.4% / 8.2% per file (~19k puzzles, 89% of them plain colormaps)** — by
    far the worst trivial fraction of any corpus we've scored (NVARC 0.4–1%, ARC-GEN 3%).
  - **Internal duplicates 5.6% / 6.0%** under the D8×recolor canonical hash.
  - palette_agreement shift 0.63/0.48 — the same demos-disagree-on-colors disease we
    localized in NVARC.
  - Style: grids 10×10–13×13, ~3 colors → **d→eval 0.592/0.574, d→train 0.255/0.311** —
    ARC-1-train-flavored, the eval-far end of the large corpora. Per-puzzle atypicality fine
    (median ~0.5) — individually ARC-like, collectively small/simple.
  - Verdict: usable as a **concept-diversity tier after filtering** (drop trivial+dups+
    oversized ⇒ ~170k), not as a style anchor; consistent with ironbar's "small gain" result.

### SOAR (Flowers/Inria, ICML 2025)
- HF `julien31/soar_arc_train_5M` (~2.75M rows, parquet, MIT). Programs + grids from
  evolutionary search + hindsight relabeling over **A1-train only**.
- **Killer caveat: synthetic tasks reuse A1-train input grids verbatim — only outputs are
  new.** Near-zero input diversity; program-synthesis flavored. Low value for our
  transduction SFT; possible value if we ever want program data.

### GIFARC (GIST, 2025)
- HF `DumDev/gif_arc`, CC-BY-4.0. Seeded from GIFs (no ARC eval contact by construction),
  BARC-style rows. **Availability gap: paper claims 10k tasks; the HF upload holds 1,614
  rows** (rest view-only on their site). Style drifts "analogy-themed". Marginal.

### NVIDIA Nemotron pair (Mar 2026) — traces, not puzzles
- `Nemotron-SFT-ARC-AGI-v1`: 207k/67k verified agentic traces (9 open models), CC-BY-4.0,
  eval IDs blacklisted — but **NVARC-seeded, so NVARC's rule-level eval seeding propagates**
  (ID blacklists don't remove it). Out of scope for grid SFT; relevant only if we want traces.
- `Nemotron-RL-ARC-AGI-v1`: ~10.5k rows, license "pending legal review" → unusable.

### mindware/arc-agi-mega (MindsAI, Nov 2025) — AVOID
- ~97M rows / 134 GB, license "other". The official ARC Prize 2025 report states their model
  was "pretrained on the public evaluation set and synthetic data"; the card makes no
  decontamination claim. **Contaminated until proven otherwise; not worth the audit cost.**

### Watch list
- Oliveira et al. (arXiv:2603.06590): 27.08% semi-private via a 2.3M-task v2-targeted
  synthetic pipeline — **no code/data released yet**; would be the largest non-NVIDIA
  v2 corpus if it ships.
- `lbn32/arc-steps` (TraceViT, Jul 2026): 1.3M records with grids + intermediate-state traces
  built on ARC-GEN v1+v2 gens + RE-ARC, CC-BY-4.0. Grids extractable; since it's ARC-GEN-based
  the leakage profile should match ARC-GEN's (verify IDs at download).
- Kaggle community bundles (`russcore/arc-generator-bundle`, `zhenlisak/...bank`): unaudited
  provenance; the zhenlisak bank merges ARC-TGI and presumably inherits its 11 eval
  generators. Prefer upstream sources.

---

## 4. Human-authored small sets (~380 tasks, all clean [measured])

| set | n | license | style d→eval (July QA) | note |
|---|---|---|---|---|
| ConceptARC | 160+16 minimal | MIT | 0.606 | hand-designed from scratch; 3 test inputs/task; use neoneye `_v2` fixes (3 upstream bugs) |
| Mini-ARC | 149 | Apache-2.0 (collection) | 0.897 | all 5×5; style outlier — concept value only |
| tama (human-reviewed) | 1000 (50 fam) | MIT | not scored | between ARC-1/2 difficulty; filter >30×30 |
| arc-community | 23 | **unspecified** | — | Kilcher et al. 2022 |
| dbigham | 21 | MIT | — | |
| nosound | 9 | DbCL | — | |

(ConceptARC/Mini-ARC already in the July external-tier decision; unchanged.)

## 5. Explicitly excluded
LARC / MC-LARC (NL descriptions); H-ARC, ARCTraj, `arcprize/arc_agi_2_human_testing`
(behavior logs, no new puzzles); ARC-AGI-3 (interactive); ARChitects 2025 checkpoints
(trained on ARC-1+2 public **eval** sets — poison for local eval); Kaggle eval-solution
mirrors folded into blends; IPARC/synth_riddles/Sort-of-ARC/PQA per §2 table; omni-arc
(repo 404 — 285 programs never published); ARChitects' own synthetic experiment
(~150 tasks, judged failed, unreleased).

---

## 6. What changed since the July blend decision, and the shortlist

July external tier = NVARC-clean ids + mini-ARC + RE-ARC + ConceptARC. New/unaudited since:

1. **ARC-GEN 900** — NEW (v2 expansion Mar 2026). Zero eval contact, mimetic, Apache-2.0,
   172 new A2-train families + 328 A1-eval families beyond RE-ARC. *Action: run generators
   (e.g. 100–250/task ≈ 90–225k pairs), drop the 9 outsider gens, score with
   scripts/score_corpus.py + eval-seed scan.*
2. **ARC-TGI minus Eval folder** — NEW. +55 A2-train families with reasoning templates,
   ~180 Mini families, unlimited resampling, Apache-2.0. *Action: sample + score.*
3. **BARC ARC-Heavy raw** — known since 2024, never scored by us. The only large static corpus
   with genuinely new input grids. *Action: download raw jsonl, score, decide vs our SDG
   (the original "better BARC" bet from the rule-bank plan).*
4. **tama** — small but curated, big-grid style (eval-like direction). *Action: cheap to score.*
5. Skip: SOAR (recycled inputs), GIFARC (1.6k available, style drift), mega (contaminated),
   Nemotron pair (traces / license), toy sets.
6. Hygiene now enforced everywhere: the **32-task do-not-train list** (§1) applies to any
   source that regenerates ARC-1 content (ARC-GEN outsiders, BARC TTT repo, any Kaggle blend).

Priority order for the QA pass: **ARC-GEN → ARC-TGI → BARC → tama** — after scoring, the
transfer ablation (SFT arm vs our-SDG arm at equal tokens) stays the decider, per the
rule-bank plan.
