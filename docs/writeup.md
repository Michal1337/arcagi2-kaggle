# 8th Public Place Solution Writeup

Thank you to the ARC Prize Foundation and Kaggle for organizing the competition.

Like many others, I started by attempting to improve last year's winning NVARC approach. Surprisingly, even after using the newer Qwen3.5-9B and scaling the dataset size to 10M puzzles, it stalled at the same ~30 LB as the original solution. After those difficulties, I decided to switch to an agentic approach with Qwen3.8-Flash-Next, where I immediately saw good progress, and decided to pursue that direction till the end of the competition.

## 1. Solution Summary

The solution can be split into 3 main parts:

1. **Harness Engineering.** The model is given a persistent workspace where it is tasked with writing a ```transform(grid)``` function that must reproduce each training example to be accepted as an answer.
2. **Model Quantization and Pruning.** The model is NVIDIA's NVFP4 checkpoint with 160 of the 512 routed experts per layer pruned, chosen by router mass on the evaluation runs. The projections, the LM head and the vision tower are INT8, and the KV cache is integer K5/V6, so 28 sessions share 2.00M KV tokens, about 71k each.
3. **Inference Optimization.** vLLM runs TP2 × PP2 on the four L4 GPUs with MTP speculative decoding. INT8 all-reduce, top-k sampling without gathering all logits, and prefix caching across turns brought throughput to about 700 tok/s across the 28 sessions.

![Graphical abstract](graphical_abstract.png)

## 2. Harness

The harness is a persistent sandbox with ```notes.md```, used to preserve context over compactions. Each Python script has the training pairs and test inputs preloaded, along with standard Python libraries and a small custom ```gridlib``` package. The task itself is passed in the first user message: every training input and output and every test input as digit rows with row and column numbers.

### 2.1 Tools

I tried to design the tools in a way that minimizes the repetitive work the model would need to do on its own in each session, for example ```run_programs```, which allowed the model to easily see the differences between the programs it came up with.

| Tool | What it does |
|---|---|
| `run_python` | Runs code in a fresh process with the training pairs, the test inputs and a small grid library preloaded. |
| `write_file`, `edit_file` | Writes a file, or replaces one exact match in it. |
| `test_program` | Runs a program's `transform` on every training pair. For each pair it reports a match, a shape mismatch, or the number of correct cells with the wrong cells listed and a map of where they are, plus anything the program printed. |
| `run_programs` | Runs up to two programs on the test inputs and shows the outputs, or the cells where the two programs disagree. |
| `submit` | Submits a program file as the answer. It is accepted only if it reproduces every training pair and does not hard-code a grid. |
| `notes` | Appends an entry to `notes.md`, or rewrites the whole file. |
| `view_image` | Shows a rendered grid. |

### 2.2 Context Compaction

When the context passes 64k tokens, the harness compacts it in three steps. First, it tells the model that the conversation will be compacted after this turn and asks it to rewrite `notes.md`: the rule as it understands it, the facts it measured, the ideas it ruled out, the readings still open, what each of its files does, and its next step. Then the harness drops the oldest turns and keeps the newest whole turns, with their reasoning, up to about 38k tokens. Finally, it appends a summary of where the model stands: its notes, its files, the latest check of each program and its accepted answers.

```
Before Compaction: [system prompt] [task message] [turn 1] [turn 2] ... [turn 14] [notes request] [notes turn]
After Compaction:  [system prompt] [task message] [one-line compaction note] [turn 10] ... [turn 14] [notes request] [notes turn] [summary]
```

I've experimented a lot with different compaction approaches, starting with the simpler approach of just dropping the earliest turns up to a context fraction. That approach scored similarly to the notes one, but sessions used about 20% more tokens. What made the current approach work for me was keeping the reasoning of the notes turn across compactions. Surprisingly, I found that the notes turn's reasoning was even more important to the model than the actual rewritten notes.

### 2.3 Gridlib

```gridlib``` is a small custom numpy-only library that is pre-imported in every script. It finds objects, regions and lines in a grid, lists the cells that differ between two grids, prints grids and their summaries with row and column numbers, applies rotations and reflections, and renders grids as images. While I didn't see any score difference with or without it, the sessions with it used about 6% fewer tokens, so I decided to keep it.

### 2.4 1-submit and 2-submit versions

The harness has two modes:
- In 1-submit mode, the first accepted submission ends the session.
- In 2-submit mode, the first accepted submission does not end the session. The harness asks the model for a different reading of the task, and a second distinct accepted submission ends it.

To be honest, I did most of my development with the 2-submit version of the harness, believing that a 2nd pass over all 240 tasks would be impossible with the limited time. I thought that the 2-submit version was a good way to boost the score for a small token cost. Only in the last 1-2 weeks, when I got good enough tok/s, did I switch to the 1-submit version, since ensembling 2 independent sessions gave a significant score increase.

| Configuration | Score (of 120) | Tokens per task |
|---|---|---|
| 1-submit, one run (n=2) | 100.4 | 74k |
| 2-submit, one run (n=19) | 104.1 | 76k |
| Two 1-submit runs pooled (n=1) | 110.5 | 148k |

### 2.5 How I improved the harness

Apart from the standard A/B testing by score and Claude analysing the traces for issues, I did one interesting thing I would like to share. After every local session, the harness asked the model the following questions:

> *... One last question, about the harness rather than the puzzle ...*
> *1. What worked well – what helped you most, and how?*
> *2. What hindered you – what was missing, slow, confusing or misleading? Where did you lose the most turns, and was the harness part of the reason?*
> *3. What would you change or add (tools, helpers, observations, instructions) to solve puzzles like this one better?*
> *4. How would you prefer the grids formatted, so you read positions and structure without mistakes?*

While Qwen is a weaker model than Claude and doesn't see the bigger picture/whole context of the competition, it always gave me some hints on what to test next or whether my change was going in a good direction. Here are a few of its suggestions:

| Suggestion | Answers asking for it |
|---|---|
| Spaced cells under a number for every column | 75 of 117 |
| Run candidate programs on the test inputs and compare them | 62 of 120 |
| Keep hypotheses across compactions | 60 of 120 |
| Zoom, ticks and overlays on images | 55 of 120 |
| Variables that persist between `run_python` calls | 47 of 120 |
| A richer `test_program` report | 43 of 110 |
| A way to decide between readings that all pass the training pairs | 38 of 110 |
| A per-row list of non-background cells | 38 of 117 |

Unfortunately, implementing its requests didn't always improve the score, often even decreasing it. But I have to admit that a few finer implementation details came from its suggestions.

## 3. Serving

The model is served with a patched vLLM on four L4 GPUs in a TP2 × PP2 topology, running 28 sessions at once from a shared KV pool of 2.00M tokens at about 700 generated tokens per second on average.

| Part | Configuration |
|---|---|
| Model | NVIDIA's NVFP4 checkpoint of Qwen3.8-Flash-Next with 352 of 512 routed experts per layer. The FP8 n-gram table and the input embeddings sit in pinned host memory. |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20, the highest reasoning effort, and at most 32,768 output tokens per turn. |
| Drafter | The model's MTP layer, with experts in NVFP4 pruned to 384 and an FP8 draft head over a 32k vocabulary. 3 draft tokens per step, about 2.8 accepted. |
| Engine | vLLM with my patches, TP2 × PP2 with a 25/23 layer split, and expert parallelism within each GPU pair. |
| Precision | Integer K5/V6 KV cache for the attention layers, INT8 W8A16 projections, an INT8 LM head cut to 96k tokens, and an INT8 vision tower. |
| Concurrency | 28 sessions sharing 2.00M KV tokens, about 71k each. |

I pruned the experts iteratively in batches of 64 per layer. Each step ran two evaluation runs with the current mask, measured every expert's router mass on that traffic, and removed the experts with the lowest mass, so each step saw the routing of the already pruned model. After each step I checked the runs for signs of degradation: garbled tool names, repetition loops and junk characters. At 192 removed, the score dropped and the first junk characters appeared, so the last step removed only 32 more, giving 160 from the routing measured at 128.

At the end of the competition, I tried to prune an adaptive number of experts per layer, with early layers being pruned less and later layers more. This let me get to a mean of 192 experts pruned per layer without signs of degradation. Unfortunately, I wasn't able to use it in my final submission.

### 3.1 Patches

The final submission applies 32 patches to the vLLM build: 23 written for this competition and 9 ported from my ARC-AGI-3 patch set (the integer KV cache, faster router top-k kernels and a few smaller fixes). The most important ones:

| Patch | What it does |
|---|---|
| Integer KV cache | Stores attention keys in 5 bits and values in 6 bits. |
| Expert pruning | Removes the 160 least-used routed experts in every layer and orders the rest to balance the two GPUs of each pair. |
| INT8 weights | Weight-only INT8 for the attention and dense projections, the LM head (cut to 96k tokens) and the vision tower. |
| MTP under TP2 × PP2 | Runs the 3-token drafter across both pipeline stages, keeps each request's linear-attention state separate, and splits the draft head over the GPUs. |
| Exact top-k sampling | Each GPU takes the top-k of its share of the vocabulary, and only those are gathered instead of all logits. |
| Prefix caching across turns | Checkpoints the linear-attention state every 128 tokens of a reply and pins the system prompt, so the next turn resumes at the end of the reply instead of recomputing it. |
| Pipeline balance | Splits the decode requests evenly between the two pipeline stages. |
| INT8 all-reduce | Sends large prefill all-reduces between the GPUs in INT8 with per-group scales. |

## 4. LB History

| Change | Public LB |
|---|---|
| Best fine-tuned model: Qwen3.5 on synthetic and real ARC data, with test-time training | 29.58 |
| First Qwen3.8-Flash-Next agent | 42.92 |
| MTP speculative decoding under pipeline parallelism | 52.50 |
| Rewritten prompt, temperature 0.6, decode balance across the pipeline stages | 62.08 |
| A notes turn before every context compaction, more tok/s work | 68.19 |
| Prompt rewrite and the integer KV cache | 71.81 |
| 352 experts, INT8 projections, 24 sessions (+17% tok/s) | 75.56 |
| 1-submit with a second pass of fresh sessions, NVIDIA checkpoint with iterative pruning, prefix caching across turns, 28 sessions | 78.89 |
