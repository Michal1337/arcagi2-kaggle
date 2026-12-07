"""MTP for REAP-448 Flash-Next on several GPUs (the arcagi3 runtime's qwen4_exp MTP draft; TP2 x PP2 on L4x4).

Two problems in vllm/models/qwen4_exp/nvidia/mtp.py (vLLM nightly e9757321 + the arc3 overlay):
1. REAP-448 (boristown / lee-chang-93 "Qwen3.8-Flash-Next-NVFP4-REAP-k448") pruned the 48 main layers to
   448 routed experts and set config num_experts = 448, but kept the MTP head's 512 (mtp.layers.0.mlp.experts
   0..511 + a 512-row router, block FP8). The draft is built from a copy of the same config -> 448 experts
   -> the head cannot load. Fix: in _make_draft_vllm_config, size the DRAFT's own text config (the fresh
   ModelConfig SpeculativeConfig builds for method=mtp, from which Qwen4ExpDecoderLayer builds the draft
   MoE) from the checkpoint's MTP expert ids (model.safetensors.index.json; VLLM_MTP_NUM_EXPERTS or
   ARC_MTP_NUM_EXPERTS override); ARC_MTP_TOPK=<k> sets the draft's routed experts per token -- acceptance only). The vllm_config the draft's __init__ receives carries the TARGET's text
   config -- never touched (refused if the two are one object). The REAP authors' sitecustomize.py
   (huggingface.co/lee-chang-93/Qwen3.8-Flash-Next-NVFP4-REAP-k448) overrides the same draft config.
2. The 32k draft vocabulary (VLLM_QWEN4_EXP_DRAFT_VOCAB: drafts argmax over 32k LM-head rows instead of
   248k, ~8x fewer LM-head bytes per draft step) requires an unsharded LM head (tp_size 1). With TP > 1
   every rank holds one vocab shard: each rank copies the draft rows it owns, an all-reduce (sum, zeros
   elsewhere) gives every rank the full ~32k x hidden copy (~160 MB BF16), and drafting stays local
   (use_local_argmax_reduction already returns get_top_tokens() as final ids). Ranks without the LM head
   (non-last pipeline stages) skip it.

    python3 mtp_tp_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# MTP_TP_PATCH"
REL = "vllm/models/qwen4_exp/nvidia/mtp.py"

HELPER = '''

def _arc_mtp_num_experts(draft_vllm_config, target_vllm_config) -> None:  ''' + MARK + '''
    """Size the draft's MoE from the checkpoint's MTP expert ids (REAP prunes only the main layers)."""
    import os as _os
    import re as _re

    config = draft_vllm_config.model_config.hf_text_config
    n = _os.environ.get("VLLM_MTP_NUM_EXPERTS") or _os.environ.get("ARC_MTP_NUM_EXPERTS")
    if not n:
        try:
            index = json.loads(
                Path(draft_vllm_config.model_config.model, "model.safetensors.index.json").read_text()
            )
            ids = {
                int(m.group(1))
                for key in index["weight_map"]
                for m in [_re.search(r"mtp\\.layers\\.\\d+\\.mlp\\.experts\\.(\\d+)\\.", key)]
                if m
            }
            n = max(ids) + 1 if ids else None
        except (OSError, ValueError, KeyError):
            n = None
    shared = config is target_vllm_config.model_config.hf_text_config
    k = _os.environ.get("ARC_MTP_TOPK")   # (acceptance-only: the draft's routed experts per token)
    if k and int(k) != getattr(config, "num_experts_per_tok", None):
        if shared:
            raise RuntimeError("MTP_TP_PATCH: the draft shares the target's text config object")
        logger.info("Qwen4Exp MTP draft: top-%s routed experts (main layers: top-%s)", k, config.num_experts_per_tok)
        config.num_experts_per_tok = int(k)
    if not n or int(n) == getattr(config, "num_experts", None):
        return
    if shared:
        raise RuntimeError("MTP_TP_PATCH: the draft shares the target's text config object")
    logger.info("Qwen4Exp MTP draft: %s routed experts (main layers: %s)", n, config.num_experts)
    config.num_experts = int(n)


def _arc_draft_head_fp8(head) -> None:  ''' + MARK + '''
    """ARC_DRAFT_HEAD_FP8=1: the draft-vocabulary head's rows as FP8 with per-row scales through Marlin W8A16 (the
    drafts are argmax picks the target verifies -> acceptance only). Scales rounded UP onto the BF16 grid first: Marlin
    keeps them in BF16 (fp8_scale_bf16_patch's reason). The BF16 copy is dropped."""
    import os as _os

    head._arc_fp8 = None
    if _os.environ.get("ARC_DRAFT_HEAD_FP8") != "1":
        return
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_fp8_layer_for_marlin

    w = head.weight
    n, k = w.shape
    fmax = torch.finfo(torch.float8_e4m3fn).max
    scale = (w.float().abs().amax(dim=1) / fmax).clamp(min=1e-12)
    scale = ((scale.view(torch.int32) + 0xFFFF) & -0x10000).view(torch.float32)
    layer = nn.Module()
    layer.weight = nn.Parameter((w.float() / scale[:, None]).clamp(-fmax, fmax).to(torch.float8_e4m3fn).t().contiguous(),
                                requires_grad=False)
    layer.weight_scale = nn.Parameter(scale, requires_grad=False)
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    layer.orig_dtype = w.dtype
    layer.logical_widths = [n]
    prepare_fp8_layer_for_marlin(layer, size_k_first=True, input_dtype=None)
    head._arc_fp8 = (layer, n, k)
    head.weight = None
    logger.info("Qwen4Exp draft head: %d rows FP8 W8A16 (Marlin, per-row scales)", n)


def _arc_draft_select(head, logits):  ''' + MARK + '''
    """The draft ids from the head's logits. ARC_DRAFT_HEAD_SPLIT=1 (head._arc_split set): this TP rank holds 1/world of
    the draft rows; its best (logit, global row) pair goes through one small all-gather and every rank takes the global
    best -- the first maximum, i.e. the lower rank on a tie = the replicated head's argmax order."""
    split = getattr(head, "_arc_split", None)
    if split is None:
        return head.token_ids[logits.argmax(dim=-1)]
    from vllm.distributed import tensor_model_parallel_all_gather

    rank, per, ids_all = split
    val, idx = logits.float().max(dim=-1)
    both = torch.stack([val, (idx + rank * per).float()], dim=-1).contiguous()     # [tokens, 2]
    every = tensor_model_parallel_all_gather(both, dim=-1)
    every = every.view(every.shape[0], -1, 2)                                       # [tokens, world, (logit, row)]
    best = every[..., 0].argmax(dim=-1)
    rows = every.gather(1, best[:, None, None].expand(-1, 1, 2))[:, 0, 1].long()
    return ids_all[rows]


def _arc_draft_logits(head, hidden_states):  ''' + MARK + '''
    if head._arc_fp8 is None:
        return F.linear(hidden_states.to(head.weight.dtype), head.weight)
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import apply_fp8_marlin_linear

    layer, n, k = head._arc_fp8
    return apply_fp8_marlin_linear(input=hidden_states.to(layer.orig_dtype), weight=layer.weight,
                                   weight_scale=layer.weight_scale, workspace=None, size_n=n, size_k=k, bias=None)

'''

EDITS = [
    # 5. (2026-10-21, user: "also need to test the fp8 heads") ARC_DRAFT_HEAD_FP8=1: the draft-vocabulary head FP8
    #    W8A16 (GCP L4 bench: 32k rows at 12 rows 660 -> 327 us per draft, 3 per step on stage 2) -- acceptance only
    ("            \"weight\", lm_head_weight.index_select(0, token_ids), persistent=False\n"
     "        )\n",
     "            \"weight\", lm_head_weight.index_select(0, token_ids), persistent=False\n"
     "        )\n"
     "        _arc_draft_head_fp8(self)  " + MARK + "\n"),
    ("        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n"
     "        return self.token_ids[logits.argmax(dim=-1)]\n",
     "        logits = _arc_draft_logits(self, hidden_states)  " + MARK + "\n"
     "        return _arc_draft_select(self, logits)\n"),
    # 4. the draft's own embedding in pinned host memory like the target's (--cpu-offload-params embed_tokens):
    #    on the last PP stage it cannot share the target's (that lives on stage 0), and as a plain
    #    VocabParallelEmbedding it cost ~0.64 GiB per stage-2 GPU (Eden 1820458: 18.72 vs 16.64 GiB).
    ("        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)\n",
     "        from .model import select_input_embedding_method  " + MARK + ": pinned host like the target's\n"
     "\n"
     "        self.embed_tokens = VocabParallelEmbedding(\n"
     "            self.vocab_size, self.hidden_size,\n"
     "            quant_method=select_input_embedding_method(vllm_config),\n"
     "        )\n"),
    # 3. the draft is ONE stage: vLLM builds it only on the last pipeline rank, but its forward asked the global
    #    PP group whether it is the first rank (False there) and waited for intermediate tensors that never come
    #    (Eden 1820450: "assert intermediate_tensors is not None"). Embedding + layer + head all run here.
    ("        if get_pp_group().is_first_rank:\n"
     "            assert hidden_states is not None\n",
     "        if True:  " + MARK + ": the draft runs as one stage on the last PP rank\n"
     "            assert hidden_states is not None\n"),
    # 1. the helper, before the draft model classes
    ("\nclass Qwen4ExpMultiTokenPredictor(nn.Module):\n",
     HELPER + "\nclass Qwen4ExpMultiTokenPredictor(nn.Module):\n"),
    # 1b. applied to the draft's own config when its vllm_config is made (before the layers are built)
    ("    draft_vllm_config.quant_config = draft_quant_config\n"
     "    return draft_vllm_config\n",
     "    draft_vllm_config.quant_config = draft_quant_config\n"
     "    _arc_mtp_num_experts(draft_vllm_config, vllm_config)  " + MARK + "\n"
     "    return draft_vllm_config\n"),
    # 2. the draft vocabulary over a vocab-sharded LM head
    ("        if \"lm_head.weight\" not in loaded_weights:\n",
     "        if isinstance(self.lm_head, PPMissingLayer):  " + MARK + ": no LM head on this stage\n"
     "            return\n"
     "        if \"lm_head.weight\" not in loaded_weights:\n"),
    ("        if (\n"
     "            not isinstance(self.lm_head.quant_method, UnquantizedEmbeddingMethod)\n"
     "            or self.lm_head.tp_size != 1\n"
     "        ):\n",
     "        if not isinstance(self.lm_head.quant_method, UnquantizedEmbeddingMethod):  " + MARK + "\n"),
    ("        token_ids = load_draft_vocab_token_ids(path, self.config.vocab_size)\n"
     "        self.draft_vocab_head = Qwen4ExpDraftVocabHead(\n"
     "            self.lm_head.weight.detach(), token_ids\n"
     "        )\n",
     "        token_ids = load_draft_vocab_token_ids(path, self.config.vocab_size)\n"
     "        if self.lm_head.tp_size == 1:\n"
     "            self.draft_vocab_head = Qwen4ExpDraftVocabHead(\n"
     "                self.lm_head.weight.detach(), token_ids\n"
     "            )\n"
     "        else:  " + MARK + ": gather the draft rows from the vocab shards\n"
     "            from vllm.distributed import tensor_model_parallel_all_reduce\n"
     "\n"
     "            weight = self.lm_head.weight.detach()\n"
     "            shard = self.lm_head.shard_indices\n"
     "            ids = token_ids.to(weight.device)\n"
     "            mine = (ids >= shard.org_vocab_start_index) & (ids < shard.org_vocab_end_index)\n"
     "            rows = torch.zeros(ids.numel(), weight.shape[1], dtype=weight.dtype, device=weight.device)\n"
     "            rows[mine] = weight.index_select(0, ids[mine] - shard.org_vocab_start_index)\n"
     "            rows = tensor_model_parallel_all_reduce(rows)\n"
     "            if __import__(\"os\").environ.get(\"ARC_DRAFT_HEAD_SPLIT\") == \"1\":  " + MARK + ": 1/world of the rows each\n"
     "                from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size\n"
     "\n"
     "                world, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()\n"
     "                align = Qwen4ExpDraftVocabHead.ROW_ALIGNMENT\n"
     "                per = -(-ids.numel() // (world * align)) * align\n"
     "                pad = per * world - ids.numel()\n"
     "                ids_all = torch.cat([ids, ids[-1:].expand(pad)])\n"
     "                rows = torch.cat([rows, rows[-1:].expand(pad, -1)])\n"
     "                self.draft_vocab_head = Qwen4ExpDraftVocabHead(\n"
     "                    rows[rank * per:(rank + 1) * per].contiguous(), torch.arange(per, device=rows.device)\n"
     "                )\n"
     "                self.draft_vocab_head.token_ids.copy_(ids_all[rank * per:(rank + 1) * per])\n"
     "                self.draft_vocab_head._arc_split = (rank, per, ids_all)\n"
     "                logger.info(\"Qwen4Exp draft head split: TP rank %d of %d holds draft rows [%d, %d) of %d\",\n"
     "                            rank, world, rank * per, (rank + 1) * per, ids.numel())\n"
     "            else:\n"
     "                # the head over the gathered rows: row i <-> ids[i] (Qwen4ExpDraftVocabHead's padding)\n"
     "                self.draft_vocab_head = Qwen4ExpDraftVocabHead(rows, torch.arange(ids.numel()))\n"
     "                self.draft_vocab_head.token_ids.copy_(\n"
     "                    torch.cat([ids, ids[-1:].expand(self.draft_vocab_head.token_ids.numel() - ids.numel())])\n"
     "                )\n"),
]


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for old, new in EDITS:
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched:\n{old[:120]}")
            return 1
        text = text.replace(old, new)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched ({len(EDITS)} edits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
