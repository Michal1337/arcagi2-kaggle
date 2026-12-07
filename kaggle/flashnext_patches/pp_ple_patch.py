"""Let Qwen3.8-Flash-Next run with pipeline parallelism on stock vLLM 0.30 (the "each KV head once"
layout on L4x4: TP2 x PP2 instead of TP4, where TP4 > the 2 KV heads stores every head twice).

vLLM 0.30 refuses PP > 1 for any model with an n-gram PLE layer ("non-first pipeline ranks do not
receive the raw input_ids"), in two places: the config check and Qwen4ExpModelState. Flash-Next has
ONE PLE layer, layer 2 (ple_layer_ids [2]), which sits in the first pipeline stage; the PLE prefetch
only runs for layers that own a PLE module (_start_layer_ple_prefetch returns early otherwise), and
the n-gram context is built from req_states.all_token_ids, which every rank holds. So both checks
are narrowed to "a PLE layer outside the first pipeline stage" (vllm.distributed.utils.get_pp_indices,
the same split make_layers uses). The model's own PP path (hyperconnection materialised at the stage
end, deepstack on the first rank) is unchanged.

    python3 pp_ple_patch.py SITE_PACKAGES      (idempotent; keeps *.orig backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# PP_PLE_PATCH"
FIRST_STAGE = ("__import__('vllm.distributed.utils', fromlist=['get_pp_indices'])"
               ".get_pp_indices({layers}, 0, {pp})[1]")
EDITS = {
    "vllm/model_executor/models/config.py": [(
        "        if text_config.ple_layer_ids and parallel_config.pipeline_parallel_size > 1:\n",
        "        if text_config.ple_layer_ids and parallel_config.pipeline_parallel_size > 1 and (  "
        + MARK + "\n"
        "            max(text_config.ple_layer_ids) >= " + FIRST_STAGE.format(
            layers="text_config.num_hidden_layers", pp="parallel_config.pipeline_parallel_size")
        + "\n        ):\n",
    )],
    "vllm/models/qwen4_exp/nvidia/model_state.py": [(
        "        if vllm_config.parallel_config.pipeline_parallel_size > 1:\n",
        "        if vllm_config.parallel_config.pipeline_parallel_size > 1 and (  " + MARK + "\n"
        "            max(config.ple_layer_ids) >= " + FIRST_STAGE.format(
            layers="config.num_hidden_layers", pp="vllm_config.parallel_config.pipeline_parallel_size")
        + "\n        ):\n",
    )],
}


def main() -> int:
    site = Path(sys.argv[1])
    for rel, edits in EDITS.items():
        p = site / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        for old, new in edits:
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- not patched")
                return 1
            text = text.replace(old, new)
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
        p.write_text(text)
        compile(text, str(p), "exec")
        print(f"{rel}: patched ({len(edits)} edit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
