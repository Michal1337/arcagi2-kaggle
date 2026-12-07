"""FP8 for the dense BF16 GEMMs of Flash-Next that online_fp8_attn_patch leaves alone, quantized while the weights
load (no new checkpoint). Only when the server runs with ARC_ONLINE_FP8_DENSE=1 (everything below) or =mtp (only the MTP
drafter's linears, its final mixer included: answer-neutral, the target model verifies every draft token), =hc (only the
target model's hyper-connection mixers) or =se (only its shared experts) -- the last two for the 2026-10-18 bisect;
unset, nothing changes.

QC 2026-10-12 (Eden eval-120, =1): 102.67 / 100.33 vs the baselines' 104.06 mean, the same 4 tasks lost in both runs
-> =1 is not used. 2026-10-18: ARC_ONLINE_FP8_DENSE_MARLIN=1 = the same layers weight-only (Marlin W8A16) -- the speed
package (Marlin projections + this) lost 5.8 on eval-120; the per-part evals need the dense half on its own. Offline (fp8_error_check): per-channel weight scales would not help (FP8 is floating point); the
hyper-connection inject rows carry the largest error (up to 6.5% vs 3.75% for the layers already FP8), from one
per-token activation scale over 4 streams whose norm weights differ up to 6x. =mtp leaves the target model as it was.

The L4 decode profile (2026-10-11, v8, TP2 x PP2) after the PP stall fix: with the routed experts 4-bit and the
attention / GDN projections FP8 (online_fp8_attn_patch), the BF16 GEMMs left are ~5.8 ms of stage 1's ~44 ms step
and ~11 ms of stage 2's: per layer 6 small skinny GEMMs (the attn and mlp hyper-connections' down+inject and up
projections, the shared expert's gate_up and down) + 2 (router, shared-expert gate), on stage 2 also the lm_head and
the MTP layer. At decode they read weights, so FP8 halves their bytes. This patch takes:
    *.(attn|mlp)_hyper_connection.input_mix_weight_down_block_inject / input_mix_weight_down / input_mix_weight_up
    *.mlp.shared_expert.gate_up_proj / down_proj
    mtp.*  qkv_proj / o_proj / in_proj_qkvz / out_proj / gate_up_proj / down_proj / fc_embedding / fc_hidden
          (the MTP layer is in neither the checkpoint's exclude list nor its quantized layers: modelopt leaves it
          BF16; a cheaper draft only moves the acceptance rate, never an answer)
and keeps BF16: the routers (mlp.gate), the shared-expert gates, the final hyper_connection_mixer, in_proj_ba, the
lm_head and the draft-vocabulary head. Same method as the attention patch: vLLM's Fp8PerTensorOnlineLinearMethod
(per-tensor weight scale, dynamic per-token activations).

Two edits:
  modelopt.py: before the mixed-precision config's exclude check, a hook returns the online FP8 method for those
      prefixes (excluded ones -- hyper-connections, shared experts -- and the MTP layer's, which are not excluded).
      Independent of online_fp8_attn_patch's edit (applies before or after it).
  hyperconnection.py: the hyper-connection linears are built with quant_config=None (never asked); with the switch
      they get the model's quant config, so the hook above sees them. Their merged down+inject projection is padded
      from 324 to 336 rows by a shard nothing loads (`_input_mix_padding`): online processing materializes those
      rows uninitialized and a per-tensor scale takes their max, so they are zeroed before quantization.

    python3 online_fp8_dense_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_dense backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ONLINE_FP8_DENSE_PATCH"

MODELOPT = "vllm/model_executor/layers/quantization/modelopt.py"
MODELOPT_ANCHOR = "        # Excluded layers\n        if self.is_layer_excluded(prefix):\n"
MODELOPT_HOOK = ("        _arc_dense = _arc_fp8_dense_method(layer, prefix)  " + MARK + "\n"
                 "        if _arc_dense is not None:\n"
                 "            return _arc_dense\n")
MODELOPT_HELPER = '''

''' + MARK + ''': online FP8 for the dense BF16 GEMMs (kaggle/flashnext_patches/online_fp8_dense_patch.py)
_ARC_FP8_DENSE_RE = __import__("re").compile(
    r"(\\.(attn|mlp)_hyper_connection\\.(input_mix_weight_down_block_inject|input_mix_weight_down|input_mix_weight_up)"
    r"|\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)"
    r"|(^|\\.)mtp\\.(.*\\.)?(qkv_proj|o_proj|in_proj_qkvz|out_proj|gate_up_proj|down_proj|fc_embedding|fc_hidden"
    r"|input_mix_weight_down_block_inject|input_mix_weight_down|input_mix_weight_up))$")
_ARC_FP8_MTP_RE = __import__("re").compile(r"(^|\\.)mtp\\.")
_ARC_FP8_HC_RE = __import__("re").compile(r"_hyper_connection\\.")   # (2026-10-18 bisect: =hc / =se)
_ARC_FP8_SE_RE = __import__("re").compile(r"\\.shared_expert\\.")
_ARC_FP8_DENSE_CLS = []


def _arc_fp8_dense_method(layer, prefix):
    mode = __import__("os").environ.get("ARC_ONLINE_FP8_DENSE")
    if mode not in ("1", "mtp", "hc", "se") or not isinstance(layer, LinearBase):
        return None
    if not _ARC_FP8_DENSE_RE.search(prefix) or (mode == "mtp" and not _ARC_FP8_MTP_RE.search(prefix)):
        return None
    if mode in ("hc", "se") and (_ARC_FP8_MTP_RE.search(prefix) or
                                 not (_ARC_FP8_HC_RE if mode == "hc" else _ARC_FP8_SE_RE).search(prefix)):
        return None   # =hc: the target model's hyper-connection mixers only; =se: its shared experts only
    if not _ARC_FP8_DENSE_CLS:
        from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod

        class ArcDenseFp8OnlineLinearMethod(Fp8PerTensorOnlineLinearMethod):
            """Fp8PerTensorOnlineLinearMethod; a hyper-connection down+inject's never-loaded pad rows zeroed first.
            ARC_ONLINE_FP8_DENSE_MARLIN=1: these layers (only) through the weight-only Marlin kernel (W8A16), whatever
            kernel the attention / GDN projections get."""

            def create_weights(self, layer, *args, **kwargs):
                super().create_weights(layer, *args, **kwargs)
                if __import__("os").environ.get("ARC_ONLINE_FP8_DENSE_MARLIN") == "1":
                    from vllm.model_executor.kernels.linear.scaled_mm.marlin import MarlinFP8ScaledMMLinearKernel
                    self.fp8_linear = MarlinFP8ScaledMMLinearKernel(
                        self.fp8_linear.config, ["weight", "weight_scale", "input_scale", "input_scale_ub"])
                    self.use_marlin = True

            def process_weights_after_loading(self, layer):
                widths = getattr(layer, "logical_widths", None) or []
                if (not getattr(layer, "_already_called_process_weights_after_loading", False)
                        and getattr(layer, "_arc_pad_rows", False) and len(widths) == 3):
                    layer.weight.data[sum(widths[:2]):].zero_()
                super().process_weights_after_loading(layer)

        _ARC_FP8_DENSE_CLS.append(ArcDenseFp8OnlineLinearMethod)
    if prefix.endswith("input_mix_weight_down_block_inject"):
        layer._arc_pad_rows = True
    return _ARC_FP8_DENSE_CLS[0]()
'''

HC = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"
HC_OLD = "quant_config=None,"
HC_NEW = "quant_config=_arc_hc_quant_config(),  " + MARK
HC_HELPER = '''

def _arc_hc_quant_config():  ''' + MARK + '''
    """The model's quant config for the hyper-connection linears when ARC_ONLINE_FP8_DENSE is 1 or mtp (else None, as
    before), so modelopt's hook can make them online FP8 (=mtp: the hook takes only the MTP drafter's; the target's
    get modelopt's own answer, unquantized, the same method quant_config=None gives)."""
    import os
    if os.environ.get("ARC_ONLINE_FP8_DENSE") not in ("1", "mtp", "hc"):
        return None
    from vllm.config import get_current_vllm_config
    return get_current_vllm_config().quant_config
'''


def patch_modelopt(text: str) -> str:
    if text.count(MODELOPT_ANCHOR) != 1:
        raise SystemExit(f"{MODELOPT}: the mixed-precision exclude check found {text.count(MODELOPT_ANCHOR)} times")
    return text.replace(MODELOPT_ANCHOR, MODELOPT_HOOK + MODELOPT_ANCHOR) + MODELOPT_HELPER


def patch_hc(text: str) -> str:
    if text.count(HC_OLD) != 3:
        raise SystemExit(f"{HC}: expected 3 'quant_config=None,' (down+inject, down, up), found {text.count(HC_OLD)}")
    return text.replace(HC_OLD, HC_NEW) + HC_HELPER   # (called when a layer is built: the module is loaded by then)


def main() -> int:
    root = Path(sys.argv[1])
    texts = {}
    for rel, fn in ((MODELOPT, patch_modelopt), (HC, patch_hc)):
        p = root / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        text = fn(text)
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():          # every edit matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_dense"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
