"""GPU check of ar_int8_large_patch's kernels (launched as the patch does: enable_fp_fusion=False) (1 GPU, 2 simulated ranks): the INT8 gather all-reduce of a and b vs
ar_fakequant's numerics (q(a) + q(b), torch ops) and vs the exact a + b; plus the kernels' time at prefill size.
    python eden_ar_int8_large_check.py SITE_PACKAGES   (in a runtime with triton + torch)"""
import os
import re
import sys
import time

import torch

DEV = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"   # (TRITON_INTERPRET=1: the kernels on the CPU)

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "")
src = open(__file__.replace("tests/eden_ar_int8_large_check.py", "kaggle/flashnext_patches/ar_int8_large_patch.py")
           if "tests/" in __file__ else sys.argv[2]).read()
helper = re.search(r"HELPER = '''\n\n''' \+ MARK \+ '''(.*?)'''\n", src, re.S).group(1)
# the helper as a real module file: triton's @jit reads each kernel's source with inspect, which exec() of a string
# cannot give -- the CPU interpreter does not need it (why the TRITON_INTERPRET=1 check passed), on a GPU the helper's
# try/except printed "ARC_AR_INT8_LARGE unavailable" and defined no kernels (the v26x probe v1, 2026-10-29)
import importlib.util
import tempfile
mod_path = os.path.join(tempfile.mkdtemp(), "arc_ar_i8_helper.py")
with open(mod_path, "w") as f:
    f.write("import torch\n" + helper.split("\n", 1)[1])
spec = importlib.util.spec_from_file_location("arc_ar_i8_helper", mod_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert hasattr(mod, "_arc_ar_i8_quant"), "the helper defined no kernels (see 'ARC_AR_INT8_LARGE unavailable' above)"
k = {"quant": mod._arc_ar_i8_quant, "dequant_sum": mod._arc_ar_i8_dequant_sum}
g = 128
for tokens in ((40, 8) if DEV == "cpu" else (2360, 2560, 600)):
    a = (torch.randn(tokens, 2560, device=DEV) * 3).to(torch.bfloat16)
    b = (torch.randn(tokens, 2560, device=DEV) * 0.5).to(torch.bfloat16)
    n = a.numel()
    groups, nb = n // g, n + n // g * 4
    allb = torch.empty(2 * nb, dtype=torch.uint8, device=DEV)
    for w, x in enumerate((a, b)):
        part = allb[w * nb:(w + 1) * nb]
        k["quant"][(groups,)](x, part[:n].view(torch.int8), part[n:].view(torch.float32), G=g, enable_fp_fusion=False)
    out = torch.empty_like(a)
    k["dequant_sum"][(groups,)](allb, out, nb, n, WORLD=2, G=g, enable_fp_fusion=False)

    def fq(x):
        f = x.float().reshape(-1, g)
        s = f.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
        return (torch.round(f / s).clamp(-127, 127) * s).reshape(x.shape)
    # the kernels' own bytes: quant == torch's RTN (ties aside), dequant-sum == q*s summed in rank order (FP32 -> BF16)
    qs, ss = [], []
    for w, x in enumerate((a, b)):
        part = allb[w * nb:(w + 1) * nb]
        qs.append(part[:n].view(torch.int8).float().reshape(-1, g))
        ss.append(part[n:].view(torch.float32).reshape(-1, 1))
        f = x.float().reshape(-1, g)
        s_ref = f.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
        q_ref = torch.round(f / s_ref).clamp(-127, 127)
        mism = (qs[-1] != q_ref).float().mean().item()
        assert mism < 1e-4 and torch.allclose(ss[-1], s_ref, rtol=1e-6), f"quant mismatch {mism:.2e}"
    own = (qs[0] * ss[0] + qs[1] * ss[1]).reshape(a.shape)
    rel = ((out.float() - own).abs() / own.abs().clamp_min(1e-30))
    ulp = (rel > 2 ** -7).float().mean().item()     # (BF16 has 8 significant bits: one ulp ~ 2^-8 .. 2^-7 relative)
    print(f"  dequant-sum vs q*s in rank order: max rel {rel.max().item():.2e}, > 1 BF16 ulp on {ulp:.2e} of elements")
    assert ulp == 0.0, "dequant-sum differs from q*s summed in rank order by more than one BF16 ulp"
    ref_fq = (fq(a) + fq(b))
    exact = a.float() + b.float()
    e_fq = ((out.float() - ref_fq).norm() / ref_fq.norm()).item()
    e_ex = ((out.float() - exact).norm() / exact.norm()).item()
    e_fq_ex = ((ref_fq - exact).norm() / exact.norm()).item()
    if DEV == "cpu":
        print(f"{tokens} rows (CPU interpreter): vs fake-quant {e_fq:.2e}, vs exact {e_ex:.2e} (fake-quant vs exact {e_fq_ex:.2e})")
        assert abs(e_ex - e_fq_ex) < 0.25 * e_fq_ex + 3e-3, "error vs exact far from the fake-quant's"
        continue
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(50):
        for w, x in enumerate((a, b)):
            part = allb[w * nb:(w + 1) * nb]
            k["quant"][(groups,)](x, part[:n].view(torch.int8), part[n:].view(torch.float32), G=g, enable_fp_fusion=False)
        k["dequant_sum"][(groups,)](allb, out, nb, n, WORLD=2, G=g, enable_fp_fusion=False)
    torch.cuda.synchronize()
    us = (time.time() - t) / 50 * 1e6
    print(f"{tokens} x 2560 ({n * 2 / 2**20:.1f} MiB BF16): vs fake-quant rel err {e_fq:.2e}, vs exact {e_ex:.2e} "
          f"(fake-quant vs exact {e_fq_ex:.2e}); 2 quants + 1 dequant-sum {us:.0f} us on {torch.cuda.get_device_name()}")
    assert abs(e_ex - e_fq_ex) < 0.25 * e_fq_ex + 3e-3, "error vs exact far from the fake-quant's"
print("OK")
