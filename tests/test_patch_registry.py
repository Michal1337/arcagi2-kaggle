"""kaggle/flashnext_patches/registry.py + apply_patches.py: every patch file registered (and only those), the profiles
reproduce the deployed patch sets (eval = fn_eval_submitb.sh before 2026-10-28; kaggle = the submission kernel, read
from kaggle/flashnext_submission/kernel.py: since v30 the RUNTIME_IDENTITY of its prebuilt runtime -- patches, arcagi3
ids -- and its serving switches), documented switches exist in their files, `after` is enforced, README.md is current,
and apply() runs the set in order and records it."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "kaggle/flashnext_patches"
spec = importlib.util.spec_from_file_location("apply_patches", P / "apply_patches.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
R = A.R

EVAL = ["pp_ple_patch", "pp_kv_patch", "online_fp8_attn_patch", "mtp_tp_patch", "recoverssm_pp_patch",
        "expert_mask_patch", "online_fp8_dense_patch", "qsa_null_block_patch", "lm_head_fast_patch", "fp8_scale_bf16_patch"]
KERNEL = (ROOT / "kaggle/flashnext_submission/kernel.py").read_text(encoding="utf-8")


RUNTIME = eval(re.search(r"^RUNTIME_IDENTITY = (\{.*\})$", KERNEL, re.M).group(1))   # (v30: the prebuilt runtime's)
KAGGLE = RUNTIME["patches"]


def test_every_patch_file_is_registered():
    files = {f.stem for f in P.glob("*_patch.py")}
    assert files == set(R.PATCHES), (files - set(R.PATCHES), set(R.PATCHES) - files)


def test_profiles_reproduce_the_deployed_sets():
    ev = R.resolve("eval")
    assert ev["patches"] == EVAL and ev["arc3"] == "b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int"
    kg = R.resolve("kaggle")["patches"]
    assert len(kg) == 25 and kg[19:21] == ["ple_pack_patch", "marlin_mpad_patch"]
    # the runtime = the profile + the diag group (inert diagnostics) before the LAST patches (the cache fix and ari8)
    kd = R.resolve("kaggle", ["diag"])
    assert RUNTIME["profile"] == "kaggle" and RUNTIME["add"] == ["diag"] and kd["patches"] == KAGGLE
    assert KAGGLE == kg[:21] + ["l4_memcap_patch", "kv_layout_dump_patch"] + kg[21:]
    assert kd["after_arc3"] == ["qsa_tables_patch"] == RUNTIME["after_arc3"]
    assert kd["arc3"] == RUNTIME["arc3"] and RUNTIME["arc3"].startswith(ev["arc3"] + ",")
    # the v27 L4 probe's order (l4_memcap before the LAST patches)
    assert R.resolve("kaggle", ["l4cap", "cache"])["patches"] == kg[:21] + ["l4_memcap_patch"] + kg[21:]
    # the eval references' full stack + the caching fix (launch_cache160.sh), registry order for the added ones
    assert R.resolve("eval", ["fullstack", "cache"])["patches"] == EVAL + [
        "pp_align_snapshot_patch", "online_wq_patch", "vision_tower_patch", "ar_fakequant_patch", "decode_tail_patch",
        "reply_token_pin_patch", "junction_pin_patch"]


def test_kaggle_env_is_the_kernels():
    i = KERNEL.index("\ndef serve(")
    serve = KERNEL[i:KERNEL.index("\ndef ", i + 10)]
    int_env = eval(re.search(r"^INT_ENV = (\{.*\})$", KERNEL, re.M).group(1))
    marlin = eval(re.search(r"^MARLIN = (\(.*?\))$", KERNEL, re.M | re.S).group(1))
    for k, v in R.PROFILES["kaggle"]["env"].items():
        if "{patches}" in v:
            assert f"{k}=find(" in serve, k
        elif k in int_env:
            assert int_env[k] == v, k
        elif k == "VLLM_DISABLED_KERNELS":
            assert marlin == v and "VLLM_DISABLED_KERNELS=MARLIN" in serve
        else:
            assert f'{k}="{v}"' in serve, f"{k}={v} not in the kernel's serve()"


def test_env_strings():
    ev = A.env_string(R.resolve("eval")["env"]).split()
    assert f"ARC_LM_HEAD_SUBSET={P}/lm_head_subset_ours_96k.json" in ev and "ARC_FP8_SCALE_BF16=1" in ev
    kg = dict(x.split("=", 1) for x in A.env_string(R.resolve("kaggle", ["cache"])["env"]).split())
    assert kg["ARC_WQ"] == "int8" and kg["VLLM_ARC3_GDN_RECOVERSSM"] == "1" and kg["ARC_DECODE_TAIL_UNIT"] == "128"
    for prof in list(R.PROFILES.values()) + list(R.GROUPS.values()):
        for v in prof["env"].values():
            if "{patches}" in v:
                assert Path(v.format(patches=P)).exists(), v


def test_registry_entries_are_consistent():
    for name, d in R.PATCHES.items():
        src = (P / f"{name}.py").read_text(encoding="utf-8")
        for env in d["switch"]:
            assert env in src, f"{name}: switch {env} not in the file"
        for b in d.get("after", ()):
            assert b in R.PATCHES, f"{name}: after {b}"
        if d.get("test"):
            assert (ROOT / d["test"].split()[0]).exists() or (P / d["test"].split()[0]).exists(), d["test"]
        assert d["kind"] in {"fix", "speed", "memory", "feature", "numerics", "diagnostic", "experiment"}
        assert d["answers"] in {"same", "changes", "when on"}


def test_after_and_unknown_names_are_refused():
    for args, msg in [(("eval", [], ["online_fp8_dense_patch"]), "fp8_scale_bf16_patch needs online_fp8_dense_patch"),
                      ((None, ["decode_tail_patch"], []), "decode_tail_patch needs recoverssm_pp_patch"),
                      (("eval", ["nope_patch"], []), "unknown patch or group")]:
        try:
            R.resolve(*args)
        except ValueError as e:
            assert msg in str(e)
        else:
            raise AssertionError(args)


def test_readme_is_current():
    assert (P / "README.md").read_text(encoding="utf-8") == A.markdown(), "regenerate: apply_patches.py --markdown"


def test_apply_runs_in_order_and_writes_the_manifest(tmp_path, monkeypatch):
    calls = []

    def fake(cmd):
        calls.append([os.path.basename(cmd[1])] + cmd[2:])
        return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
    monkeypatch.setattr(A, "run", fake)
    res = R.resolve("kaggle", ["cache"])
    assert A.apply(str(tmp_path), res, None, "kaggle") == 0
    names = [c[0] for c in calls]
    assert names[:len(res["patches"])] == [n + ".py" for n in res["patches"]]
    assert names[len(res["patches"])] == "arc3_apply.py" and calls[len(res["patches"])][2:] == ["--only", res["arc3"]]
    assert names[-1] == "qsa_tables_patch.py"
    m = json.loads((tmp_path / "arc_patches.json").read_text())
    assert [x["name"] for x in m["patches"]] == res["patches"] and m["arc3"] == res["arc3"]
    calls.clear()
    assert A.apply(str(tmp_path), R.resolve("eval"), "none", "eval") == 0
    assert "arc3_apply.py" not in [c[0] for c in calls]


def test_cli_names_and_env():
    out = subprocess.run([sys.executable, str(P / "apply_patches.py"), "--names", "--profile", "eval", "--add", "cache"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out[-1] == "junction_pin_patch" and out[:len(EVAL)] == EVAL


def test_group_arc3_ids():
    assert R.resolve("kaggle", ["arc3x"])["arc3"] == R.ARC3_INT + ",mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any"
    assert R.resolve(None, ["arc3x"])["arc3"] == "b12x-shared-workspace,mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any"
    assert R.resolve("eval", ["cache"])["arc3"] == R.ARC3_INT and R.resolve(None, ["l4cap"])["arc3"] == ""
    assert R.resolve("kaggle", ["cache"])["arc3"] == R.resolve("kaggle", ["arc3x"])["arc3"]
    g = {"__name__": "x"}
    sys.argv = ["x"]
    exec((P / "arc3_apply.py").read_text(encoding="utf-8"), g)
    ids = {p["id"] for p in g["PATCHES"]}
    for grp in R.GROUPS.values():
        assert set(x for x in grp.get("arc3", "").split(",") if x) <= ids


def test_after_arc3_patches():
    r = R.resolve("kaggle", ["cache", "defer"])
    assert "gdn_defer_slot_patch" not in r["patches"] and r["after_arc3"] == ["qsa_tables_patch", "gdn_defer_slot_patch"]
    assert r["arc3"].endswith("gdn-verify-v2,gdn-copy-free,gdn-deferred-commit")
    assert dict(x.split("=", 1) for x in A.env_string(r["env"]).split())["VLLM_ARC3_GDN_DEFER"] == "8"
    try:
        R.resolve("kaggle", ["gdn_defer_slot_patch"])
    except ValueError as e:
        assert "needs the arc3 ids gdn-verify-v2" in str(e)
    else:
        raise AssertionError("gdn_defer_slot_patch without its arc3 ids")
