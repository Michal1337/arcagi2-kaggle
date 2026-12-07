"""Build kernel.py + kernel-metadata.json next to this file: the Kaggle CPU kernel whose output is the submission's
prebuilt runtime (user 2026-11-01: "consolidate kaggle, look how arcagi3 did it our own dataset with runtime with patches
already applied ... use all the patches including marlin and ple").

Up to v29 every start of the submission built its runtime: the vLLM image's 6 layers unpacked (dataset
lordhansolo/vllm-main-e975732-arc3) + their overlay, 23 of our patches from three places (the patches dataset v13, the
kernel's embedded copies, arc3_apply.py) and a copy of the vllm package for the INT KV patches -- ~150 s of the v29
probe's 12.5-min setup, and every server process compiled the bytecode of what it imported (the layers come without
.pyc). The runtime kernel does that once (arcagi3 4241b00's --runtime kernel, adapted):
  1. the layers + the overlay (runtime_parts.unpack_layers, the code the kernels ran);
  2. apply_patches.py --profile kaggle --add diag (registry.py; the files embedded below, their sha256 in IDENTITY):
     one site carrying everything -- the INT copy of v15-v29 had exactly these files, and the v4 rung's own patches are
     inert without their switches (fp8 KV, no INT env);
  3. compileall: every module's .pyc next to it (timestamp mode; tar keeps the mtimes);
  4. the data files the server reads (draft vocabulary, QSA tables, LM-head subset) next to the parts;
  5. RT in PARTS tar.gz parts of about equal size + flashnext-runtime.json (the parts, IDENTITY, its sha256).
The submission kernel embeds IDENTITY_SHA (build_kernel.py imports identity() from here) and refuses any other runtime.
The expert mask and the harness are not part of it (the submission kernel's: they change without a rebuild).

    python build_runtime.py        (writes kernel.py + kernel-metadata.json; push: kaggle kernels push -p .)
A new runtime gets a new kernel id (RUNTIME_KERNEL -r2, -r3, ...): a pending rerun reads the LATEST version of what it
attached, so a shipped runtime is never replaced under it.
"""
import ast
import base64
import hashlib
import importlib.util
import json
import os
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHES = os.path.join(HERE, "..", "flashnext_patches")
RUNTIME_KERNEL = "majkel1337/flashnext-runtime-r2"   # (r2: registry.py + arc3_apply.py of the l4-tests-1031 merge, the applied set = r1's; r1: v30 as first built)
LAYERS = "lordhansolo/vllm-main-e975732-arc3"
PROFILE, ADD = "kaggle", ["diag"]
PARTS = 12
DATA = ["draft_vocab_32k.json", "qsa_tables_l4.json", "lm_head_subset_ours_96k.json"]
# the image the submission and the L4 probes run (Python 3.12; the .pyc are this interpreter's)
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
HELPERS = ["warm", "find", "unpack_layers", "pack_parts"]
CONSTS = ["RT", "SITE_REL", "RUNTIME_MANIFEST"]

_spec = importlib.util.spec_from_file_location("flashnext_patch_registry", os.path.join(PATCHES, "registry.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def _read(name):
    """A repo file as the kernel embeds it: LF line ends (git's autocrlf may have written CRLF here)."""
    with open(os.path.join(PATCHES, name), "rb") as f:
        return f.read().replace(b"\r\n", b"\n")


def patch_set():
    return R.resolve(PROFILE, ADD)


def files():
    """name -> bytes: apply_patches.py, registry.py, arc3_apply.py, every patch of the set, the data files."""
    res = patch_set()
    names = ["apply_patches.py", "registry.py", "arc3_apply.py"]
    names += [n + ".py" for n in res["patches"]] + [n + ".py" for n in res["after_arc3"] if n not in res["patches"]]
    return {n: _read(n) for n in names + DATA}


def identity():
    """(IDENTITY, its sha256): what the runtime is built from; the submission kernel serves only from this one."""
    res = patch_set()
    ident = {"format": 1, "layers": LAYERS, "image": DOCKER_IMAGE, "profile": PROFILE, "add": ADD,
             "patches": res["patches"], "arc3": res["arc3"], "after_arc3": res["after_arc3"],
             "files": {n: hashlib.sha256(b).hexdigest() for n, b in files().items()}, "data": DATA, "pyc": True}
    return ident, hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


def helpers_source():
    src = open(os.path.join(HERE, "runtime_parts.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    parts = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in HELPERS:
            parts[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in CONSTS:
            parts[node.targets[0].id] = src.splitlines()[node.lineno - 1]
    missing = [n for n in HELPERS + CONSTS if n not in parts]
    assert not missing, missing
    return "\n".join(parts[n] for n in CONSTS) + "\n\n\n" + "\n\n\n".join(parts[n] for n in HELPERS)


HEAD = '''"""flashnext prebuilt runtime (generated by kaggle/flashnext_runtime/build_runtime.py -- do not edit): the vLLM image's
layers + their overlay + our serving patches (registry profile @@PROFILE@@ + @@ADD@@) + the .pyc, packed in parts for the
submission kernel (its RUNTIME_SHA must equal IDENTITY_SHA below). CPU only."""
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time

T0 = time.time()
OUT = "/kaggle/working"


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

'''

MAIN = '''

IDENTITY = @@IDENTITY@@
IDENTITY_SHA = "@@SHA@@"
PARTS = @@PARTS@@
EMBEDDED = @@EMBEDDED@@


def unz(name):
    import base64
    import zlib
    data = zlib.decompress(base64.b64decode(EMBEDDED[name]))
    assert hashlib.sha256(data).hexdigest() == IDENTITY["files"][name], f"{name}: not the file IDENTITY names"
    return data


def main():
    log(sh(f"nproc; free -g | head -2; df -h /tmp {OUT}; which pigz; {sys.executable} --version").stdout)
    digests = unpack_layers(RT)
    site = f"{RT}/{SITE_REL}"
    log(f"layers + overlay unpacked: {sh(f'du -sh {RT}').stdout.split()[0]}")
    # 2. our patches, as registry.py's profile lists them (apply_patches.py: the profile's order, arc3_apply.py --only,
    # qsa_tables_patch again after it); it writes SITE/arc_patches.json
    pdir = "/tmp/flashnext_patches"
    os.makedirs(pdir, exist_ok=True)
    for name in IDENTITY["files"]:
        with open(os.path.join(pdir, name), "wb") as f:
            f.write(unz(name))
    r = subprocess.run([sys.executable, "-B", os.path.join(pdir, "apply_patches.py"), site, "--profile",
                        IDENTITY["profile"], "--add", ",".join(IDENTITY["add"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
    print(r.stdout[-12000:], r.stderr[-4000:], sep="\\n", flush=True)
    if r.returncode:
        raise RuntimeError(f"apply_patches.py failed (rc {r.returncode})")
    got = json.load(open(os.path.join(site, "arc_patches.json")))
    assert [p["name"] for p in got["patches"]] == IDENTITY["patches"] and got["arc3"] == IDENTITY["arc3"], got
    # 3. the bytecode, once: the layers come without .pyc, so every server process compiled what it imported
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "compileall", "-q", "-j", "0", site], capture_output=True, text=True)
    pyc = int(sh(f"find {RT} -name '*.pyc' | wc -l").stdout.strip() or 0)
    log(f"compileall rc={r.returncode} ({pyc} .pyc, {time.time() - t:.0f}s); failures: "
        f"{[ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith('***')][:20]}")
    # a CPU import of the patched vllm (no GPU here: logged, never fatal)
    imp = subprocess.run([sys.executable, "-s", "-c", "import torch, vllm; print(vllm.__version__, torch.__version__)"],
                         capture_output=True, text=True, timeout=900,
                         env={**os.environ, "PYTHONPATH": f"{site}/nvidia_cutlass_dsl/dsl_packages:{site}",
                              "PYTHONNOUSERSITE": "1", "VLLM_NO_USAGE_STATS": "1"})
    log(f"import check rc={imp.returncode}: {(imp.stdout + imp.stderr).strip()[-600:]}")
    # 4. the data files the server reads, next to the parts
    for name in IDENTITY["data"]:
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(unz(name))
    log(sh(f"du -xh -d 3 {RT} | sort -h | tail -25").stdout)
    # 5. the parts + the manifest
    parts, unpacked, entries = pack_parts(RT, OUT, PARTS)
    man = {"identity": IDENTITY, "identity_sha": IDENTITY_SHA, "rt": RT, "parts": parts, "unpacked_bytes": unpacked,
           "entries": entries, "layers": digests, "patches_applied": len(got["patches"]), "arc_patches": got,
           "pyc": pyc, "compileall_rc": r.returncode, "import_check": (imp.stdout + imp.stderr).strip()[-300:],
           "built_s": round(time.time() - T0)}
    with open(os.path.join(OUT, RUNTIME_MANIFEST), "w") as f:
        json.dump(man, f, indent=1)
    log(f"RUNTIME_DONE {IDENTITY_SHA[:12]}: {len(parts)} parts, {sum(p['bytes'] for p in parts) / 1e9:.2f} GB "
        f"(unpacked {unpacked / 1e9:.2f} GB, {entries} entries), {pyc} .pyc")


if __name__ == "__main__":
    main()
'''


def build(out=HERE):
    ident, sha = identity()
    emb = {n: base64.b64encode(zlib.compress(b, 9)).decode() for n, b in files().items()}
    src = (HEAD.replace("@@PROFILE@@", PROFILE).replace("@@ADD@@", "+".join(ADD)) + helpers_source()
           + MAIN.replace("@@IDENTITY@@", repr(ident)).replace("@@SHA@@", sha).replace("@@PARTS@@", str(PARTS))
           .replace("@@EMBEDDED@@", json.dumps(emb)))
    ast.parse(src)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "kernel.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    meta = {"id": RUNTIME_KERNEL, "title": RUNTIME_KERNEL.split("/")[1].replace("-", " "), "code_file": "kernel.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": False, "dataset_sources": [LAYERS], "kernel_sources": [],
            "model_sources": [], "competition_sources": [], "docker_image": DOCKER_IMAGE,
            "docker_image_pinning_type": "original"}
    with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    return ident, sha, len(src)


if __name__ == "__main__":
    _ident, _sha, _n = build()
    print(f"kernel.py: {_n:,} chars; {RUNTIME_KERNEL}; runtime {_sha[:12]}: {len(_ident['patches'])} patches + arc3 "
          f"{_ident['arc3']}")
