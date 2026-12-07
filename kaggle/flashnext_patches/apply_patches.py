"""Apply a patch profile from registry.py to a vLLM runtime copy, or print what a profile applies and switches.

    python3 apply_patches.py SITE --profile eval|kaggle [--add NAME|GROUP,...] [--drop NAME,...] [--arc3 IDS|none]
    python3 apply_patches.py --names --profile P [--add ...] [--drop ...]   the resolved patch names, in order
    python3 apply_patches.py --env --profile P [--add ...]                  the profile's switches: K=V K=V ...
    python3 apply_patches.py --list                                          every patch: kind, answers, switches
    python3 apply_patches.py --markdown > README.md                          the registry as a table (README.md)

Order: the profile's patches as listed, then --add patches / groups in registry order, the LAST patches
(decode_tail, junction_pin) at the end; every `after` is checked before anything runs. Then arc3_apply.py --only
(the profile's arcagi3 ids, or --arc3; "none" skips it) and the profile's after_arc3 patches again (qsa_tables: its INT
edit needs qsa-kv-int). Each patch runs as `python3 <name>.py SITE` (idempotent); the first failure stops with its
output. SITE/arc_patches.json records the set (names, file sha1, arc3 ids, env) for the logs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("flashnext_patch_registry", os.path.join(HERE, "registry.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def split(v: str | None) -> list[str]:
    return [x for x in (v or "").replace(",", " ").split() if x]


def env_string(env: dict) -> str:
    return " ".join(f"{k}={v.format(patches=HERE)}" for k, v in env.items())


def sha1(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def apply(site: str, res: dict, arc3: str | None, profile: str | None) -> int:
    done = []
    for name in res["patches"]:
        path = os.path.join(HERE, name + ".py")
        r = run([sys.executable, path, site])
        tail = (r.stdout + r.stderr).strip().splitlines()
        print(f"[patches] {name} {sha1(path)[:8]} rc={r.returncode}: {tail[-1][:200] if tail else ''}", flush=True)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-2000:], file=sys.stderr)
            return 1
        done.append({"name": name, "sha1": sha1(path)})
    ids = res["arc3"] if arc3 is None else ("" if arc3 == "none" else arc3)
    if ids:
        r = run([sys.executable, os.path.join(HERE, "arc3_apply.py"), site, "--only", ids])
        lines = [x for x in r.stdout.splitlines() if "already reverted" not in x]
        print(f"[patches] arc3 {ids} rc={r.returncode}: {'; '.join(lines)[-400:]}", flush=True)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-2000:], file=sys.stderr)
            return 1
        for name in res["after_arc3"]:
            path = os.path.join(HERE, name + ".py")
            r = run([sys.executable, path, site])
            again = "again " if name in res["patches"] else ""
            print(f"[patches] {name} {again}after arc3 rc={r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}",
                  flush=True)
            if r.returncode != 0:
                print((r.stdout + r.stderr)[-2000:], file=sys.stderr)
                return 1
    with open(os.path.join(site, "arc_patches.json"), "w") as f:
        json.dump({"profile": profile, "patches": done, "arc3": ids, "after_arc3": res["after_arc3"] if ids else [],
                   "env": env_string(res["env"])}, f, indent=1)
    print(f"[patches] {len(done)} patches{' + arc3 ' + ids if ids else ''} on {site} (profile {profile or 'none'})",
          flush=True)
    return 0


def table() -> str:
    prof = {n: [p for p, d in R.PROFILES.items() if n in d["patches"]] +
               [g for g, d in R.GROUPS.items() if n in d["patches"]] for n in R.PATCHES}
    out = ["| patch | what | kind | answers | switches | in | after / test |", "|---|---|---|---|---|---|---|"]
    for n, d in R.PATCHES.items():
        sw = "; ".join(f"`{k}` {v}" for k, v in d["switch"].items()) or "always on"
        extra = ", ".join(x for x in [("after " + " ".join(d["after"])) if d.get("after") else "",
                                      "last" if d.get("last") else "", d.get("test", "")] if x)
        cells = [n, d["what"], d["kind"], d["answers"], sw, " ".join(prof[n]) or "-", extra or "-"]
        out.append("| " + " | ".join(c.replace("|", r"\|") for c in cells) + " |")
    return "\n".join(out)


def markdown() -> str:
    doc = R.__doc__.strip()
    parts = [f"# Serving patches\n\nGenerated from registry.py by `python3 apply_patches.py --markdown > README.md` "
             f"(tests/test_patch_registry.py checks it is current).\n\n```\n{doc}\n```\n\n## Patches\n\n{table()}\n",
             "## Profiles\n"]
    for p, d in R.PROFILES.items():
        parts.append(f"### {p}\n\npatches, in order: {' '.join(d['patches'])}\n\narc3: `{d['arc3']}`"
                     f"{'; again after arc3: ' + ' '.join(d['after_arc3']) if d['after_arc3'] else ''}\n\n"
                     f"env: `{env_string(d['env']).replace(HERE, '{patches}')}`\n\n{d['notes']}\n")
    parts.append("## Groups (--add)\n")
    for g, d in R.GROUPS.items():
        parts.append(f"- **{g}**: {' '.join(d['patches']) or '-'}{'; arc3 ' + d['arc3'] if d.get('arc3') else ''}; env "
                     f"`{env_string(d['env'])}` -- {d['notes']}")
    return "\n".join(parts) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("site", nargs="?")
    p.add_argument("--profile", choices=sorted(R.PROFILES))
    p.add_argument("--add", default="", help="patch names or groups (comma / space separated)")
    p.add_argument("--drop", default="")
    p.add_argument("--arc3", default=None, help="arcagi3 ids for arc3_apply --only instead of the profile's; none = skip")
    p.add_argument("--names", action="store_true")
    p.add_argument("--env", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--markdown", action="store_true")
    a = p.parse_args()
    if a.list:
        print(table())
        return 0
    if a.markdown:
        sys.stdout.write(markdown())
        return 0
    try:
        res = R.resolve(a.profile, split(a.add), split(a.drop))
    except ValueError as e:
        print(f"[patches] {e}", file=sys.stderr)
        return 2
    if a.names:
        print(" ".join(res["patches"]))
        return 0
    if a.env:
        print(env_string(res["env"]))
        return 0
    if not a.site:
        p.error("SITE is required to apply")
    return apply(a.site, res, a.arc3, a.profile)


if __name__ == "__main__":
    sys.exit(main())
