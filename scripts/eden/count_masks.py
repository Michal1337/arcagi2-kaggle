"""Expert drop sets from all-token routing of the unpruned 512, with a per-task safety rule (2026-10-24, user: "what is
the best way for use to select those 160 experts to remove" -> every token of whole sessions, training tasks; "lets do
the same on 120 eval tasks, so we will have 2 sets"; "cant we just do both at the same time?" -> frequency AND mass).

Input: routing_precision_probe.py's routing_arm.npz from the UNPRUNED 512: gen / prompt [L, E] counts, tasks, the
per-session counts sess [S, L, E] and (since the both-criteria probe) the per-session routing mass mass_sess [S, L, E]
(sum of the renormalized top-10 weights). Per criterion (freq = sess, mass = mass_sess) and layer:
    share      the expert's share of the criterion over all sessions (freq: mask96's / fn_prune_mask.py's criterion)
    peak       its largest share within one session (--peak-q < 1: that quantile over sessions instead of the max)
    all<crit>_u<K>      the K lowest by share (the plain method)
    all<crit>safe_u<K>  the K lowest by share among experts whose peak < --protect x (1/E) -- an expert some task leans
                        on at least as much as an average expert is kept; if fewer than K are unprotected, the rest come
                        from the protected by lowest peak (counted in the report)
Report per set: removed share of all routing mass (mean / max over layers; with no mass_sess, of the counts) and the
worst single task's removed share (per layer the max over sessions, then mean / max over layers) -- what one hidden task
like that one would lose. Outputs <out>/<name>.drop.json and <name>.prune.json ({"k", "total", "basis", "layers":
{L: [dropped ids]}}, the fn_prune_mask.py / freq_masks.sh format; on the 512 base the two are the same).

    python count_masks.py routing_arm.npz OUT_DIR [--k 160,176] [--protect 1.0] [--peak-q 1.0] [--tag train1000]
"""
import argparse
import json
import os

import numpy as np


def build(share, peak, k, protect_at):
    """[E] share, [E] peak -> (plain drop ids, safe drop ids, how many safe drops had to come from the protected)."""
    order = np.argsort(share, kind="stable")
    plain = order[:k]
    free = [j for j in order if peak[j] < protect_at]
    safe = free[:k]
    forced = 0
    if len(safe) < k:
        prot = sorted((j for j in order if peak[j] >= protect_at), key=lambda j: peak[j])
        forced = k - len(safe)
        safe = safe + prot[:forced]
    return np.sort(plain), np.sort(np.array(safe, dtype=np.int64)), forced


def shares(x):
    """[S, L, E] per-session amounts -> ([L, E] share over all sessions, [S, L, E] per-session shares)."""
    tot = x.sum(0)
    return tot / tot.sum(1, keepdims=True), x / np.maximum(1e-12, x.sum(2, keepdims=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("out")
    p.add_argument("--k", default="160,176")
    p.add_argument("--protect", type=float, default=1.0, help="protect when peak >= this x the average share 1/E")
    p.add_argument("--peak-q", type=float, default=1.0, help="peak = this quantile of the per-session shares")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    z = np.load(a.npz)
    layers = [int(x) for x in z["layers"]]
    sess = z["sess"].astype(np.float64)                         # [S, L, E]
    S, L, E = sess.shape
    if not np.array_equal(sess.sum(0), (z["gen"] + z["prompt"]).astype(np.float64)):
        raise SystemExit("sess does not sum to gen + prompt")
    crits = {"freq": sess}
    if "mass_sess" in z.files:
        crits["mass"] = z["mass_sess"].astype(np.float64)
        tok = sess.sum(2) / 10                                  # tokens per session and layer (10 routings each)
        dev = np.abs(crits["mass"].sum(2) - tok).max() / max(1.0, tok.max())
        if dev > 1e-2:
            raise SystemExit(f"mass_sess does not sum to 1 per token (max deviation {dev:.4f})")
    judge_share, judge_per = shares(crits.get("mass", sess))   # the reports' yardstick: mass when there is mass
    protect_at = a.protect / E
    os.makedirs(a.out, exist_ok=True)
    print(f"{a.npz}: {S} sessions, {int(sess[:, 0].sum() // 10):,} tokens, {L} layers x {E} experts; criteria "
          f"{list(crits)}; protect peak >= {a.protect} x 1/E = {100 * protect_at:.3f}% (peak = "
          f"{'max' if a.peak_q >= 1 else f'q{a.peak_q}'} over sessions); removed shares in "
          f"{'mass' if 'mass' in crits else 'counts'}")
    made = {}
    for crit, x in crits.items():
        share, per = shares(x)
        peak = per.max(0) if a.peak_q >= 1 else np.quantile(per, a.peak_q, axis=0)
        for k in (int(v) for v in a.k.split(",")):
            plain_l, safe_l, forced, prot_in_plain = [], [], 0, []
            for i in range(L):
                plain, safe, f = build(share[i], peak[i], k, protect_at)
                plain_l.append(plain)
                safe_l.append(safe)
                forced += f
                prot_in_plain.append(int((peak[i][plain] >= protect_at).sum()))
            for name, drops in ((f"all{crit}_u{k}", plain_l), (f"all{crit}safe_u{k}", safe_l)):
                rem = np.array([judge_share[i][d].sum() for i, d in enumerate(drops)])
                worst = np.array([judge_per[:, i][:, d].sum(1).max() for i, d in enumerate(drops)])
                extra = (f" | protected experts it drops: mean {np.mean(prot_in_plain):.1f} max {max(prot_in_plain)}"
                         if "safe" not in name else f" | forced from the protected: total {forced}")
                print(f"{name:20s} removed mean {100 * rem.mean():.3f}% max {100 * rem.max():.3f}% | worst task mean "
                      f"{100 * worst.mean():.3f}% max {100 * worst.max():.3f}%{extra}")
                spec = {"k": k, "total": E, "basis": f"all tokens of {a.npz} ({S} sessions{', ' + a.tag if a.tag else ''}); "
                        f"{crit}, " + ("plain" if "safe" not in name else f"safe: protect peak >= {a.protect}/E, peak q {a.peak_q}"),
                        "layers": {str(li): [int(v) for v in drops[i]] for i, li in enumerate(layers)}}
                for ext in ("drop", "prune"):
                    json.dump(spec, open(os.path.join(a.out, f"{name}.{ext}.json"), "w"), indent=0)
                made[name] = drops
    names = sorted(made)
    for i, x in enumerate(names):                               # how far apart the sets are
        for y in names[i + 1:]:
            if x.split("_u")[1] == y.split("_u")[1]:
                sw = np.mean([len(set(made[x][l]) - set(made[y][l])) for l in range(L)])
                print(f"  {x} vs {y}: {sw:.1f} experts per layer differ")


if __name__ == "__main__":
    main()
