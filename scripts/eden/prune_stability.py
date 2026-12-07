"""How stable and how overfit an eval-chosen drop set is (2026-10-27, user: "we will see if the experts to prune change
a lot between 2 runs, we can also test for overfit by looking at one half of data"), from routing_precision_probe.py's
routing_arm.npz over several eval runs of the SAME tasks on the unpruned (or current) model. Criterion: routing mass
(mass_sess; mass beat count in the 2026-10-24 KL), freq with --crit freq. Per K (the K lowest-share experts per layer):

    runs      a set picked on each run alone: experts per layer that differ between the runs' sets, and the regret --
              routing mass the other run's set removes from this run minus what this run's own set removes
    halves    --splits random task halves A / B (all runs' sessions of a task stay together): the set picked on A,
              its removed mass on A (in sample) and on B (held out), B's own set on B (the oracle); overfit = held out
              minus in sample, regret = held out minus oracle, differ = experts per layer A's and B's sets disagree on
    core      how often each expert of the full-data set is picked on a half: experts per layer in >= 90% of halves
    --compare earlier npz files (e.g. the E120 / T1000 counts): experts per layer their K-set differs from this one

Removed mass = the dropped experts' share of the layer's routing mass, mean over layers (in %); worst task = the
largest single-session share, mean over layers. Rows of the npz follow the probe's sorted trace files, so each run is
a block ascending by task id (trace files are <task_id>.json): a new run starts where the ids descend.

    python prune_stability.py routing_arm.npz --runs 2 [--k 32,64,160,176] [--splits 50] [--compare a.npz b.npz]
"""
import argparse

import numpy as np


def run_blocks(tasks, n_runs):
    """[S] task ids -> one index array per run (blocks ascending by task id)."""
    starts = [0] + [i for i in range(1, len(tasks)) if tasks[i] < tasks[i - 1]] + [len(tasks)]
    if len(starts) - 1 != n_runs:
        raise SystemExit(f"found {len(starts) - 1} ascending blocks of task ids, expected --runs {n_runs}")
    return [np.arange(a, b) for a, b in zip(starts, starts[1:])]


def share(x, idx):
    """[S, L, E] per-session amounts, the sessions idx -> [L, E] each expert's share of its layer."""
    tot = x[idx].sum(0)
    return tot / np.maximum(1e-12, tot.sum(1, keepdims=True))


def lowest(sh, k):
    """[L, E] shares -> [L, k] the k lowest-share experts per layer."""
    return np.sort(np.argsort(sh, axis=1, kind="stable")[:, :k], axis=1)


def removed(sh, drops):
    """mean over layers of the dropped experts' share (in %)."""
    return 100 * float(np.take_along_axis(sh, drops, axis=1).sum(1).mean())


def worst(x, idx, drops):
    """per layer the largest single-session share of the dropped experts, mean over layers (in %)."""
    per = x[idx] / np.maximum(1e-12, x[idx].sum(2, keepdims=True))                  # [s, L, E]
    return 100 * float(np.take_along_axis(per, np.broadcast_to(drops, (len(idx),) + drops.shape), axis=2)
                       .sum(2).max(0).mean())


def differ(a, b):
    """experts per layer in set a but not in set b (mean over layers)."""
    return float(np.mean([len(set(x) - set(y)) for x, y in zip(a, b)]))


def load(path, crit):
    z = np.load(path)
    x = z["mass_sess"] if crit == "mass" else z["sess"]
    return x.astype(np.float64), np.array([str(t) for t in z["tasks"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("--runs", type=int, required=True, help="how many eval runs the npz holds")
    p.add_argument("--k", default="32,64,160,176")
    p.add_argument("--splits", type=int, default=50)
    p.add_argument("--crit", choices=("mass", "freq"), default="mass")
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    x, tasks = load(a.npz, a.crit)
    S, L, E = x.shape
    blocks = run_blocks(tasks, a.runs)
    uniq = sorted(set(tasks))
    allidx = np.arange(S)
    full = share(x, allidx)
    print(f"{a.npz}: {S} sessions ({' + '.join(str(len(b)) for b in blocks)} per run), {len(uniq)} tasks, "
          f"{L} layers x {E} experts; criterion {a.crit}; {a.splits} task halves, seed {a.seed}")
    rng = np.random.default_rng(a.seed)
    halves = []
    for _ in range(a.splits):
        pick = set(rng.permutation(uniq)[: len(uniq) // 2])
        A = np.array([i for i in allidx if tasks[i] in pick])
        B = np.array([i for i in allidx if tasks[i] not in pick])
        halves.append((A, B, share(x, A), share(x, B)))
    others = [(path, *load(path, a.crit)) for path in a.compare]
    for k in (int(v) for v in a.k.split(",")):
        drops = lowest(full, k)
        print(f"\nK={k}: all sessions -> removed {removed(full, drops):.3f}% (max layer "
              f"{100 * np.take_along_axis(full, drops, axis=1).sum(1).max():.3f}%), worst task {worst(x, allidx, drops):.3f}%")
        own = [lowest(share(x, b), k) for b in blocks]
        for i, b in enumerate(blocks):
            sh = share(x, b)
            for j in range(len(blocks)):
                if j != i:
                    print(f"  runs: run {i + 1}'s set vs run {j + 1}'s: {differ(own[i], own[j]):.1f} experts per layer "
                          f"differ | on run {i + 1}: own {removed(sh, own[i]):.3f}%, run {j + 1}'s {removed(sh, own[j]):.3f}%"
                          f" (regret {removed(sh, own[j]) - removed(sh, own[i]):+.4f})")
        ins, held, orac, dif, hit = [], [], [], [], np.zeros((L, E))
        for A, B, shA, shB in halves:
            dA, dB = lowest(shA, k), lowest(shB, k)
            ins.append(removed(shA, dA))
            held.append(removed(shB, dA))
            orac.append(removed(shB, dB))
            dif.append(differ(dA, dB))
            np.put_along_axis(hit, dA, np.take_along_axis(hit, dA, axis=1) + 1, axis=1)
        ins, held, orac = np.array(ins), np.array(held), np.array(orac)
        print(f"  halves: in sample {ins.mean():.3f}%, held out {held.mean():.3f}% (sd {held.std():.3f}), oracle "
              f"{orac.mean():.3f}% | overfit {np.mean(held - ins):+.4f} ({100 * np.mean(held - ins) / max(1e-9, ins.mean()):+.1f}%)"
              f", regret {np.mean(held - orac):+.4f} | A vs B sets differ by {np.mean(dif):.1f} experts per layer")
        freq = np.take_along_axis(hit, drops, axis=1) / a.splits                       # [L, k] for the full set
        print(f"  core: of the full set's {k} per layer, in >= 90% of halves {float((freq >= 0.9).sum(1).mean()):.1f}, "
              f">= 50% {float((freq >= 0.5).sum(1).mean()):.1f} (mean over layers; min layer {int((freq >= 0.9).sum(1).min())} at 90%)")
        for path, xo, to in others:
            if xo.shape[1:] != (L, E):
                print(f"  compare {path}: shape {xo.shape[1:]} != {(L, E)}")
                continue
            so = share(xo, np.arange(len(xo)))
            do = lowest(so, k)
            print(f"  compare {path} ({len(xo)} sessions): {differ(drops, do):.1f} experts per layer differ | its set on "
                  f"these sessions {removed(full, do):.3f}% vs this set {removed(full, drops):.3f}%")


if __name__ == "__main__":
    main()
