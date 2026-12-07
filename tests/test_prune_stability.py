"""prune_stability.py: runs split where the task ids descend, identical runs pick identical sets, a wrong --runs is
refused, and the report runs end to end on a small npz."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/eden"))
import prune_stability as P  # noqa: E402


def npz(tmp, same=True):
    rng = np.random.default_rng(1)
    tasks = [f"{i:08x}" for i in range(10)]
    m1 = rng.gamma(0.5, size=(10, 3, 16))
    m2 = m1 if same else rng.gamma(0.5, size=(10, 3, 16))
    mass = np.concatenate([m1, m2]).astype(np.float32)
    f = tmp / "routing_arm.npz"
    np.savez(f, tasks=np.array(tasks + tasks), mass_sess=mass, sess=(mass * 100).astype(np.int32))
    return f


def test_blocks_and_identical_runs(tmp_path):
    x, tasks = P.load(npz(tmp_path), "mass")
    b = P.run_blocks(tasks, 2)
    assert [list(v) for v in b] == [list(range(10)), list(range(10, 20))]
    s1, s2 = (P.lowest(P.share(x, v), 4) for v in b)
    assert P.differ(s1, s2) == 0
    assert P.removed(P.share(x, b[0]), s1) <= P.removed(P.share(x, b[0]), P.lowest(P.share(x, b[0]) * -1, 4))


def test_cli(tmp_path):
    f = npz(tmp_path, same=False)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/eden/prune_stability.py"), str(f), "--runs", "2",
                          "--k", "4", "--splits", "5", "--compare", str(f)], capture_output=True, text=True, check=True).stdout
    assert "K=4" in out and "halves:" in out and "core:" in out and "0.0 experts per layer differ" in out
    bad = subprocess.run([sys.executable, str(ROOT / "scripts/eden/prune_stability.py"), str(f), "--runs", "3"],
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "expected --runs 3" in bad.stderr
