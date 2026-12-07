#!/bin/bash
# A harness checkout for eval runs: $M/arcagi_<commit>, a git worktree of $M/arcagi holding ONLY kaggle/src_dataset
# (sparse checkout, ~90 files) -- the eval launcher (fn_session_eden.sbatch HARNESS=...) needs nothing else, and a
# full checkout is ~5.8k files (data/synth, results/testmode, ...) that takes minutes on Lustre (2026-10-20: a
# command timeout killed one mid-checkout and left a locked, half-written worktree). The commit must already be in
# $M/arcagi (git fetch <bundle> <branch>:<branch>). Replaces an existing checkout of the same commit.
#
#   bash make_harness_worktree.sh <commit>
set -euo pipefail
M=/path/to/work
C=$1
cd $M/arcagi
C=$(git rev-parse --verify -q "$C^{commit}") || { echo "commit $1 not in $M/arcagi -- fetch its bundle first"; exit 1; }
# (the full hash: `git checkout --detach <short>` in a fresh --no-checkout worktree took a short hash for a path)
W=$M/arcagi_${C:0:8}
if [ -e "$W" ]; then
  git worktree remove -f -f "$W" 2>/dev/null || rm -rf "$W"
  git worktree prune
fi
git worktree add -q --no-checkout --detach "$W" "$C"
git -C "$W" sparse-checkout set kaggle/src_dataset
git -C "$W" checkout -q --detach "$C"
echo "$W: $(git -C "$W" rev-parse --short=8 HEAD), $(find "$W" -type f -not -path '*/.git*' | wc -l) files, $(git -C "$W" status --porcelain | wc -l) changes"
