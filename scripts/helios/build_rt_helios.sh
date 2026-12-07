#!/bin/bash
# Helios CPU job: a new runtime dir for fn_session_helios_v2.sbatch (SITE_RT) from an Eden build of the eval
# launcher's patched vllm package (scripts/eden/build_rt_eden.sh: patched_nonso.tgz + patched.sha, copied to $PORT).
# DST = BASE (default rt_site_v22: the arm64 image's vllm package of the same commit e9757321 + the 2026-10-24 patch
# set) with every non-binary file replaced by Eden's; ELF files in the tarball (x86 builds: vllm/vllm-rs) are left out,
# the arm64 ones of BASE kept; __pycache__ dropped; then every file of Eden's manifest checked by sha256 (ELF excepted).
# 2026-10-26, user "queue them on helios also": the full stack + qsa_null_block_patch -> rt_site_v26
#   PORT=$F/port_v26 DST=$F/rt_site_v26 sbatch -A your-cpu-account -p plgrid -c 4 --mem 16G -t 01:00:00 build_rt_helios.sh
source /etc/profile   # before set -u (HISTCONTROL)
set -euo pipefail
F=/path/to/scratch/fn
BASE=${BASE:-$F/rt_site_v22}
: "${PORT:?PORT = the dir holding the Eden patched_nonso.tgz + patched.sha}" "${DST:?DST = the new runtime dir}"
[ -e "$DST" ] && { echo "RTBUILD_FAILED $DST exists"; exit 1; }
[ -f $PORT/patched_nonso.tgz ] && [ -f $PORT/patched.sha ] || { echo "RTBUILD_FAILED no tarball / manifest in $PORT"; exit 1; }
is_elf() { [ "$(od -An -tx1 -N4 "$1" | tr -d ' \n')" = 7f454c46 ]; }
W=$(mktemp -d ${TMPDIR:-/tmp}/rtbuild.XXXXXX)
trap 'rm -rf $W' EXIT
tar -xzf $PORT/patched_nonso.tgz -C $W
skip=()
while IFS= read -r -d '' f; do is_elf "$W/$f" && skip+=("$f"); done < <(cd $W && find vllm -type f -print0)
echo "tarball: $(cd $W && find vllm -type f | wc -l) files; ELF left out: ${skip[*]:-none}"
for f in "${skip[@]}"; do rm -f "$W/$f"; done
cp -r --preserve=timestamps $BASE $DST
cp -r --preserve=timestamps $W/vllm/. $DST/vllm/
find $DST -name __pycache__ -type d -prune -exec rm -rf {} +
bad=0 n=0
while read -r sha path; do
  printf '%s\n' "${skip[@]}" | grep -qxF "$path" && continue
  n=$((n + 1))
  [ "$(sha256sum "$DST/$path" 2>/dev/null | cut -d' ' -f1)" = "$sha" ] || { bad=$((bad + 1)); [ $bad -le 10 ] && echo "mismatch: $path"; }
done < $PORT/patched.sha
extra=$(comm -13 <(awk '{print $2}' $PORT/patched.sha | sort) <(cd $DST && find vllm -type f ! -name '*.so' ! -path '*/__pycache__/*' | sort) | wc -l)
echo "checked $n files of Eden's manifest: $bad mismatches; $extra non-.so files in $DST not in it (BASE's binaries + leftovers)"
# EXACT=1 (2026-10-29, crash_repro_helios.sbatch's BASE_VLLM): also delete those leftovers unless they are ELF (BASE's
# binaries), so the package is Eden's file for file -- e.g. Eden's UNPATCHED lord runtime laid over a patched BASE
if [ "${EXACT:-0}" = 1 ]; then
  nrm=0
  while IFS= read -r f; do is_elf "$DST/$f" || { rm -f "$DST/$f"; nrm=$((nrm + 1)); }; done < <(comm -13 \
    <(awk '{print $2}' $PORT/patched.sha | sort) <(cd $DST && find vllm -type f ! -name '*.so' ! -path '*/__pycache__/*' | sort))
  echo "EXACT: removed $nrm non-ELF files not in Eden's manifest"
fi
[ $bad = 0 ] || { echo "RTBUILD_FAILED"; exit 1; }
echo "RTBUILD_DONE $DST"
