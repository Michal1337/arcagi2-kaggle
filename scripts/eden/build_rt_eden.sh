#!/bin/bash
# Eden CPU job: the eval launcher's runtime build (fn_session_eden.sbatch, lord runtime) for the REAP mask96 serving
# (PATCHES + EXTRA_PATCHES lm_head_fast fp8_scale_bf16 online_wq + ARC3 kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int), then
# manifests (sha256 of every non-.so file) of the base and the patched vllm package, and a tarball of the patched
# package without compiled libraries -- to rebuild the same serving on Helios's arm64 image of the same vLLM commit.
# (2026-10-26, user "queue them on helios also": + qsa_null_block_patch, as fn_session_eden applies it by default since
# 979f4935 -- QSA_NULL_FIX=0 leaves it out; OUT = the output dir, default $M/helios_port)
set -eo pipefail
M=/path/to/work; A=$M/arcagi
SITE=$M/lord_runtime/usr/local/lib/python3.12/dist-packages
OUT=${OUT:-$M/helios_port}; rm -rf $OUT; mkdir -p $OUT
W=${TMPDIR:-/tmp}/rtport_$SLURM_JOB_ID; rm -rf $W; mkdir -p $W
cp -r --preserve=timestamps $SITE/vllm $W/vllm
PATCHES="pp_ple_patch pp_kv_patch online_fp8_attn_patch mtp_tp_patch recoverssm_pp_patch expert_mask_patch online_fp8_dense_patch"
[ "${QSA_NULL_FIX:-1}" = 1 ] && PATCHES="$PATCHES qsa_null_block_patch"
EXTRA_PATCHES="lm_head_fast_patch fp8_scale_bf16_patch online_wq_patch"
for p in $PATCHES $EXTRA_PATCHES; do python3 $A/kaggle/flashnext_patches/$p.py $W > $OUT/patch_$p.log 2>&1 || { echo "PATCH FAILED $p"; cat $OUT/patch_$p.log; exit 1; }; done
python3 $A/kaggle/flashnext_patches/arc3_apply.py $W --only "b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int" > $OUT/arc3_apply.log 2>&1 || { echo "ARC3 FAILED"; cat $OUT/arc3_apply.log; exit 1; }
man() { (cd $1 && find vllm -type f ! -name '*.so' ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum); }
man $SITE > $OUT/base.sha
man $W > $OUT/patched.sha
(cd $SITE && find vllm -name '*.so' | sort) > $OUT/base_so.txt
diff <(awk '{print $2}' $OUT/base.sha) <(awk '{print $2}' $OUT/patched.sha) > $OUT/filelist.diff || true
join -1 2 -2 2 <(sort -k2 $OUT/base.sha) <(sort -k2 $OUT/patched.sha) | awk '$2 != $3 {print $1}' > $OUT/changed.txt
(cd $W && find vllm -type f ! -name '*.so' ! -path '*/__pycache__/*' -print0 | tar --null -czf $OUT/patched_nonso.tgz -T -)
echo "base files $(wc -l < $OUT/base.sha), patched $(wc -l < $OUT/patched.sha), changed by the patches $(wc -l < $OUT/changed.txt), new files $(grep -c '^>' $OUT/filelist.diff || true), .so $(wc -l < $OUT/base_so.txt), tgz $(du -h $OUT/patched_nonso.tgz | cut -f1)"
grep -h -i -E "applied|ok|already" $OUT/arc3_apply.log | tail -6
rm -rf $W
echo RTPORT_DONE
