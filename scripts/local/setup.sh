#!/usr/bin/env bash
# scripts/local/setup.sh STEP...: one-time preparation for scripts/local/eval.sh (CPU only, no GPU):
#   venv    the harness venv ($AVENV: openai numpy scipy pillow matplotlib, as Eden's)
#   data    eval-120 into $ADATA (Kaggle CLI, the competition's files)
#   model   NVIDIA's NVFP4 checkpoint (all 512 experts, BF16 projections; ~124 GB) into $AMODEL - needs the disk
#   check   patch both arms (+ stats) into scratch copies and compile them; the venv, data and model in place
set -uo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
export PATH=/snap/bin:$HOME/.local/bin:$PATH REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
  SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
for step in "$@"; do
  case $step in
    venv)
      uv venv --python 3.12 $AVENV && VIRTUAL_ENV=$AVENV uv pip install openai numpy scipy pillow matplotlib \
        && $AVENV/bin/python -c "import openai, numpy, scipy, PIL, matplotlib; print('venv ok')" ;;
    data)
      mkdir -p $ADATA && uvx kaggle competitions download -c arc-prize-2026-arc-agi-2 -p $ADATA \
        && unzip -q -o $ADATA/arc-prize-2026-arc-agi-2.zip -d $ADATA \
        && python3 -c "import json; print('eval tasks:', len(json.load(open('$ADATA/arc-agi_evaluation_challenges.json'))))" ;;
    model)
      mkdir -p $(dirname $AMODEL); free=$(df -BG --output=avail $(dirname $AMODEL) | tail -1 | tr -dc 0-9)
      [ "$free" -ge 140 ] || { echo "only ${free} GB free under $(dirname $AMODEL): the checkpoint needs ~124 GB"; exit 1; }
      mkdir -p $AMODEL && uvx kaggle models instances versions download nvidia/qwen3-8-flash-next-nvfp4/pyTorch/v1/1 \
        -p $AMODEL --untar && du -sh $AMODEL && ls $AMODEL | head ;;
    check)
      ok=1
      for arm in noq q; do
        for s in 0 1; do
          d=$AOUT/check/$arm-stats$s; rm -rf $d; mkdir -p $d
          STATS=$s arm_config $arm
          cp -r --preserve=timestamps $SITE/vllm $d/vllm
          if python3 $AP $d "${PARGS[@]}" > $d.log 2>&1 && python3 -m compileall -q $d/vllm > /dev/null 2>&1; then
            echo "$arm stats=$s: $(tail -1 $d.log | cut -c1-160)"
          else
            echo "$arm stats=$s FAILED: $(tail -3 $d.log)"; ok=0
          fi
          rm -rf $d
        done
      done
      echo "q env: $(STATS=0 arm_config q; echo $ARM_ENV | cut -c1-300)..."
      [ -x $AVENV/bin/python ] && $AVENV/bin/python -c "import openai, numpy, scipy, PIL, matplotlib" && echo "venv ok" \
        || { echo "venv missing (setup.sh venv)"; ok=0; }
      [ -s $ADATA/arc-agi_evaluation_solutions.json ] && echo "data ok" || { echo "data missing (setup.sh data)"; ok=0; }
      [ -s $AMODEL/config.json ] && echo "model ok: $(du -sh $AMODEL | cut -f1)" || { echo "model missing (setup.sh model)"; ok=0; }
      [ $ok = 1 ] && echo "CHECK OK" || echo "CHECK INCOMPLETE" ;;
    *) echo "unknown step $step (venv | data | model | check)"; exit 1 ;;
  esac
done
