#!/bin/bash
# Runs INSIDE the vLLM arm64 container (apptainer exec ... bash fn_in.sh CMD...): our patched copy of the vllm
# package ($FN_SITE: the image's vllm + the arc3 overlay + our patches) goes first on the import path, then CMD.
export PYTHONPATH="$FN_SITE${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
