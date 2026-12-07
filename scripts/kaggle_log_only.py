"""Save a Kaggle kernel's stdout log with ONE API request -- no output files. `kaggle kernels output` lists every output
file 20 per request (session workdirs: thousands) and its --file-pattern only filters the downloads, so it hits 429.

    python scripts/kaggle_log_only.py <owner> <kernel-slug> <out.txt>
"""
import json
import sys

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

owner, slug, out = sys.argv[1], sys.argv[2], sys.argv[3]
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as k:
    r = ApiListKernelSessionOutputRequest()
    r.user_name, r.kernel_slug, r.page_size = owner, slug, 1
    log = k.kernels.kernels_api_client.list_kernel_session_output(r).log or ""
try:   # the log is a JSON list of {"stream_name", "time", "data"} chunks
    log = "".join(e.get("data", "") for e in json.loads(log))
except (json.JSONDecodeError, TypeError, AttributeError):
    pass
open(out, "w", encoding="utf-8").write(log)
print(f"{len(log.splitlines())} lines -> {out}")
