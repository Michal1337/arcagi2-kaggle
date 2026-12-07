"""An L4's memory ceiling for PyTorch on a bigger GPU + a log of the QSA indexer's large prefill temporaries.

2026-10-17 (Kaggle probe v2: int20 died 53 min in on a real L4 -- "CUDA out of memory. Tried to allocate 212.00 MiB ...
141.06 MiB is free ... 393.95 MiB is reserved by PyTorch but unallocated" in qsa_indexer.qsa_select_paged_prefill ->
_prefill_logits: the temp logits [chunk rows, context / compress ratio] fp32, split only to stay under
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512 by default and never reserved by the boot profile). Eden's MIG runs at the "L4
cap" set only vLLM's gpu-memory-utilization, so an allocation past it found the slice's spare memory and the crash could
not show there. With this patch:
  ARC_TORCH_MEM_CAP_GIB=G   each worker's PyTorch caching allocator may hold at most G GiB (set_per_process_memory_fraction
                            right after the worker binds its device) -- on the real L4 the crashed worker held 21.01 GiB
                            (20.62 allocated + 0.39 reserved free) with 0.14 GiB left on the device;
  ARC_QSA_IDX_LOG_MB=M      a "QSA_IDX_TEMP" line for every indexer prefill whose per-chunk temp is >= M MB: rows, logits
                            width, chunk MB, the device's free MB and PyTorch's reserved-but-free MB at that moment.
  ARC_MEM_TRACE_S=T         every T s each worker prints a "MEM_TRACE" line: PyTorch's reserved / max reserved / allocated /
                            max allocated MB and the device's free MB -- how far the allocator grows past its boot plan.
All unset: no change.

    python3 l4_memcap_patch.py SITE_PACKAGES      (idempotent per edit; keeps *.orig_memcap backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# L4_MEMCAP"
FILES = {
    "vllm/v1/worker/gpu_worker.py": [(
        "            self.device = torch.device(f\"cuda:{visible_device_index}\")\n"
        "            torch.accelerator.set_device_index(self.device)\n",
        "            self.device = torch.device(f\"cuda:{visible_device_index}\")\n"
        "            torch.accelerator.set_device_index(self.device)\n"
        "            import os as _arc_os  " + MARK + ": an L4's ceiling for PyTorch on a bigger GPU\n"
        "            _arc_cap = _arc_os.environ.get(\"ARC_TORCH_MEM_CAP_GIB\")\n"
        "            if _arc_cap:\n"
        "                _arc_total = torch.cuda.get_device_properties(self.device).total_memory\n"
        "                torch.cuda.set_per_process_memory_fraction(\n"
        "                    min(1.0, float(_arc_cap) * 2**30 / _arc_total), self.device)\n"
        "                logger.info(\"L4_MEMCAP: PyTorch capped at %s GiB of %.2f GiB\", _arc_cap, _arc_total / 2**30)\n"
        "            _arc_trace_s = _arc_os.environ.get(\"ARC_MEM_TRACE_S\")  " + MARK + ": PyTorch memory over time\n"
        "            if _arc_trace_s:\n"
        "                import threading as _arc_th\n"
        "                import time as _arc_time\n"
        "\n"
        "                def _arc_mem_trace(dev=self.device, period=float(_arc_trace_s), rank=self.rank):\n"
        "                    torch.cuda.set_device(dev)\n"
        "                    while True:\n"
        "                        _arc_time.sleep(period)\n"
        "                        try:\n"
        "                            _arc_s = torch.cuda.memory_stats(dev)\n"
        "                            print(f\"MEM_TRACE rank={rank} reserved_mb={torch.cuda.memory_reserved(dev) >> 20} \"\n"
        "                                  f\"max_reserved_mb={torch.cuda.max_memory_reserved(dev) >> 20} \"\n"
        "                                  f\"allocated_mb={torch.cuda.memory_allocated(dev) >> 20} \"\n"
        "                                  f\"max_allocated_mb={torch.cuda.max_memory_allocated(dev) >> 20} \"\n"
        "                                  f\"free_mb={torch.cuda.mem_get_info(dev)[0] >> 20} \"\n"
        "                                  f\"retries={_arc_s.get('num_alloc_retries', 0)} ooms={_arc_s.get('num_ooms', 0)}\",\n"
        "                                  flush=True)\n"
        "                        except Exception:  # noqa: BLE001\n"
        "                            pass\n"
        "\n"
        "                _arc_th.Thread(target=_arc_mem_trace, daemon=True).start()\n",
    )],
    "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py": [(
        "    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n",
        "    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n"
        "    _arc_log_mb = _ARC_IDX_LOG_MB  " + MARK + ": the large prefill temporaries\n"
        "    if _arc_log_mb and min(rows, rows_per_chunk) * logits_width * 4 >= _arc_log_mb << 20:\n"
        "        _arc_free = torch.cuda.mem_get_info(q.device)[0]\n"
        "        _arc_st = torch.cuda.memory_stats(q.device)\n"
        "        print(f\"QSA_IDX_TEMP rows={rows} width={logits_width} \"\n"
        "              f\"chunk_mb={min(rows, rows_per_chunk) * logits_width * 4 >> 20} free_mb={_arc_free >> 20} \"\n"
        "              f\"reserved_free_mb={(_arc_st['reserved_bytes.all.current'] - _arc_st['allocated_bytes.all.current']) >> 20}\",\n"
        "              flush=True)\n",
    ), (
        "def qsa_select_paged_prefill(\n",
        "_ARC_IDX_LOG_MB = int(__import__(\"os\").environ.get(\"ARC_QSA_IDX_LOG_MB\", \"0\") or 0)  " + MARK + "\n\n\n"
        "def qsa_select_paged_prefill(\n",
    )],
}


def main() -> int:
    site = Path(sys.argv[1])
    for rel, edits in FILES.items():
        p = site / rel
        text = p.read_text()
        orig, done = text, []
        for old, new in edits:
            if new in text:
                done.append("already")
                continue
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- not patched: {old[:70]!r}")
                return 1
            text = text.replace(old, new)
            done.append("applied")
        if text != orig:
            compile(text, str(p), "exec")
            backup = p.with_suffix(p.suffix + ".orig_memcap")
            if not backup.exists():
                shutil.copy2(p, backup)
            p.write_text(text)
        print(f"{rel}: {', '.join(done)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
