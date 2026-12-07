"""probe_records --keep-images: the pictures of a turn's context stay as sent (image_url parts in tool results), turns
outside --min-images..--max-images are skipped, and the default still writes each picture as "[image]"."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


def trace(n_pictures):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "view_image", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "picture"}] + [IMG] * n_pictures},
            {"role": "assistant", "content": "done"}]
    return {"task_id": "t", "messages": msgs, "trims": []}


def build(tmp, n_pictures, *args):
    run = tmp / f"run{n_pictures}"
    (run / "traces").mkdir(parents=True)
    (run / "traces" / "t.json").write_text(json.dumps(trace(n_pictures)))
    out = tmp / f"out{n_pictures}_{len(args)}"
    subprocess.run([sys.executable, str(ROOT / "scripts/probe_records.py"), "--traces", str(run), "--harness-src",
                    str(ROOT / "kaggle/src_dataset/src"), "--out", str(out), "--n", "8", *args], check=True,
                   capture_output=True, text=True)
    return [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]


def tool_msgs(rec):
    return [m for m in rec["body"]["messages"] if m["role"] == "tool"]


def test_default_writes_images_as_text(tmp_path):
    recs = build(tmp_path, 2, "--min-images", "1")   # (one turn per session and bucket: the one after the picture)
    last = [r for r in recs if tool_msgs(r)]
    assert last and all(isinstance(m["content"], str) and m["content"].count("[image]") == 2
                        for r in last for m in tool_msgs(r))


def test_keep_images_keeps_the_parts_and_filters(tmp_path):
    recs = build(tmp_path, 3, "--keep-images", "--min-images", "1")
    assert recs and all(tool_msgs(r) for r in recs)          # (turn 1 has no picture in its context: skipped)
    parts = tool_msgs(recs[0])[0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "image_url", "image_url"]
    assert parts[1] == IMG
    assert build(tmp_path, 5, "--keep-images", "--min-images", "1", "--max-images", "4") == []
