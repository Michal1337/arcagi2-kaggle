"""firstcut.py RUN ... > F.json: per 2-submit task, the generated tokens up to the first accepted submit, estimated
from the share of the model's own text (reasoning + content + tool-call arguments) generated before the tool result
that accepted the first submission; tasks without one keep all their tokens. Also prints the overall share saved."""
import glob, json, os, sys

R = os.path.expanduser("~/arc3/arcagi_runs/runs")


def text(m):
    s = len(m.get("reasoning_content") or "") + len(m.get("content") or "" if isinstance(m.get("content"), str) else "")
    for tc in m.get("tool_calls") or []:
        s += len(str(tc.get("function", {}).get("arguments", "")))
    return s


out, tot, cut = {}, 0, 0
for run in sys.argv[1:]:
    r = out[run] = {}
    for f in glob.glob(f"{R}/{run}/traces/*.json"):
        tr = json.load(open(f))
        msgs = tr["messages"]
        k = next((i for i, m in enumerate(msgs) if m.get("role") == "tool" and isinstance(m.get("content"), str)
                  and "accepted as your FIRST submission" in m["content"]), None)
        all_ = sum(text(m) for m in msgs if m.get("role") == "assistant")
        before = sum(text(m) for m in msgs[:k] if m.get("role") == "assistant") if k is not None else all_
        tok = tr.get("tokens_used") or 0
        est = round(tok * before / all_) if all_ else tok
        r[tr.get("task_id") or os.path.basename(f)[:-5]] = est
        tot += tok
        cut += est
print(f"tokens up to the first accepted submit: {cut / 1e6:.2f}M of {tot / 1e6:.2f}M ({1 - cut / tot:.1%} saved)", file=sys.stderr)
json.dump(out, sys.stdout)
