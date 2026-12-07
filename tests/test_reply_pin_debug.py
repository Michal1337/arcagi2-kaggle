"""CPU test of reply_pin_debug_patch.py on the real tokenizer: both patches apply to the runtime's files, splices stay
text-identical, own / foreign sessions and exact matches are told apart, and DEBUG off logs nothing.
    python3.12 test_reply_pin_debug.py PATCH_DIR SITE MODEL_DIR"""
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PATCHES, SITE, MODEL = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
FILES = ["vllm/renderers/base.py", "vllm/v1/engine/output_processor.py"]

# 1) both patches on copies of the runtime's two files
root = Path(tempfile.mkdtemp())
for rel in FILES:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SITE / rel, root / rel)
for patch in ("reply_token_pin_patch.py", "reply_pin_debug_patch.py"):
    r = subprocess.run([sys.executable, str(PATCHES / patch), str(root)], capture_output=True, text=True)
    print(f"[{patch}] rc={r.returncode} {r.stdout.strip()}")
    assert r.returncode == 0, r.stdout + r.stderr
r = subprocess.run([sys.executable, str(PATCHES / "reply_pin_debug_patch.py"), str(root)], capture_output=True, text=True)
assert "already patched" in r.stdout, r.stdout
out_src = (root / "vllm/v1/engine/output_processor.py").read_text()
assert "prompt_ids=req_state.prompt_token_ids, rid=req_state.request_id)" in out_src
compile(out_src, "output_processor.py", "exec")
print("PASS apply: both patches, idempotent, output_processor compiles")

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
lines = []


class H(logging.Handler):
    def emit(self, rec):
        lines.append(rec.getMessage())


logging.getLogger("vllm.arc3pin").addHandler(H())
logging.getLogger("vllm.arc3pin").setLevel(logging.INFO)


def load(debug, dump=""):
    os.environ["ARC_REPLY_PIN"] = "1"
    os.environ["ARC_REPLY_PIN_DEBUG"] = "1" if debug else "0"
    os.environ["ARC_REPLY_PIN_DUMP"] = dump
    spec = importlib.util.spec_from_file_location(f"pins{debug}", root / "vllm/_arc_reply_pins.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def enc(s):
    return list(tok.encode(s, add_special_tokens=False))


SYS = "<|im_start|>system\nYou are solving one ARC-AGI puzzle.<|im_end|>\n"
USER_A = "<|im_start|>user\nTASK a1b2c3d4: training pairs follow.<|im_end|>\n"
USER_B = "<|im_start|>user\nTASK ffee9900: other pairs.<|im_end|>\n"
GEN = "<|im_start|>assistant\n<think>\n"
REPLY = ("Let me look at the training examples one at a time and write down what changes between the input and the "
         "output grids. In the first pair the blue shapes are reflected across the vertical axis and the red cells "
         "stay where they are. I will check whether the same rule explains the second pair as well.\n</think>\n\n"
         "The rule is a reflection of the blue shapes.")
canon = enc(REPLY)
im_end = enc("<|im_end|>")[0]

# a non-canonical split of one word, past the 32-token key: the model writing a word in two pieces
gen = None
for i in range(40, len(canon)):
    s = tok.convert_ids_to_tokens(canon[i])
    if len(s) < 4 or not s.lstrip("Ġ").isalpha():
        continue
    for j in range(2, len(s) - 1):
        a, b = tok.convert_tokens_to_ids(s[:j]), tok.convert_tokens_to_ids(s[j:])
        if a is not None and b is not None and a != tok.unk_token_id and b != tok.unk_token_id:
            gen = canon[:i] + [a, b] + canon[i + 1:]
            break
    if gen:
        print(f"split at token {i}: {s!r} -> {s[:j]!r} + {s[j:]!r}")
        break
assert gen and tok.decode(gen) == tok.decode(canon) and gen != canon

turn1_a = enc(SYS + USER_A + GEN)
turn2_a = enc(SYS + USER_A + GEN + REPLY + "<|im_end|>\n<|im_start|>user\nRan it: 2 of 2 pairs pass.<|im_end|>\n" + GEN)
turn2_b = enc(SYS + USER_B + GEN + REPLY + "<|im_end|>\n<|im_start|>user\nRan it.<|im_end|>\n" + GEN)

# 2) DEBUG on (+ the case dump): kept, own exact splice, text identical; a foreign session's prompt is flagged
dump = root / "pin_cases.jsonl"
p = load(True, dump=str(dump))
p.record(tok, gen + [im_end], prompt_ids=turn1_a, rid="req-a1")
assert p._stats["kept"] == 1 and any(l.startswith("ARC3PINDBG kept rid=req-a1") for l in lines), (dict(p._stats), lines)
out = p.splice(tok, turn2_a)
assert out != turn2_a and tok.decode(out) == tok.decode(turn2_a)
assert p._stats["dbg_own"] == 1 and p._stats["dbg_exact"] == 1 and p._stats["dbg_text_ok"] == 1, dict(p._stats)
assert any("splice src=req-a1 own=1 exact=1" in l for l in lines), lines
s = out.index(gen[0], len(enc(SYS + USER_A)))
assert out[s:s + len(gen)] == gen, "the span carries the generated ids"
print("PASS own session: kept, spliced exact, text identical, generated ids in place")
# the dump: the spliced request's reply is written once it finishes; a later request with the same kept reply is not
reply2 = enc("Next I run the program on both pairs.")
p.record(tok, reply2 + [im_end], prompt_ids=out, rid="req-a2-next")
turn3_a = enc(SYS + USER_A + GEN + REPLY + "<|im_end|>\n<|im_start|>user\nRan it: 2 of 2 pairs pass.<|im_end|>\n" + GEN +
              "Next I run the program on both pairs.<|im_end|>\n<|im_start|>user\nok<|im_end|>\n" + GEN)
out3 = p.splice(tok, turn3_a)
p.record(tok, reply2 + [im_end], prompt_ids=out3, rid="req-a3")
cases = [json.loads(l) for l in open(dump)]
assert len(cases) == 1 and p._stats["dbg_dumped"] == 1, (len(cases), dict(p._stats))
c = cases[0]
pinned = list(c["canon_prompt"])
for a0, n0, g0 in sorted(c["splices"], reverse=True):
    pinned[a0:a0 + n0] = g0
assert c["rid"] == "req-a2-next" and c["canon_prompt"] == turn2_a and pinned == out and c["reply"] == reply2
print("PASS dump: one case per kept reply, canon_prompt + splices rebuild the pinned prompt, the reply ids")
out_b = p.splice(tok, turn2_b)
assert out_b != turn2_b and tok.decode(out_b) == tok.decode(turn2_b)
assert p._stats["dbg_foreign"] == 1, dict(p._stats)
assert any("splice src=req-a1 own=0 exact=1" in l for l in lines), lines
print("PASS foreign session: the same reply text in another task's prompt is spliced and flagged own=0")

# a canonical reply is not kept
p.record(tok, canon + [im_end], prompt_ids=turn1_a, rid="req-a2")
assert p._stats["same"] == 1 and p._stats["kept"] == 1
print("PASS canonical reply: counted 'same', not kept")
assert all(l.startswith("ARC3PINDBG") for l in lines)
print("log lines:", *lines, sep="\n  ")

# an image after the pinned reply: the engine's prompt has the pad expanded; matched after collapsing, dumped with one pad
dump2 = root / "pin_cases_img.jsonl"
pi = load(True, dump=str(dump2))
pi.record(tok, gen + [im_end], prompt_ids=turn1_a, rid="req-i1")
turn2_i = enc(SYS + USER_A + GEN + REPLY + "<|im_end|>\n<|im_start|>user\nThe picture:<|vision_start|><|image_pad|>"
              "<|vision_end|><|im_end|>\n" + GEN)
pad = tok.convert_tokens_to_ids("<|image_pad|>")
assert turn2_i.count(pad) == 1, "one pad before the expansion"
out_i = pi.splice(tok, turn2_i)
engine = []
for t in out_i:
    engine += [t] * 50 if t == pad else [t]
pi.record(tok, reply2 + [im_end], prompt_ids=engine, rid="req-i2")
ci = [json.loads(l) for l in open(dump2)]
assert len(ci) == 1 and ci[0]["images"] == 1 and ci[0]["canon_prompt"] == turn2_i and ci[0]["reply"] == reply2, ci[:1]
print("PASS image case: matched through the expanded pads, dumped with one pad (images=1)")

# 3) DEBUG off: identical splices, no log lines, no meta
lines.clear()
q = load(False)
q.record(tok, gen + [im_end], prompt_ids=turn1_a, rid="req-a1")
assert q.splice(tok, turn2_a) == out and not lines and not q._meta and "dbg_own" not in q._stats
print("PASS debug off: same splice, nothing logged")
print("ALL PASS")
