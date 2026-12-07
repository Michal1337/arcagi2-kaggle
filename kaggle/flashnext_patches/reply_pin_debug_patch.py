"""Runtime checks of the reply token pin (2026-10-31; user: "you can check by code if it works correctly or add some debug
patch"): v27 shipped the pin off because it scored slightly lower -- quantization, pruning, old code, a pin bug or
variance? This patch logs what the pin does and can dump the cases it changed; the splices themselves are unchanged.

With ARC_REPLY_PIN=1 and ARC_REPLY_PIN_DEBUG=1, ARC3PINDBG lines in the server log (the API server process, where the
store lives):
    kept rid=R gen=N canon=M first_diff=I       a finished reply whose generated split differs from its re-encoded
                                                text, and the first token where they part
    splice src=R own=0|1 exact=0|1 span= canon= lcp= cut= gen=
                                                a prompt's assistant span replaced by a kept entry: the request that
                                                generated it, whether it came from the SAME session (session key = the
                                                prompt's ids before its first assistant turn: system prompt + task),
                                                whether the whole kept reply matched (lcp == canon) or only a prefix
    prompt text_ok=0 ... at= in= out=           a spliced prompt whose decoded text differs from the unspliced one
                                                (must never happen: the pin may change the split, never the text)
    stats {...} entries=N                       every 60 s: same / kept / bytes_differ (record), spliced, dbg_own /
                                                dbg_foreign, dbg_exact / dbg_partial, dbg_text_ok / dbg_text_bad,
                                                dbg_dumped
ARC_REPLY_PIN_DUMP=FILE (with the debug switch): the FIRST spliced request of each kept reply (the turn right after the
model's own split), once it finishes, appends one JSON line {"rid", "canon_prompt": the prompt's ids as the tokenizer gave
them, "splices": [[start, n_canon, gen ids], ...] (the pinned prompt = canon_prompt with those spans replaced), "reply":
the ids the model generated for it} - the cases scripts/local/pin_probe.py replays (canonical vs pinned prompt, the same
reply). At most ARC_REPLY_PIN_DUMP_MAX (400). The task is in canon_prompt ("TASK <id>" in the first user message).
Requests with images are matched after collapsing the engine's runs of <|image_pad|> (one pad per image before the
expansion) and dumped with their single pads ("images": how many): replayed as token ids, an image is then its bare
placeholder token - the same in the canonical and the pinned prompt.
Without ARC_REPLY_PIN_DEBUG nothing is logged or dumped and the pin runs as before. After reply_token_pin_patch.

    python3 reply_pin_debug_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_pindbg backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# REPLY_PIN_DEBUG_PATCH"
PIN_MARK = "# REPLY_TOKEN_PIN_PATCH"

STORE_EDITS = [
    ("def record(tokenizer, gen_ids):\n",
     "def record(tokenizer, gen_ids, prompt_ids=None, rid=None):  " + MARK + "\n"),
    ("        if ids and ids[-1] == im_end:\n            ids = ids[:-1]\n",
     "        if ids and ids[-1] == im_end:\n            ids = ids[:-1]\n"
     "        if DUMP:  " + MARK + "\n"
     "            _dbg_dump(tokenizer, prompt_ids, rid, ids)\n"),
    ('            _stats["kept"] += 1\n',
     '            _stats["kept"] += 1\n'
     '            if DEBUG:  ' + MARK + '\n'
     '                _meta[eid] = (_sess_key(prompt_ids) if prompt_ids is not None else None, rid)\n'
     '                _dbg_kept(rid, canon, ids)\n'),
    ("                old, (c, g, _, _) = _entries.popitem(last=False)\n",
     "                old, (c, g, _, _) = _entries.popitem(last=False)\n"
     "                _meta.pop(old, None)  " + MARK + "\n"),
    ("            best = (cut, gen[:gen_index[cb[cut]]])\n",
     "            best = (cut, gen[:gen_index[cb[cut]]], eid, lcp, len(canon))  " + MARK + "\n"),
    ("        out, cursor, pos, n, first, k = [], 0, 0, len(ids), prefix[0], len(prefix)\n",
     "        out, cursor, pos, n, first, k = [], 0, 0, len(ids), prefix[0], len(prefix)\n"
     "        skey, spl = (_sess_key(ids), []) if DEBUG else (None, None)  " + MARK + "\n"),
    ("                        cut, gen = m\n",
     "                        cut, gen = m[0], m[1]  " + MARK + "\n"),
    ('                        _stats["spliced"] += 1\n',
     '                        _stats["spliced"] += 1\n'
     '                        if DEBUG:  ' + MARK + '\n'
     '                            _dbg_splice(skey, a, e, m)\n'
     '                            spl.append((a, cut, list(gen), m[2]))\n'),
    ("        out.extend(ids[cursor:])\n        return out\n",
     "        out.extend(ids[cursor:])\n"
     "        if DEBUG:  " + MARK + "\n"
     "            _dbg_prompt(tokenizer, ids, out)\n"
     "            _dbg_pending(tokenizer, out, ids, spl)\n"
     "        return out\n"),
]

HELPERS = '''

''' + MARK + ''': ARC3PINDBG runtime checks + the case dump (kaggle/flashnext_patches/reply_pin_debug_patch.py)
import json as _json
import logging as _logging
import time as _time

DEBUG = ON and os.environ.get("ARC_REPLY_PIN_DEBUG", "0") == "1"
DUMP = os.environ.get("ARC_REPLY_PIN_DUMP", "") if DEBUG else ""
DUMP_MAX = int(os.environ.get("ARC_REPLY_PIN_DUMP_MAX", "400"))
_meta = {}                              # entry id -> (session key, source request id)
_pending = collections.OrderedDict()    # hash(pinned prompt) -> (canonical prompt, splices, entry ids), until it finishes
_dumped_eids = set()                    # kept entries whose first spliced request is dumped
_PAD = [None]                           # the <|image_pad|> id (-1: none)
_logger = _logging.getLogger("vllm.arc3pin")
_last_stats = [0.0]


def _log(msg, *args):
    try:
        _logger.info("ARC3PINDBG " + msg, *args)
        now = _time.time()
        if now - _last_stats[0] >= 60:
            _last_stats[0] = now
            _logger.info("ARC3PINDBG stats %s entries=%d", dict(_stats), len(_entries))
    except Exception:  # noqa: BLE001 -- a log line never breaks a request
        pass


def _sess_key(ids):
    """The ids before the prompt's first assistant turn (system prompt + task message): one key per session."""
    prefix = _ids[0] if _ids else None
    if not prefix:
        return None
    first, k, pos = prefix[0], len(prefix), 0
    while True:
        try:
            s = ids.index(first, pos)
        except ValueError:
            return hash(tuple(ids))
        if ids[s:s + k] == prefix:
            return hash(tuple(ids[:s]))
        pos = s + 1


def _dbg_kept(rid, canon, ids):
    d = next((i for i, (x, y) in enumerate(zip(canon, ids)) if x != y), min(len(canon), len(ids)))
    _log("kept rid=%s gen=%d canon=%d first_diff=%d", rid, len(ids), len(canon), d)


def _dbg_splice(skey, a, e, m):
    cut, gen, eid, lcp, ncanon = m
    sk, rid = _meta.get(eid, (None, None))
    own = int(sk is not None and sk == skey)
    exact = int(lcp == ncanon)
    _stats["dbg_own" if own else "dbg_foreign"] += 1
    _stats["dbg_exact" if exact else "dbg_partial"] += 1
    _log("splice src=%s own=%d exact=%d span=%d canon=%d lcp=%d cut=%d gen=%d", rid, own, exact, e - a, ncanon, lcp,
         cut, len(gen))


def _dbg_prompt(tokenizer, ids, out):
    try:
        a = tokenizer.decode(list(ids), skip_special_tokens=False)
        b = tokenizer.decode(list(out), skip_special_tokens=False)
        if a == b:
            _stats["dbg_text_ok"] += 1
            return
        i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        _stats["dbg_text_bad"] += 1
        _log("prompt text_ok=0 len_in=%d len_out=%d at=%d in=%r out=%r", len(ids), len(out), i,
             a[max(0, i - 40):i + 40], b[max(0, i - 40):i + 40])
    except Exception:  # noqa: BLE001
        _stats["dbg_error"] += 1


def _pad_id(tokenizer):
    if _PAD[0] is None:
        try:
            v = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            _PAD[0] = v if isinstance(v, int) else -1
        except Exception:  # noqa: BLE001
            _PAD[0] = -1
    return _PAD[0]


def _collapse(ids, pad):
    """ids with every run of the image pad as one pad (the prompt before the engine expanded its images)."""
    if pad < 0 or pad not in ids:
        return ids
    out, prev = [], None
    for t in ids:
        if t != pad or prev != pad:
            out.append(t)
        prev = t
    return out


def _dbg_pending(tokenizer, out, canon, spl):
    """A spliced prompt whose splices include a kept reply not dumped yet: held until its request finishes."""
    if not DUMP or _stats["dbg_dumped"] >= DUMP_MAX or all(s[3] in _dumped_eids for s in spl):
        return
    key = hash(tuple(_collapse(out, _pad_id(tokenizer))))
    _pending[key] = (list(canon), [[a, cut, gen] for a, cut, gen, _ in spl], [s[3] for s in spl])
    while len(_pending) > 2000:
        _pending.popitem(last=False)


def _dbg_dump(tokenizer, prompt_ids, rid, reply):
    try:
        if prompt_ids is None or _stats["dbg_dumped"] >= DUMP_MAX:
            return
        pad = _pad_id(tokenizer)
        item = _pending.pop(hash(tuple(_collapse(list(prompt_ids), pad))), None)
        if item is None:
            return
        canon, spl, eids = item
        if all(e in _dumped_eids for e in eids):
            return
        line = _json.dumps({"rid": rid, "images": canon.count(pad) if pad >= 0 else 0, "canon_prompt": canon,
                            "splices": spl, "reply": list(reply)}, separators=(",", ":"))
        with open(DUMP, "a") as f:
            f.write(line + "\\n")
        _dumped_eids.update(eids)
        _stats["dbg_dumped"] += 1
    except Exception:  # noqa: BLE001 -- a dump never breaks a request
        _stats["dbg_dump_error"] += 1
'''

OUT_OLD = "_arc_reply_pins.record(self.tokenizer, req_state.detokenizer.output_token_ids)\n"
OUT_NEW = ("_arc_reply_pins.record(self.tokenizer, req_state.detokenizer.output_token_ids,  " + MARK + "\n"
           "                                               prompt_ids=req_state.prompt_token_ids, "
           "rid=req_state.request_id)\n")


def debug_store(text: str) -> str:
    """The reply-pin store's source with the checks added (raises AssertionError when an anchor is missing)."""
    for old, new in STORE_EDITS:
        assert text.count(old) == 1, f"_arc_reply_pins.py: anchor found {text.count(old)} times: {old[:80]!r}"
        text = text.replace(old, new)
    return text + HELPERS


def main() -> int:
    root = Path(sys.argv[1])
    store, out = root / "vllm/_arc_reply_pins.py", root / "vllm/v1/engine/output_processor.py"
    if not store.exists():
        print("vllm/_arc_reply_pins.py missing: apply reply_token_pin_patch first")
        return 1
    st, ot = store.read_text(), out.read_text()
    if MARK in st and MARK in ot:
        print("reply pin debug: already patched")
        return 0
    try:
        st = debug_store(st)
    except AssertionError as e:
        print(f"{e} -- nothing patched")
        return 1
    if PIN_MARK not in ot or ot.count(OUT_OLD) != 1:
        print(f"vllm/v1/engine/output_processor.py: record call found {ot.count(OUT_OLD)} times -- nothing patched")
        return 1
    ot = ot.replace(OUT_OLD, OUT_NEW)
    compile(st, str(store), "exec")
    compile(ot, str(out), "exec")
    for p, text in ((store, st), (out, ot)):
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_pindbg"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
