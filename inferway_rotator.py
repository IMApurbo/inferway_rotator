#!/usr/bin/env python3
"""
Inferway token-rotation proxy with a local Anthropic-compatible endpoint.

  Claude Code / opencode  --(Anthropic /v1/messages)-->  this proxy
  this proxy  --(OpenAI /v1/chat/completions + rotating Bearer token)-->  Inferway

* Creates its own tokens file on first run (~/.inferway_rotator/tokens), tells you
  to paste your tokens there (one per line, '#' comments allowed), then you rerun.
* Round-robin rotation. ANY upstream error (429, 401, 5xx, timeout, network,
  broken stream before first byte) -> that token is put on a short cooldown and the
  request is retried immediately on the next token. It never gives up: if every
  token is cooling down it waits for the first one to recover and keeps going.
  (Only exception: a client-side 400/404/413/422 that EVERY token rejected is
  returned to the caller, otherwise a malformed request would loop forever.)
* Translates Anthropic Messages <-> OpenAI Chat Completions, incl. streaming,
  tools/tool_use/tool_result and images.

Install:  pip install fastapi uvicorn httpx
Run:      python inferway_rotator.py            (optional: --port 8082 --tokens /other/path)
"""
import argparse
import asyncio
import json
import os
import sys
import time
import uuid

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# --------------------------------------------------------------------------- config
UPSTREAM_URL = os.environ.get("INFERWAY_URL", "https://api.inferway.ai/v1/chat/completions")
MODEL = os.environ.get("INFERWAY_MODEL", "qwen/qwen4-35b-a3b-uncensored")
REASONING_EFFORT = os.environ.get("INFERWAY_REASONING", "none")  # "" to not send it
MAX_OUTPUT = int(os.environ.get("INFERWAY_MAX_OUTPUT", "32000"))  # cap on max_tokens sent upstream
CLIENT_ERR = {400, 404, 413, 422}

DEFAULT_TOKENS_FILE = os.path.join(os.path.expanduser("~"), ".inferway_rotator", "tokens")
TOKENS_TEMPLATE = """\
# Inferway API tokens - put ONE token per line below.
# Lines starting with # and blank lines are ignored.
# Example:
# sk-xxxxxxxxxxxxxxxxxxxxxxxx
# sk-yyyyyyyyyyyyyyyyyyyyyyyy
"""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def mask(k):
    return k[:6] + "..." + k[-4:] if len(k) > 12 else "***"


# --------------------------------------------------------------------------- key pool
class KeyPool:
    def __init__(self, keys):
        self.keys = keys
        self.i = 0
        self.cool = {}
        self.lock = asyncio.Lock()

    async def next(self):
        """Return the next usable key; wait if all are cooling down (never fails)."""
        while True:
            wait = 0.0
            async with self.lock:
                now = time.time()
                n = len(self.keys)
                for _ in range(n):
                    k = self.keys[self.i % n]
                    self.i += 1
                    if self.cool.get(k, 0) <= now:
                        return k
                wait = max(0.05, min(self.cool.get(k, 0) for k in self.keys) - now)
            log(f"all {len(self.keys)} tokens cooling down, waiting {wait:.1f}s")
            await asyncio.sleep(min(wait, 5))

    def bad(self, key, seconds):
        if seconds > 0:
            self.cool[key] = max(self.cool.get(key, 0), time.time() + seconds)


pool: KeyPool = None  # set in main()
http: httpx.AsyncClient = None


def classify(status, headers):
    """-> (cooldown_seconds, is_client_error)"""
    if status in CLIENT_ERR:
        return 0, True
    if status == 429:
        try:
            return min(float(headers.get("retry-after", 20)), 300), False
        except ValueError:
            return 20, False
    if status in (401, 402, 403):
        return 600, False  # dead / out-of-credit key: park it, retry later
    return 5, False  # 5xx, 408, 409, anything else


def hdr(key):
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


# --------------------------------------------------------------------------- Anthropic -> OpenAI
def flatten(c):
    if isinstance(c, str):
        return c
    out = []
    for b in c or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
    return "\n".join(out)


def to_openai(body):
    msgs = []
    sysm = body.get("system")
    if sysm:
        msgs.append({"role": "system", "content": flatten(sysm)})

    for m in body.get("messages", []):
        role, c = m["role"], m["content"]
        if isinstance(c, str):
            msgs.append({"role": role, "content": c})
            continue
        if role == "assistant":
            text, calls = [], []
            for b in c:
                t = b.get("type")
                if t == "text":
                    text.append(b.get("text", ""))
                elif t == "tool_use":
                    calls.append({
                        "id": b["id"], "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))},
                    })
            am = {"role": "assistant", "content": "\n".join(text) or None}
            if calls:
                am["tool_calls"] = calls
            if am["content"] or calls:
                msgs.append(am)
        else:
            parts, tool_msgs = [], []
            for b in c:
                t = b.get("type")
                if t == "text":
                    parts.append({"type": "text", "text": b.get("text", "")})
                elif t == "image":
                    s = b.get("source", {})
                    url = s.get("url") if s.get("type") == "url" else \
                        f"data:{s.get('media_type', 'image/png')};base64,{s.get('data', '')}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                elif t == "tool_result":
                    txt = flatten(b.get("content", ""))
                    if b.get("is_error"):
                        txt = "[error] " + txt
                    tool_msgs.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": txt or "(empty)"})
            msgs.extend(tool_msgs)  # tool results must directly follow the assistant tool_calls
            if parts:
                if all(p["type"] == "text" for p in parts):
                    msgs.append({"role": "user", "content": "\n".join(p["text"] for p in parts)})
                else:
                    msgs.append({"role": "user", "content": parts})

    p = {
        "model": MODEL,
        "messages": msgs,
        "max_tokens": min(int(body.get("max_tokens") or MAX_OUTPUT), MAX_OUTPUT),
    }
    if REASONING_EFFORT:
        p["reasoning_effort"] = REASONING_EFFORT
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("stop_sequences", "stop")):
        if body.get(src) is not None:
            p[dst] = body[src]
    if body.get("tools"):
        p["tools"] = [{
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        } for t in body["tools"]]
        tc = body.get("tool_choice") or {}
        k = tc.get("type")
        if k == "any":
            p["tool_choice"] = "required"
        elif k == "tool":
            p["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        elif k == "none":
            p["tool_choice"] = "none"
        else:
            p["tool_choice"] = "auto"
    return p


STOP_MAP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use",
            "function_call": "tool_use", "content_filter": "end_turn"}


def est_tokens(obj):
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


def err_obj(status, text):
    typ = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
           429: "rate_limit_error"}.get(status, "api_error")
    return {"type": "error", "error": {"type": typ, "message": text[:2000]}}


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- OpenAI -> Anthropic (non-stream)
def to_anthropic(resp, est_in):
    ch = (resp.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    content = []
    if m.get("content"):
        content.append({"type": "text", "text": m["content"]})
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            inp = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            inp = {}
        content.append({"type": "tool_use", "id": tc.get("id") or "toolu_" + uuid.uuid4().hex[:20],
                        "name": fn.get("name", ""), "input": inp})
    if not content:
        content.append({"type": "text", "text": ""})
    reason = STOP_MAP.get(ch.get("finish_reason"), "end_turn")
    if m.get("tool_calls") and reason == "end_turn":
        reason = "tool_use"
    u = resp.get("usage") or {}
    return {
        "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant",
        "model": resp.get("model", MODEL), "content": content,
        "stop_reason": reason, "stop_sequence": None,
        "usage": {"input_tokens": u.get("prompt_tokens", est_in),
                  "output_tokens": u.get("completion_tokens", 1)},
    }


# --------------------------------------------------------------------------- OpenAI SSE -> Anthropic SSE
class StreamState:
    def __init__(self, model, est_in):
        self.model, self.est_in = model, est_in
        self.msg_id = "msg_" + uuid.uuid4().hex[:24]
        self.started = False
        self.idx = -1
        self.cur = None  # (kind, block_index)
        self.tools = {}  # openai tool index -> anthropic block index
        self.finish_reason = None
        self.usage = {}
        self.out_chars = 0

    def start(self):
        self.started = True
        return sse("message_start", {"type": "message_start", "message": {
            "id": self.msg_id, "type": "message", "role": "assistant", "model": self.model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": self.est_in, "output_tokens": 1}}})

    def _close(self):
        if self.cur is None:
            return []
        ev = [sse("content_block_stop", {"type": "content_block_stop", "index": self.cur[1]})]
        self.cur = None
        return ev

    def feed(self, chunk):
        ev = []
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            text = d.get("content")
            if text:
                if not self.cur or self.cur[0] != "text":
                    ev += self._close()
                    self.idx += 1
                    self.cur = ("text", self.idx)
                    ev.append(sse("content_block_start", {"type": "content_block_start", "index": self.idx,
                                                          "content_block": {"type": "text", "text": ""}}))
                self.out_chars += len(text)
                ev.append(sse("content_block_delta", {"type": "content_block_delta", "index": self.cur[1],
                                                      "delta": {"type": "text_delta", "text": text}}))
            for tc in d.get("tool_calls") or []:
                oi = tc.get("index", 0)
                fn = tc.get("function") or {}
                if oi not in self.tools:
                    ev += self._close()
                    self.idx += 1
                    self.tools[oi] = self.idx
                    self.cur = ("tool", self.idx)
                    ev.append(sse("content_block_start", {"type": "content_block_start", "index": self.idx,
                                                          "content_block": {
                                                              "type": "tool_use",
                                                              "id": tc.get("id") or "toolu_" + uuid.uuid4().hex[:20],
                                                              "name": fn.get("name", ""), "input": {}}}))
                args = fn.get("arguments")
                if args:
                    self.out_chars += len(args)
                    ev.append(sse("content_block_delta", {"type": "content_block_delta", "index": self.tools[oi],
                                                          "delta": {"type": "input_json_delta", "partial_json": args}}))
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]
        return ev

    def finish(self):
        ev = self._close()
        if self.idx < 0:  # nothing was produced: emit an empty text block
            ev.append(sse("content_block_start", {"type": "content_block_start", "index": 0,
                                                  "content_block": {"type": "text", "text": ""}}))
            ev.append(sse("content_block_stop", {"type": "content_block_stop", "index": 0}))
        reason = STOP_MAP.get(self.finish_reason, "end_turn")
        if self.tools and reason == "end_turn":
            reason = "tool_use"
        out = self.usage.get("completion_tokens") or max(1, self.out_chars // 4)
        ev.append(sse("message_delta", {"type": "message_delta",
                                        "delta": {"stop_reason": reason, "stop_sequence": None},
                                        "usage": {"input_tokens": self.usage.get("prompt_tokens", self.est_in),
                                                  "output_tokens": out}}))
        ev.append(sse("message_stop", {"type": "message_stop"}))
        return ev


class UpstreamError(Exception):
    pass


# --------------------------------------------------------------------------- request execution w/ rotation
async def call_nonstream(payload):
    client_errs = 0
    while True:
        key = await pool.next()
        try:
            r = await http.post(UPSTREAM_URL, json=payload, headers=hdr(key))
        except httpx.HTTPError as e:
            log(f"{mask(key)} network error {type(e).__name__} -> next token")
            pool.bad(key, 5)
            continue
        if r.status_code == 200:
            try:
                return 200, r.json()
            except ValueError:
                pool.bad(key, 5)
                continue
        cd, is_client = classify(r.status_code, r.headers)
        pool.bad(key, cd)
        log(f"{mask(key)} HTTP {r.status_code} -> next token ({r.text[:120]!r})")
        if is_client:
            client_errs += 1
            if client_errs >= len(pool.keys):
                return r.status_code, r.text


async def stream_gen(payload, model, est_in):
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    client_errs = 0
    while True:
        key = await pool.next()
        st = StreamState(model, est_in)
        try:
            async with http.stream("POST", UPSTREAM_URL, json=payload, headers=hdr(key)) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")
                    cd, is_client = classify(r.status_code, r.headers)
                    pool.bad(key, cd)
                    log(f"{mask(key)} HTTP {r.status_code} -> next token ({text[:120]!r})")
                    if is_client:
                        client_errs += 1
                        if client_errs >= len(pool.keys):
                            yield sse("error", err_obj(r.status_code, text))
                            return
                    continue
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error") and not chunk.get("choices"):
                        raise UpstreamError(str(chunk["error"])[:200])
                    if not st.started:
                        yield st.start()
                    for e in st.feed(chunk):
                        yield e
                if not st.started:
                    raise UpstreamError("empty stream")
                for e in st.finish():
                    yield e
                return
        except (httpx.HTTPError, UpstreamError) as e:
            pool.bad(key, 5)
            log(f"{mask(key)} stream error {type(e).__name__}: {e}")
            if st.started:  # already sent bytes to the client; can't replay cleanly
                yield sse("error", err_obj(529, f"upstream stream broke: {e}"))
                return
            continue  # nothing sent yet -> transparently retry on next token


# --------------------------------------------------------------------------- app
app = FastAPI()


@app.post("/v1/messages")
async def messages(req: Request):
    body = await req.json()
    payload = to_openai(body)
    est_in = est_tokens(payload["messages"])
    model = body.get("model", MODEL)
    if body.get("stream"):
        return StreamingResponse(stream_gen(payload, model, est_in), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    status, data = await call_nonstream(payload)
    if status != 200:
        return JSONResponse(err_obj(status, data), status_code=status)
    out = to_anthropic(data, est_in)
    out["model"] = model
    return JSONResponse(out)


@app.post("/v1/messages/count_tokens")
async def count_tokens(req: Request):
    body = await req.json()
    return {"input_tokens": est_tokens(to_openai(body)["messages"]) + est_tokens(body.get("tools", []))}


@app.get("/v1/models")
async def models():
    return {"data": [{"id": MODEL, "type": "model", "display_name": MODEL}], "has_more": False}


@app.get("/health")
async def health():
    now = time.time()
    return {"tokens": len(pool.keys),
            "cooling": sum(1 for k in pool.keys if pool.cool.get(k, 0) > now)}


def main():
    global pool, http
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=DEFAULT_TOKENS_FILE,
                    help=f"file with one API token per line (default: {DEFAULT_TOKENS_FILE})")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    a = ap.parse_args()

    path = os.path.abspath(os.path.expanduser(a.tokens))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(TOKENS_TEMPLATE)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        sys.exit(f"\nFirst run: I created the tokens file here:\n\n    {path}\n\n"
                 "Open it, paste your Inferway API tokens (one per line), save it,\n"
                 "then run this script again.\n")

    with open(path) as f:
        keys = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
    keys = list(dict.fromkeys(keys))
    if not keys:
        sys.exit(f"\nNo tokens found yet in:\n\n    {path}\n\n"
                 "Paste your Inferway API tokens there (one per line), save it,\n"
                 "then run this script again.\n")
    pool = KeyPool(keys)
    http = httpx.AsyncClient(timeout=httpx.Timeout(connect=15, read=300, write=60, pool=None),
                             limits=httpx.Limits(max_connections=200))
    log(f"loaded {len(keys)} tokens, model={MODEL}, listening on http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
