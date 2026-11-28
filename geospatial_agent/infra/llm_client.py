"""Unified LLM wrapper used by the evaluated agents (backend of GeoSpatialAgent and baselines).

For live evaluation, set the credential for the selected SDK in the local environment
(see .env.example). The alternate backend also requires a model ID from the caller or EVAL_MODEL.

Empty responses raise EmptyResponse; the runners record such rows as status="invalid_environment"
and exclude them from the denominator (they can be re-run with --only-invalid).
"""
import os, sys, json, time, threading

GPT_SEM = threading.Semaphore(int(os.environ.get("GPT_MAX_CONCURRENCY", "2")))   # optional client-side throttle


class LLMError(Exception):
    pass


class EmptyResponse(LLMError):   # empty / wedged response -> invalid_environment, retried on resume, not scored
    pass


def _require(var):
    if not os.environ.get(var):
        raise LLMError(f"environment variable {var} is not set (see .env.example)")


# -------- Claude (main evaluation backend) --------
def claude_chat(messages, model="claude-sonnet-4-6", max_tokens=2048, system=None, tools=None, temperature=None, timeout=120, max_retries=6):
    import anthropic
    _require("ANTHROPIC_API_KEY")
    kw = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system: kw["system"] = system
    if tools: kw["tools"] = tools
    if temperature is not None: kw["temperature"] = temperature
    try:
        c = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
        m = c.messages.create(**kw)
    except anthropic.APIError as e:
        raise LLMError(f"Anthropic request failed ({type(e).__name__})") from None
    text = "".join(b.text for b in m.content if b.type == "text")
    tool_uses = [{"id": b.id, "name": b.name, "input": b.input} for b in m.content if b.type == "tool_use"]
    if not text and not tool_uses:
        raise EmptyResponse("claude empty content")
    return {"text": text, "tool_uses": tool_uses, "stop_reason": m.stop_reason,
            "usage": {"in": m.usage.input_tokens, "out": m.usage.output_tokens}, "raw": m}


# -------- GPT (spot-check backend) --------
def gpt_chat(messages, model=None, max_tokens=None, tools=None, timeout=180, max_retries=6, system=None):
    from openai import APIError, OpenAI
    _require("OPENAI_API_KEY")
    model = model or os.environ.get("EVAL_MODEL")
    if not model:
        raise LLMError("Set EVAL_MODEL or pass a model for the alternate backend")
    if system:
        messages = [{"role": "system", "content": system}, *messages]
    with GPT_SEM:
        kw = {"model": model, "messages": messages}
        if tools: kw["tools"] = tools
        # max_tokens / temperature are intentionally not sent (reasoning models reject or ignore them)
        try:
            c = OpenAI(max_retries=max_retries, timeout=timeout)
            r = c.chat.completions.create(**kw)
        except APIError as e:
            raise LLMError(f"OpenAI request failed ({type(e).__name__})") from None
        ch = r.choices[0]
        text = ch.message.content or ""
        tool_calls = []
        if ch.message.tool_calls:
            for tc in ch.message.tool_calls:
                tool_calls.append({"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments})
        ct = r.usage.completion_tokens if r.usage else None
        if (ct == 0 or ct is None) and not text and not tool_calls:
            raise EmptyResponse("gpt empty/zero-token")
        return {"text": text, "tool_uses": tool_calls, "finish_reason": ch.finish_reason,
                "usage": {"out": ct}, "raw": r}


# -------- unified entry --------
def chat(messages, backend="claude", **kw):
    if backend == "claude": return claude_chat(messages, **kw)
    if backend == "gpt": return gpt_chat(messages, **kw)
    raise ValueError(backend)


# -------- health check --------
def health_check(backend="claude"):
    """Return {backend, chat_ok, latency_s | chat_err}: one minimal round-trip through the SDK."""
    out = {"backend": backend, "chat_ok": False}
    try:
        t0 = time.time()
        if backend == "claude":
            r = claude_chat([{"role": "user", "content": "say OK"}], max_tokens=10, timeout=30, max_retries=0)
        else:
            r = gpt_chat([{"role": "user", "content": "say OK"}], timeout=30, max_retries=0)
        out["chat_ok"] = bool(r["text"]); out["latency_s"] = round(time.time() - t0, 2)
    except Exception as e:
        out["chat_err"] = f"{type(e).__name__}: {str(e)[:100]}"
    return out


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "claude"
    print(json.dumps(health_check(be), ensure_ascii=False, indent=2))
