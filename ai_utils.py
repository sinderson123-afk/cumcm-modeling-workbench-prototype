"""
ai_utils.py — Shared AI API utilities for all agents.
=========================================================
Provides unified API calls (DeepSeek sync/stream + Gemini sync + Qwen sync),
rate limiting, and shared diagnostic prompt templates.

Usage:
  from ai_utils import call_deepseek_sync, call_deepseek_stream, call_gemini_sync, call_qwen_sync
"""

import json
import time
import re
import urllib.request
import urllib.error
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import DEEPSEEK_KEY, GEMINI_KEY, GEMINI_MODEL, GEMINI_REASONER_MODEL, GEMINI_CODER_MODEL, DASHSCOPE_KEY, LOCAL_OPENAI_BASE, LOCAL_OPENAI_KEY

# ═══════════════════════════════════════
# Constants
# ═══════════════════════════════════════

DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
DS_TIMEOUT = 120
DS_MAX_TOKENS = 2048

# Rate limiting (shared across all agents)
DS_RATE_WINDOW = 600       # 10 minute sliding window
DS_RATE_MAX_CALLS = 30     # Max calls per window
_ds_call_times = []        # Global rate counter


# ═══════════════════════════════════════
# Rate limiter
# ═══════════════════════════════════════

def _ds_rate_check() -> bool:
    """Sliding window rate check."""
    global _ds_call_times
    now = time.time()
    cutoff = now - DS_RATE_WINDOW
    _ds_call_times = [t for t in _ds_call_times if t > cutoff]
    return len(_ds_call_times) < DS_RATE_MAX_CALLS


def _ds_record_call():
    """Record one DeepSeek API call."""
    _ds_call_times.append(time.time())


def ds_rate_remaining() -> int:
    """Returns remaining calls in current window."""
    now = time.time()
    cutoff = now - DS_RATE_WINDOW
    alive = [t for t in _ds_call_times if t > cutoff]
    return max(0, DS_RATE_MAX_CALLS - len(alive))


def deepseek_is_configured() -> bool:
    """Return whether DeepSeek calls can be attempted in this process.

    Callers use this read-only capability check to avoid sleeping and retrying
    when no API credential is configured.  The credential itself is never
    exposed.
    """
    return bool(DEEPSEEK_KEY)


# ═══════════════════════════════════════
# Prompt Template Engine (Dify-inspired variable substitution)
# ═══════════════════════════════════════

def render_template(template: str, variables: dict) -> str:
    """
    类 Dify Prompt 模板引擎。支持:
      - {variable} 变量替换
      - {?if var}block{/if} 条件块 (var 为 truthy 时保留)
      - {?if !var}block{/if} 条件块 (var 为 falsy 时保留)

    示例:
      render_template("求 {problem} 的最优{?if method}，使用{method}{/if}方案",
                      {"problem": "运输问题", "method": "线性规划"})
      → "求 运输问题 的最优，使用线性规划方案"
    """
    # 处理条件块 {?if var}...{/if}
    def _replace_cond(m):
        negate = m.group(1) == "!"
        var_name = m.group(2).strip()
        body = m.group(3)
        val = variables.get(var_name)
        is_truthy = bool(val) if not negate else not bool(val)
        return body if is_truthy else ""

    result = re.sub(
        r'\{\?if\s+(!)?(\w+)\}(.*?)\{/if\}',
        _replace_cond, template, flags=re.DOTALL
    )

    # 处理普通变量 {variable}
    for key, val in variables.items():
        result = result.replace("{" + key + "}", str(val) if val is not None else "")

    return result


# ═══════════════════════════════════════
# Core API
# ═══════════════════════════════════════

def call_deepseek_sync(prompt: str, max_tokens: int = 512, system_prompt: str = "") -> str | None:
    """
    Synchronous DeepSeek API call (non-streaming, short response).

    Args:
      prompt: User message content
      max_tokens: Response length limit
      system_prompt: Optional system role message

    Returns: Response text, or None on failure / rate limit.
    """
    if not DEEPSEEK_KEY:
        return None

    if not _ds_rate_check():
        return None

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": max_tokens
    }).encode("utf-8")

    for attempt in range(3):
        try:
            _ds_record_call()
            req = urllib.request.Request(
                DEEPSEEK_URL,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {DEEPSEEK_KEY}"
                }
            )
            with urllib.request.urlopen(req, timeout=DS_TIMEOUT) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"].strip()

        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5)
            elif e.code == 401:
                return None
            else:
                if attempt < 2:
                    time.sleep([2, 5][attempt])
        except Exception:
            if attempt < 2:
                time.sleep([2, 5][attempt])

    return None


def call_deepseek_stream(prompt: str, system_prompt: str = "", max_tokens: int = DS_MAX_TOKENS) -> str:
    """
    Streaming DeepSeek API call. Types response to terminal in real-time.

    Args:
      prompt: User message content
      system_prompt: Optional system role message
      max_tokens: Response length limit

    Returns: Full response text.
    """
    if not DEEPSEEK_KEY:
        print("[ERROR] DeepSeek API key not configured.")
        return ""

    if not _ds_rate_check():
        print("[WARN] DeepSeek rate limit reached. Try again later.")
        return ""

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.3,
        "max_tokens": max_tokens
    }).encode("utf-8")

    full_text = ""
    try:
        _ds_record_call()
        req = urllib.request.Request(
            DEEPSEEK_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {DEEPSEEK_KEY}"
            }
        )
        with urllib.request.urlopen(req, timeout=DS_TIMEOUT) as resp:
            buffer = b""
            while True:
                chunk = resp.read(1)
                if not chunk:
                    break
                buffer += chunk
                if chunk == b"\n":
                    line = buffer.decode("utf-8", errors="replace").strip()
                    buffer = b""
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                        choices = obj.get("choices", [])
                        if choices:
                            content = choices[0].get("delta", {}).get("content", "")
                            if content:
                                sys.stdout.write(content)
                                sys.stdout.flush()
                                full_text += content
                    except json.JSONDecodeError:
                        pass
    except Exception as e:
        print(f"\n[ERROR] DeepSeek stream failed: {e}")

    print()
    return full_text


# ═══════════════════════════════════════
# Gemini API (used by Agent3 Reasoner + Coder)
# ═══════════════════════════════════════

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Gemini rate limiting (separate from DeepSeek)
GS_RATE_WINDOW = 600        # 10 minute sliding window
GS_RATE_MAX_CALLS = 60      # Max calls per window
_gs_call_times = []


def _gs_rate_check() -> bool:
    now = time.time()
    cutoff = now - GS_RATE_WINDOW
    global _gs_call_times
    _gs_call_times = [t for t in _gs_call_times if t > cutoff]
    return len(_gs_call_times) < GS_RATE_MAX_CALLS


def _gs_record_call():
    _gs_call_times.append(time.time())


def _call_local_proxy(prompt: str, system_prompt: str = "",
                      model: str = None, timeout_seconds: float = 120.0) -> str | None:
    """Attempt call via the optional OpenAI-compatible endpoint (LOCAL_OPENAI_BASE)."""
    if not LOCAL_OPENAI_BASE:
        return None
    try:
        url = f"{LOCAL_OPENAI_BASE}/chat/completions"
        model_id = model or GEMINI_MODEL
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps({
            "model": model_id,
            "messages": messages,
            "timeout": timeout_seconds
        }, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {LOCAL_OPENAI_KEY}"
            }
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
    except Exception:
        return None
    return None


def call_gemini_sync(prompt: str, system_prompt: str = "",
                     max_tokens: int = 2048, temperature: float = 0.3,
                     model: str = None, thinking_budget: int = None,
                     response_mime_type: str = None,
                     timeout_seconds: float = DS_TIMEOUT) -> str | None:
    """
    Synchronous Gemini API call.
    If LOCAL_OPENAI_BASE is set, that OpenAI-compatible endpoint is tried first;
    otherwise (the default) the official Google Gemini API (GEMINI_KEY) is used.

    Args:
      model: Specific Gemini model ID. Defaults to GEMINI_MODEL.
      thinking_budget: Max tokens for model thinking. 0 = disable (for flash).
                       models >= 128 (for 2.5-pro). None = omit (model default).
    """
    # 1. 可选：用户显式配置的 OpenAI 兼容端点
    if LOCAL_OPENAI_BASE:
        proxy_resp = _call_local_proxy(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model or GEMINI_MODEL,
            timeout_seconds=min(timeout_seconds, 120.0)
        )
        if proxy_resp:
            return proxy_resp

    # 2. 回退到官方 Google Gemini API
    if not GEMINI_KEY:
        return None

    if not _gs_rate_check():
        return None

    model_id = model or GEMINI_MODEL
    url = f"{GEMINI_BASE}/{model_id}:generateContent?key={GEMINI_KEY}"

    # Build generation config — only include recognized parameters
    gen_config = {
        "maxOutputTokens": max_tokens,
        "temperature": temperature
    }
    if thinking_budget is not None:
        gen_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    if response_mime_type:
        gen_config["responseMimeType"] = response_mime_type

    # Build request body — NEVER include null values
    body = {
        "contents": [{"parts": [{"text": prompt}], "role": "user"}],
        "generationConfig": gen_config
    }
    if system_prompt:
        body["system_instruction"] = {"parts": [{"text": system_prompt}]}

    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")

    last_error = None
    for attempt in range(3):
        try:
            _gs_record_call()
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                candidates = result.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {})
                    parts_list = content.get("parts", [])
                    if parts_list:
                        return parts_list[0].get("text", "").strip()
                    else:
                        # Model returned empty content — log and return None
                        finish = candidates[0].get("finishReason", "?")
                        last_error = f"empty_content (finishReason={finish})"
                        break  # Don't retry — model finished with no output
                else:
                    # No candidates at all — possibly blocked by safety filter
                    block_reason = result.get("promptFeedback", {}).get("blockReason", "unknown")
                    last_error = f"no_candidates (blockReason={block_reason})"
                    break  # Don't retry — content was blocked

        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass

            if e.code == 429:
                # Rate limited — wait and retry
                time.sleep([3, 5, 8][attempt] if attempt < 3 else 5)
                last_error = f"HTTP 429 (rate limited)"
                continue
            elif e.code == 400:
                # Bad request — diagnose and fix if possible
                last_error = f"HTTP 400: {error_body}"
                # If thinkingConfig caused the error, remove it
                if "thinkingConfig" in gen_config and any(k in error_body.lower() for k in ["thinking", "budget"]):
                    del gen_config["thinkingConfig"]
                    body["generationConfig"] = gen_config
                    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    continue
                # If system_instruction caused the error, remove it
                if "system_instruction" in body and "systeminstruction" in error_body.lower().replace("_", ""):
                    del body["system_instruction"]
                    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    continue
                # Otherwise don't retry — it's a structural problem
                break
            elif e.code >= 500:
                # Server error — retry
                time.sleep([2, 4, 6][attempt] if attempt < 3 else 6)
                last_error = f"HTTP {e.code} (server error)"
                continue
            else:
                # Other client error — don't retry
                last_error = f"HTTP {e.code}: {error_body}"
                break

        except urllib.error.URLError as e:
            # Network error (DNS, SSL, connection refused, timeout)
            last_error = f"Network: {e.reason}"
            if attempt < 2:
                time.sleep(2)
                continue

        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < 2:
                time.sleep(2)
                continue

    # All retries exhausted — log the error for debugging
    import sys
    print(f"  [Gemini] call failed after {attempt+1} attempt(s): {last_error}", file=sys.stderr)
    return None


# ═══════════════════════════════════════
# Qwen (DashScope) — sync text calls (separate rate limiter)
# ═══════════════════════════════════════

QWEN_MODEL = "qwen-max"
QS_RATE_WINDOW = 600        # 10 minute sliding window
QS_RATE_MAX_CALLS = 60      # Max calls per window
_qs_call_times = []


def _qs_rate_check() -> bool:
    now = time.time()
    cutoff = now - QS_RATE_WINDOW
    global _qs_call_times
    _qs_call_times = [t for t in _qs_call_times if t > cutoff]
    return len(_qs_call_times) < QS_RATE_MAX_CALLS


def _qs_record_call():
    _qs_call_times.append(time.time())


def call_qwen_sync(prompt: str, max_tokens: int = 1024,
                   system_prompt: str = "", model: str = QWEN_MODEL) -> str | None:
    """
    Synchronous Qwen (DashScope) text call. Returns response text or None on failure.
    Uses the `dashscope` SDK (same as Graph_Anchor_Mapper / Smart_Batch_Appender).
    Does NOT count against the DeepSeek or Gemini rate limiters.

    Args:
      model: DashScope text model ID. Defaults to qwen-max.
    """
    if not DASHSCOPE_KEY:
        return None

    if not _qs_rate_check():
        print("  [Qwen] rate limit reached", file=sys.stderr)
        return None

    try:
        import dashscope
        dashscope.api_key = DASHSCOPE_KEY
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        _qs_record_call()
        resp = dashscope.Generation.call(
            model=model,
            messages=messages,
            result_format="message",
            max_tokens=max_tokens,
        )
        if getattr(resp, "status_code", None) == 200:
            return resp.output.choices[0]["message"]["content"].strip()
        print(f"  [Qwen] call failed: status={getattr(resp, 'status_code', '?')} "
              f"{getattr(resp, 'message', '')}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"  [Qwen] call failed: {type(e).__name__}: {e}", file=sys.stderr)
        return None
