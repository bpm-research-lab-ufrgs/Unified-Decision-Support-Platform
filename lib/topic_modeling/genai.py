import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*google.generativeai.*")

import google.generativeai as genai
from openai import OpenAI
import json
import re

import logging
import os
import threading
import traceback
import time
import unicodedata
from utils.formatters import format_duration

# Set up logging for GenAI module
from utils.project_manager import get_project_dir
log_dir = get_project_dir("logs")
logger = logging.getLogger("genai_naming")
logger.setLevel(logging.INFO)

# Only add handler if it doesn't already exist to avoid duplicate logs in loops
if not logger.handlers:
    fh = logging.FileHandler(os.path.join(log_dir, 'genai_naming.log'), encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s - [%(levelname)s] - %(message)s'))
    logger.addHandler(fh)

# In-memory tracking of the last GenAI API error for UI presentation
_state_lock = threading.Lock()
_last_genai_error = None
_gemini_models_cache = {}
_gemini_working_model_cache = {}
_groq_models_cache = {}
_configured_gemini_key = None


_PROVIDER_KEY_RE = re.compile(
    r"(?:^|(?<=[^0-9A-Za-z\-_.]))"
    r"(AIza[0-9A-Za-z\-_]{31,60}"
    r"|AQ\.[0-9A-Za-z\-_.]{20,300}"
    r"|gsk_[0-9A-Za-z\-_]{20,200}"
    r"|sk-ant-[0-9A-Za-z\-_]{20,300}"
    r"|sk-[0-9A-Za-z\-_]{20,300}"
    r"|hf_[0-9A-Za-z]{20,120})"
)
_KEY_PREFIX_RE = re.compile(
    r"^\s*(?:export\s+)?"
    r"(?:[A-Za-z0-9_.-]*?(?:api[_-]?key|token|secret)\s*[:=]\s*"
    r"|Bearer\s+|x-goog-api-key\s*[:=]\s*|x-api-key\s*[:=]\s*)",
    flags=re.IGNORECASE,
)


def _sanitize_api_key(api_key: str | None) -> tuple[str, dict | None]:
    """
    Aggressively cleans and extracts a pasted API key so invisible Unicode characters,
    non-breaking spaces, accidental internal whitespace, quotes, or shell/header prefixes
    (e.g. GEMINI_API_KEY="...", Bearer ...) do not trigger illegal HTTP/gRPC header errors,
    while preserving arbitrarily long keys (such as 200+ char OpenAI sk-proj-... keys).
    Returns (cleaned_key, error_info_or_none).
    """
    if api_key is None or not str(api_key).strip():
        return "", None

    normalized = unicodedata.normalize("NFKC", str(api_key))
    # Strip invisible zero-width formatting characters (ZWSP, ZWNJ, ZWJ, BOM, bidi marks)
    normalized = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", normalized)
    stripped = _KEY_PREFIX_RE.sub("", normalized).strip().strip("'\"“”‘’`<>(){}[],;").strip()

    # Fast path for clean single tokens (preserves arbitrary key lengths without regex truncation)
    if (
        len(stripped) >= 8
        and not re.search(r"\s", stripped)
        and all(0x21 <= ord(ch) <= 0x7E for ch in stripped)
    ):
        return stripped, None

    # Extract intact canonical provider token if surrounded by prose/punctuation
    m = _PROVIDER_KEY_RE.search(stripped)
    if m:
        return m.group(1), None

    # Compact away whitespace, quotes, brackets, punctuation wrappers, and non-printable/non-ASCII chars
    compacted = re.sub(r"[\s'\"“”‘’`<>(){}\[\],;]+", "", stripped)
    compacted = re.sub(r"[^\x21-\x7E]", "", compacted)

    if len(compacted) >= 8:
        m = _PROVIDER_KEY_RE.search(compacted)
        if m and len(m.group(1)) >= len(compacted) - 4:
            return m.group(1), None
        return compacted, None

    return "", {
        "code": "INVALID_KEY_CHARS",
        "category": "Malformed API Key (Illegal Characters)",
        "message": (
            "The provided API key does not contain enough valid ASCII key characters "
            "after removing spaces and non-ASCII/invisible characters."
        ),
        "advice": (
            "Re-copy your API key directly from your provider console without extra spaces, "
            "line breaks, or special characters. Or switch to **1st: Local Offline (`argostranslate` + `CTranslate2`)**, "
            "**2nd: Groq (`LLaMA 3`)**, or **3rd: another supported provider** (`Gemini`, `OpenAI`, `Anthropic`, `Ollama`)."
        ),
    }


def validate_key_for_provider(api_key: str | None, provider: str) -> dict | None:
    """
    Validates that a sanitized key matches the expected provider token prefix so browser
    password-manager autofill (e.g., submitting a saved localhost password instead of an
    OpenAI 'sk-...' key) or cross-provider mixups are caught immediately with clear diagnostics.
    Returns None if valid/unchecked, or an error dict compatible with render_genai_error_card.
    """
    if not provider or provider in ("Ollama (Local)", "None") or provider.startswith("Local Offline"):
        return None
    if api_key is None or not str(api_key).strip():
        return None

    clean_key, key_err = _sanitize_api_key(api_key)
    if key_err:
        return key_err

    masked = (
        f"`{clean_key[:5]}...{clean_key[-4:]}` ({len(clean_key)} chars)"
        if len(clean_key) >= 12
        else f"({len(clean_key)} chars)"
    )

    expected_rules = {
        "OpenAI": (("sk-",), "https://platform.openai.com/api-keys"),
        "Groq (LLaMA 3)": (("gsk_",), "https://console.groq.com/keys"),
        "Gemini": (("AIza", "AQ."), "https://aistudio.google.com/"),
        "Anthropic (Claude)": (("sk-ant-",), "https://console.anthropic.com/settings/keys"),
    }
    rule = expected_rules.get(provider)
    if not rule:
        return None

    expected_prefixes, console_url = rule
    if not any(clean_key.startswith(prefix) for prefix in expected_prefixes):
        expected_plain = " or ".join(f"'{p}...'" for p in expected_prefixes)
        expected_md = " / ".join(f"**`{p}`**" for p in expected_prefixes)
        expected_example = " / ".join(f"`{p}...`" for p in expected_prefixes)
        return {
            "code": "KEY_PROVIDER_MISMATCH",
            "category": f"Invalid Key Format for {provider} (Possible Browser Autofill)",
            "message": (
                f"Expected prefix {expected_plain} for {provider}, but received key {masked}. "
                "When using masked password fields on localhost, browser password managers sometimes "
                "auto-fill a saved account password instead of your API key."
            ),
            "advice": (
                f"**{provider}** keys normally start with {expected_md}, whereas the field currently holds {masked}.\n\n"
                "💡 **Recommended Action:** Enable **'Show API Key in plain text'** below the input box to inspect what was submitted, "
                f"clear any browser password-manager autofill, and paste a valid {expected_example} key from {console_url}.\n\n"
                "**Alternative Options:** **1st:** `argostranslate` + `CTranslate2` (Local Offline for translation), "
                "**2nd:** **Groq (`LLaMA 3`)** (free API), or **3rd:** other providers (`Gemini`, `OpenAI`, `Anthropic`, `Ollama`)."
            ),
        }
    return None


def _configure_gemini_rest(api_key: str) -> None:
    """
    Configures google.generativeai with transport='rest' under a thread lock.
    Using REST avoids gRPC C-core plugin_credentials.cc header-validation failures
    and prevents concurrent ThreadPoolExecutor configuration races.
    """
    global _configured_gemini_key
    with _state_lock:
        if _configured_gemini_key != api_key:
            genai.configure(api_key=api_key, transport="rest")
            _configured_gemini_key = api_key


def _get_gemini_safety_settings() -> dict | None:
    """Relaxed safety thresholds suitable for academic/medical research abstracts."""
    try:
        from google.generativeai.types import HarmCategory, HarmBlockThreshold
        return {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_ONLY_HIGH,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
        }
    except Exception:
        return None


def _extract_gemini_text(response) -> str:
    """
    Safely extracts text from a Gemini response without raising cryptic
    quick-accessor ValueError when candidates are empty or safety-blocked.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        prompt_fb = getattr(response, "prompt_feedback", None)
        block_reason = getattr(prompt_fb, "block_reason", None)
        raise ValueError(f"Gemini returned no candidates (SAFETY/block_reason={block_reason}).")

    cand = candidates[0]
    content = getattr(cand, "content", None)
    parts = getattr(content, "parts", None) or []
    text_chunks = [getattr(p, "text", "") for p in parts if getattr(p, "text", None)]
    if text_chunks:
        return "".join(text_chunks).strip()

    finish_reason = getattr(cand, "finish_reason", None)
    raise ValueError(f"Gemini returned empty parts (finish_reason={finish_reason}).")


def _extract_openai_text(response) -> str:
    """Safely extracts message text from an OpenAI-compatible response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise ValueError("LLM provider returned empty choices.")
    msg = getattr(choices[0], "message", None)
    content = getattr(msg, "content", None)
    if not content or not str(content).strip():
        raise ValueError("LLM provider returned empty message content.")
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(content)).strip()
    if not cleaned:
        raise ValueError("LLM provider returned empty message content.")
    return cleaned


def set_last_genai_error(err_dict: dict):
    global _last_genai_error
    _last_genai_error = err_dict


def get_last_genai_error() -> dict | None:
    global _last_genai_error
    return _last_genai_error


def clear_last_genai_error():
    global _last_genai_error
    _last_genai_error = None


def parse_api_error(error) -> dict:
    """
    Extracts HTTP status codes, categorical causes, and concise user-facing
    resolution advice from provider exceptions (Gemini, Groq, OpenAI, Claude, Ollama).
    """
    err_str = str(error).strip()
    code = None

    # Inspect exception object attributes
    for attr in ['status_code', 'code', 'http_status']:
        val = getattr(error, attr, None)
        if val is not None and str(val).isdigit():
            code = str(val)
            break

    # Look for HTTP status codes in message text
    if not code:
        m = re.search(r'\b(400|401|403|404|429|500|502|503|504)\b', err_str)
        if m:
            code = m.group(1)

    lower_err = err_str.lower()

    if code == '429' or 'resourceexhausted' in lower_err or 'quota' in lower_err or 'rate limit' in lower_err:
        code = code or '429'
        category = 'Quota / Rate Limit Exceeded'
        advice = (
            "Your API rate limit or daily free tier quota has been exhausted. "
            "💡 **Recommended Action:** Try in order: **(1)** Switch to **Local Offline (`argostranslate` + `CTranslate2`)** for unlimited keyless translation; "
            "**(2)** Switch provider to **Groq (`LLaMA 3`)** (free, ultra-fast API at console.groq.com); or "
            "**(3)** Choose another supported provider (**Gemini**, **OpenAI**, **Anthropic**, or local **Ollama**)."
        )
    elif code in ['401', '403'] or any(k in lower_err for k in ['api_key_invalid', 'invalid api key', 'invalid_api_key', 'permission_denied', 'unauthorized']):
        code = code or '401'
        category = 'Invalid or Unauthorized API Key'
        autofill_hint = (
            " Note: If the rejected prefix below does not start with `sk-`, your browser's password manager may have auto-filled "
            "a saved password instead of your API key — toggle **Show API Key in plain text** to inspect the field."
            if "incorrect api key provided" in lower_err else ""
        )
        advice = (
            "The provider rejected your API key." + autofill_hint + " "
            "💡 **Recommended Action:** Re-copy an active key directly from your provider console without spaces, or try in order: "
            "**(1)** **Local Offline (`argostranslate` + `CTranslate2`)**; **(2)** **Groq (`LLaMA 3`)**; or **(3)** another provider (**Gemini**, **OpenAI**, **Anthropic**, or **Ollama**)."
        )
    elif code == '404' or 'notfound' in lower_err or 'not found' in lower_err:
        code = code or '404'
        category = 'Model Endpoint Not Available'
        advice = (
            "The requested model is not available for your API key/tier or region. "
            "💡 **Recommended Action:** Try in order: **(1)** **Local Offline (`argostranslate` + `CTranslate2`)** (for translation); "
            "**(2)** **Groq (`LLaMA 3`)**; or **(3)** another provider (**Gemini**, **OpenAI**, **Anthropic**, or local **Ollama**)."
        )
    elif code in ['500', '502', '503', '504'] or any(k in lower_err for k in ['service unavailable', 'overloaded', 'bad gateway', 'internal error']):
        code = code or '503'
        category = 'Provider Server Temporarily Unavailable'
        advice = (
            "The API provider's servers returned a temporary server error. "
            "💡 **Recommended Action:** Wait a few seconds and retry, or try in order: "
            "**(1)** **Local Offline (`argostranslate` + `CTranslate2`)**; **(2)** **Groq (`LLaMA 3`)**; or **(3)** another provider (**Gemini**, **OpenAI**, **Anthropic**, or **Ollama**)."
        )
    elif 'illegal header' in lower_err or 'invalid_argument' in lower_err or code == '400':
        code = code or '400'
        category = 'Invalid Request or Malformed Key/Header'
        advice = (
            "The API request or key header was rejected as malformed. "
            "💡 **Recommended Action:** Toggle **Show API Key in plain text** and re-paste without spaces/line breaks, or use: "
            "**(1)** **Local Offline (`argostranslate` + `CTranslate2`)**; **(2)** **Groq (`LLaMA 3`)**; or **(3)** another provider (**Gemini**, **OpenAI**, **Anthropic**, or **Ollama**)."
        )
    elif any(k in lower_err for k in ['connection', 'refused', 'timeout', 'network', 'reset by peer', 'eof']):
        code = code or 'CONN_ERR'
        category = 'Connection / Network Error'
        advice = (
            "Failed to reach the API server. "
            "💡 **Recommended Action:** Check your internet connection or use **Local Offline (`argostranslate` + `CTranslate2`)** (or local **Ollama** via `ollama serve`), followed by **Groq (`LLaMA 3`)** or other cloud providers."
        )
    else:
        code = code or 'API_ERR'
        category = 'API Processing Error'
        advice = (
            "An unexpected error was returned by the provider. "
            "💡 **Recommended Action:** Review the technical details below or switch in order to: "
            "**(1)** **Local Offline (`argostranslate` + `CTranslate2`)**; **(2)** **Groq (`LLaMA 3`)**; or **(3)** another provider (**Gemini**, **OpenAI**, **Anthropic**, or **Ollama**)."
        )

    return {
        'code': code,
        'category': category,
        'message': err_str,
        'advice': advice
    }


def render_genai_error_card(error_info):
    """
    Renders an informative, user-friendly error callout in Streamlit
    displaying the API error code, explanation, and resolution guidance.
    """
    import streamlit as st

    if not error_info:
        return

    if not isinstance(error_info, dict):
        error_info = parse_api_error(error_info)

    code = error_info.get("code", "API Error")
    category = error_info.get("category", "Error")
    advice = error_info.get("advice", "")
    raw_msg = error_info.get("message", "")

    st.error(
        f"**🚨 API Error [{code}]: {category}**\n\n"
        f"{advice}"
    )

    with st.expander(f"🔍 Technical API Response Details (Code {code})", expanded=False):
        st.caption("Raw error message returned by the provider:")
        st.code(raw_msg, language="text")


def get_candidate_gemini_models(api_key: str) -> list[str]:
    """
    Returns an ordered list of Gemini model names to try.
    Attempts dynamic model discovery via genai.list_models() if possible,
    and falls back to a tested prioritized list of Gemini models.
    """
    global _gemini_models_cache
    clean_key, _ = _sanitize_api_key(api_key)
    if not clean_key:
        clean_key = str(api_key or "").strip()
    with _state_lock:
        if clean_key in _gemini_models_cache:
            return list(_gemini_models_cache[clean_key])

    fallback_candidates = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-2.5-flash",
    ]

    try:
        _configure_gemini_rest(clean_key)
        discovered = []
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", [])
            if "generateContent" in methods:
                name = m.name.replace("models/", "")
                discovered.append(name)
        if discovered:
            ordered = [c for c in fallback_candidates if c in discovered]
            for d in discovered:
                if d not in ordered and "flash" in d.lower():
                    ordered.append(d)
            for d in discovered:
                if d not in ordered:
                    ordered.append(d)
            with _state_lock:
                _gemini_models_cache[clean_key] = ordered
            return list(ordered)
    except Exception as e:
        logger.warning(f"Could not query Gemini models list dynamically: {e}")

    with _state_lock:
        _gemini_models_cache[clean_key] = fallback_candidates
    return list(fallback_candidates)


# Deterministic greedy decoding temperature (T = 0.0) for zero-shot topic labeling,
# grounded in Pham et al. (2024, NAACL, TopicGPT) and Khandelwal (2025) to maximize
# cross-run lexical reproducibility and suppress domain hallucinations.
DEFAULT_LABELING_TEMPERATURE = 0.0

GROQ_DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
GROQ_TRANSLATION_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
]
_GROQ_EXCLUDED_MODEL_TOKENS = ("whisper", "orpheus", "tts", "guard", "safeguard")
OPENAI_CANDIDATE_MODELS = ["gpt-6-luna", "gpt-5.4-mini", "gpt-4o-mini"]
ANTHROPIC_CANDIDATE_MODELS = ["claude-haiku-5-5", "claude-haiku-4-5"]


def get_candidate_groq_models(
    api_key: str,
    preferred_order: list[str] | None = None,
    client=None,
) -> list[str]:
    """
    Returns an ordered list of Groq chat models accessible to the provided API key.
    Queries Groq's /openai/v1/models endpoint dynamically so account-restricted
    (e.g., Enterprise-only) models are skipped, and falls back to preferred_order.
    """
    global _groq_models_cache
    order_ref = list(preferred_order or GROQ_DEFAULT_MODELS)
    clean_key, _ = _sanitize_api_key(api_key)
    if not clean_key:
        clean_key = str(api_key or "").strip()

    with _state_lock:
        discovered = _groq_models_cache.get(clean_key)

    if discovered is None:
        try:
            probe_client = client or OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=clean_key,
                timeout=10.0,
            )
            models_page = probe_client.models.list()
            raw_models = getattr(models_page, "data", None) or []
            found = []
            for m in raw_models:
                m_id = str(getattr(m, "id", "") or "").strip()
                if not m_id:
                    continue
                if any(tok in m_id.lower() for tok in _GROQ_EXCLUDED_MODEL_TOKENS):
                    continue
                if m_id not in found:
                    found.append(m_id)
            if found:
                discovered = found
                with _state_lock:
                    _groq_models_cache[clean_key] = list(discovered)
        except Exception as e:
            logger.warning(f"Could not query Groq models list dynamically: {e}")

    if discovered:
        ordered = [c for c in order_ref if c in discovered]
        for d in discovered:
            if d not in ordered:
                ordered.append(d)
        if ordered:
            return ordered

    return order_ref


def _call_groq_chat(
    api_key: str,
    system_prompt: str,
    prompt: str,
    temperature: float,
    models: list[str] | None = None,
    json_mode: bool = False,
    timeout: float | None = None,
    stop_on_rate_limit: bool = False,
) -> str:
    """Calls Groq OpenAI-compatible chat completions across accessible production models."""
    client_kwargs = {"base_url": "https://api.groq.com/openai/v1", "api_key": api_key}
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    client = OpenAI(**client_kwargs)
    candidate_models = get_candidate_groq_models(api_key, preferred_order=models, client=client)

    last_err = None
    for gm in candidate_models:
        try:
            req_kwargs = {
                "model": gm,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            }
            if gm.startswith("openai/gpt-oss"):
                req_kwargs["reasoning_effort"] = "low"
            if json_mode:
                req_kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**req_kwargs)
            return _extract_openai_text(response)
        except Exception as ex:
            last_err = ex
            err_sl = str(ex).lower()
            logger.warning(f"Groq model '{gm}' failed: {ex}")
            stop_tokens = ["401", "403", "invalid_api_key"]
            if stop_on_rate_limit:
                stop_tokens.extend(["429", "rate limit", "quota"])
            if any(tok in err_sl for tok in stop_tokens):
                break
    raise last_err


def _call_openai_chat(
    api_key: str,
    system_prompt: str,
    prompt: str,
    temperature: float,
    json_mode: bool = False,
    timeout: float | None = None,
) -> str:
    """Calls OpenAI chat completions across active mini/efficient models."""
    client_kwargs = {"api_key": api_key}
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    client = OpenAI(**client_kwargs)

    last_err = None
    for om in OPENAI_CANDIDATE_MODELS:
        try:
            req_kwargs = {
                "model": om,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            }
            # GPT-5.x / GPT-6 models require reasoning_effort="none" when temperature is supplied.
            if om.startswith(("gpt-5", "gpt-6")):
                req_kwargs["reasoning_effort"] = "none"
            if json_mode:
                req_kwargs["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**req_kwargs)
            return _extract_openai_text(response)
        except Exception as ex:
            last_err = ex
            err_sl = str(ex).lower()
            logger.warning(f"OpenAI model '{om}' failed: {ex}")
            if any(tok in err_sl for tok in ["401", "403", "429", "invalid_api_key", "insufficient_quota", "rate limit"]):
                break
    raise last_err


def _call_anthropic_messages(
    api_key: str,
    prompt: str,
    temperature: float,
    max_tokens: int = 1500,
    timeout: int = 45,
) -> str:
    """Calls Anthropic Messages API across active Claude Haiku models."""
    import urllib.request
    import urllib.error

    last_err = None
    for cm in ANTHROPIC_CANDIDATE_MODELS:
        payload = {
            "model": cm,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Claude 5.5+ models reject sampling parameters such as temperature with HTTP 400.
        if "haiku-4" in cm:
            payload["temperature"] = temperature

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_payload = json.loads(resp.read().decode("utf-8"))
                return resp_payload["content"][0]["text"].strip()
        except urllib.error.HTTPError as http_err:
            body = http_err.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"HTTP {http_err.code}: {body or http_err.reason}")
            logger.warning(f"Anthropic model '{cm}' failed: {last_err}")
            if http_err.code in (401, 403, 429):
                break
        except Exception as ex:
            last_err = ex
            logger.warning(f"Anthropic model '{cm}' failed: {ex}")
    raise last_err


def _call_ollama_chat(
    system_prompt: str,
    prompt: str,
    temperature: float,
    json_mode: bool = False,
) -> str:
    """Calls local Ollama OpenAI-compatible endpoint using llama3."""
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    req_kwargs = {
        "model": "llama3",
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    if json_mode:
        req_kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**req_kwargs)
    return _extract_openai_text(response)


def _format_weighted_kw_list(items, limit: int = 25) -> str:
    """
    Formats a list of (word, weight) tuples or plain strings into a ranked string
    preserving relative relevance weights, e.g. 'neural network (1.00), deep learning (0.84)'.
    """
    if not items:
        return "None"
    sliced = list(items)[:limit]
    formatted = []
    for entry in sliced:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            w_str = str(entry[0]).strip()
            try:
                wt = float(entry[1])
                formatted.append(f"{w_str} ({wt:.2f})")
            except (ValueError, TypeError):
                formatted.append(w_str)
        elif isinstance(entry, dict) and "word" in entry:
            w_str = str(entry["word"]).strip()
            wt = entry.get("weight")
            if wt is not None:
                formatted.append(f"{w_str} ({float(wt):.2f})")
            else:
                formatted.append(w_str)
        else:
            formatted.append(str(entry).strip())
    return ", ".join(formatted)


def _format_topic_context_for_prompt(topic_payload, max_keywords_per_model: int = 25) -> str:
    """
    Converts either a legacy list of keywords or a rich dictionary containing
    weighted BERTopic keywords, weighted GSDMM keywords, and Consensus Core medoid titles
    into a structured taxonomic evidence block for the LLM prompt.
    """
    if isinstance(topic_payload, dict):
        b_weighted = topic_payload.get("bert_weighted") or topic_payload.get("bert_words") or []
        g_weighted = topic_payload.get("gsdmm_weighted") or topic_payload.get("gsdmm_words") or []
        nmf_weighted = topic_payload.get("weighted_words") or []
        plain_words = topic_payload.get("words") or []
        medoid_titles = topic_payload.get("medoid_titles") or []
        doc_count = topic_payload.get("doc_count")
        consensus_pct = topic_payload.get("consensus_pct")

        lines = []
        meta_parts = []
        if doc_count is not None:
            meta_parts.append(f"Cluster Volume: {doc_count} papers")
        if consensus_pct is not None:
            meta_parts.append(f"Dual-Model Consensus: {consensus_pct:.1f}%")
        if meta_parts:
            lines.append("    • " + " | ".join(meta_parts))

        if b_weighted or g_weighted:
            if b_weighted:
                lines.append(
                    f"    • BERTopic Contextual Keywords (ranked by normalized c-TF-IDF weight): "
                    f"{_format_weighted_kw_list(b_weighted, max_keywords_per_model)}"
                )
            if g_weighted:
                lines.append(
                    f"    • GSDMM Lexical Keywords (ranked by posterior relevance weight): "
                    f"{_format_weighted_kw_list(g_weighted, max_keywords_per_model)}"
                )
            # Extract shared lexical anchor roots between BERTopic and GSDMM
            b_roots = set()
            for x in b_weighted[:max_keywords_per_model]:
                w = x[0] if isinstance(x, (list, tuple)) else str(x)
                for tok in str(w).lower().split():
                    if len(tok) > 2:
                        b_roots.add(tok)
            g_roots = set()
            for x in g_weighted[:max_keywords_per_model]:
                w = x[0] if isinstance(x, (list, tuple)) else str(x)
                for tok in str(w).lower().split():
                    if len(tok) > 2:
                        g_roots.add(tok)
            shared = sorted(b_roots.intersection(g_roots))
            if shared:
                lines.append(f"    • High-Priority Consensus Anchor Terms (BERTopic ∩ GSDMM): {', '.join(shared[:12])}")
        elif nmf_weighted:
            lines.append(
                f"    • NMF Basis Keywords (ranked by normalized TF-IDF basis weight): "
                f"{_format_weighted_kw_list(nmf_weighted, max_keywords_per_model)}"
            )
        elif plain_words:
            lines.append(f"    • Top Keywords: {_format_weighted_kw_list(plain_words, max_keywords_per_model)}")

        if medoid_titles:
            clean_titles = [str(t).strip()[:140] for t in medoid_titles[:5] if t and str(t).strip()]
            if clean_titles:
                formatted_titles = " ; ".join([f"[{idx+1}] \"{t}\"" for idx, t in enumerate(clean_titles)])
                lines.append(f"    • Representative Medoid Paper Titles (closest to cluster centroid): {formatted_titles}")

        return "\n".join(lines) if lines else "    • Keywords: None"

    # Legacy list/tuple of words or (word, weight) pairs
    if isinstance(topic_payload, (list, tuple)):
        return f"    • Top Keywords (ordered by relevance): {_format_weighted_kw_list(topic_payload, max_keywords_per_model * 2)}"

    return f"    • Keywords: {str(topic_payload)}"


def _build_global_theme_directive(global_theme_query: str = None) -> str:
    """
    Builds a hierarchical domain-anchoring directive (Pham et al., 2024 - TopicGPT)
    when the user specifies an overarching corpus theme or Boolean search query.
    """
    if not global_theme_query or not str(global_theme_query).strip():
        return ""
    try:
        from .ensemble import parse_boolean_theme_query
        parsed = parse_boolean_theme_query(global_theme_query)
    except Exception:
        parsed = {"raw_query": str(global_theme_query).strip(), "positive_phrases": [], "negative_phrases": []}

    raw_q = parsed.get("raw_query") or str(global_theme_query).strip()
    pos_p = parsed.get("positive_phrases", [])
    neg_p = parsed.get("negative_phrases", [])

    pos_str = ", ".join(f"'{p}'" for p in pos_p) if pos_p else f"'{raw_q}'"
    neg_clause = (
        f"\n        - NEGATIVE SCOPE EXCLUSION (`NOT` operands): Never frame or name any topic around these excluded concepts: {', '.join(neg_p)}."
        if neg_p else ""
    )

    return f"""
        OVERARCHING CORPUS MACRO-THEME (HIERARCHICAL SUB-TOPIC FRAMING):
        - This entire document collection was retrieved under the global thematic scope: `{raw_q}` (Macro-Anchor Concepts: {pos_str}).
        - CRITICAL: Do NOT name any cluster using only the generic macro-theme itself (e.g., avoid generic labels that merely repeat {pos_str}).
        - Instead, identify the SPECIFIC sub-discipline, methodological paradigm, clinical/engineering mechanism, or application niche that distinguishes each topic WITHIN `{raw_q}`.{neg_clause}
    """


def generate_topic_name(
    api_key,
    provider,
    words,
    total_topics: int = None,
    temperature: float = DEFAULT_LABELING_TEMPERATURE,
    global_theme_query: str = None,
    max_label_words: int = None,
    max_keywords_per_model: int = 25
):
    """
    Generate a topic name and description using the specified LLM provider.
    Supports both plain keyword lists and rich weighted payloads (with BERTopic c-TF-IDF weights,
    GSDMM posterior weights, and Consensus Core medoid paper titles).
    Uses deterministic greedy decoding (temperature=0.0 by default, per Pham et al., 2024).
    """
    logger.info(f"--- New Single Topic Naming Request ---")
    logger.info(f"Provider: {provider} (temperature={temperature})")
    
    if provider != "Ollama (Local)":
        api_key, key_err = _sanitize_api_key(api_key)
        if not key_err:
            key_err = validate_key_for_provider(api_key, provider)
        if key_err:
            set_last_genai_error(key_err)
            return {"name": f"Error: {key_err['code']}", "description": key_err["message"], "error_info": key_err}

    if not api_key and provider != "Ollama (Local)":
        logger.warning("Request blocked: No API key provided for a provider that requires one.")
        err_info = {
            "code": "NO_KEY",
            "category": "API Key Required",
            "message": "No API key was provided.",
            "advice": "Please enter a valid API key for your chosen provider."
        }
        set_last_genai_error(err_info)
        return {"name": "Unnamed Topic", "description": "No API key provided.", "error_info": err_info}
        
    if max_label_words is not None and int(max_label_words) >= 2:
        mw = int(max_label_words)
        word_limit_rule = f"PREFER 2 TO {mw} WORDS (STRICTLY MAXIMUM {mw} WORDS, e.g. 'Deep Neural Networks', 'Clinical Decision Support')"
        max_words_desc = f"max {mw} words"
    elif total_topics is None or total_topics <= 15:
        word_limit_rule = "PREFER 2 TO 3 WORDS for taxonomic specificity (STRICTLY MAXIMUM 3 WORDS ONLY, e.g. 'Graph Neural Networks', 'Predictive Process Monitoring')"
        max_words_desc = "max 3 words"
    else:
        word_limit_rule = "PREFER 2 TO 4 WORDS for fine-grained taxonomic precision (STRICTLY MAXIMUM 4 WORDS ONLY)"
        max_words_desc = "max 4 words"

    formatted_context = _format_topic_context_for_prompt(words, max_keywords_per_model=max_keywords_per_model)
    global_theme_block = _build_global_theme_directive(global_theme_query)

    prompt = f"""
    You are an expert academic taxonomist. Analyze the following topic cluster evidence (including normalized keyword relevance weights in [0.00, 1.00] where 1.00 is the dominant anchor term, and representative medoid paper titles):
{formatted_context}
{global_theme_block}
    Please provide a concise, specific academic title that captures the central research theme ({word_limit_rule}), 
    and a substantive 1-sentence description explaining the theme's core focus.
    
    WEIGHT INTERPRETATION & GUARDRAILS AGAINST HALLUCINATION:
    - Pay strict attention to the numerical weights in parentheses: a term with weight (1.00) compared to (0.45) is over twice as central to the cluster, whereas terms with (1.00) and (0.94) are co-dominant pillars.
    - When Representative Medoid Paper Titles are provided, use them to disambiguate how the weighted keywords interact in real articles from this cluster.
    - Your labels MUST be strictly grounded in established academic ontologies (e.g., Medical Subject Headings (MeSH), ACM Computing Classification System, or IEEE taxonomy).
    - Do NOT invent plausible-sounding but non-existent scientific domains.

    Return ONLY a raw JSON object with the keys 'name' (string, {max_words_desc}) and 'description' (string). Do not use markdown blocks.
    """
    
    start_time = time.time()
    
    try:
        text = ""
        if provider == "Gemini":
            _configure_gemini_rest(api_key)
            model_names_to_try = get_candidate_gemini_models(api_key)
            safety_settings = _get_gemini_safety_settings()
            last_err = None
            for m_name in model_names_to_try:
                try:
                    model = genai.GenerativeModel(
                        model_name=m_name,
                        generation_config={"temperature": temperature},
                        safety_settings=safety_settings,
                    )
                    response = model.generate_content(prompt, request_options={"timeout": 45})
                    text = _extract_gemini_text(response)
                    break
                except Exception as ex:
                    last_err = ex
                    err_str = str(ex)
                    logger.warning(f"Single Gemini model '{m_name}' failed: {err_str}")
                    if any(auth_err in err_str.lower() for auth_err in ["api_key_invalid", "permission_denied", "unauthorized"]) or "401" in err_str or "403" in err_str:
                        break
                    continue
            if not text and last_err:
                raise last_err
            
        elif provider == "Groq (LLaMA 3)":
            text = _call_groq_chat(
                api_key=api_key,
                system_prompt="You are a helpful assistant that labels academic topics.",
                prompt=prompt,
                temperature=temperature,
            )

        elif provider == "OpenAI":
            text = _call_openai_chat(
                api_key=api_key,
                system_prompt="You are a helpful assistant that labels academic topics.",
                prompt=prompt,
                temperature=temperature,
            )

        elif provider == "Anthropic (Claude)":
            text = _call_anthropic_messages(
                api_key=api_key,
                prompt=prompt,
                temperature=temperature,
                max_tokens=300,
                timeout=30,
            )

        elif provider == "Ollama (Local)":
            text = _call_ollama_chat(
                system_prompt="You are a helpful assistant that labels academic topics.",
                prompt=prompt,
                temperature=temperature,
            )
            
        else:
            logger.warning(f"Unknown provider selected: {provider}")
            return {"name": "Topic Not Named", "description": "Select a provider and provide an API key if required."}
            
        # Clean up potential markdown formatting
        if text.startswith('```json'):
            text = text[7:-3].strip()
        elif text.startswith('```'):
            text = text[3:-3].strip()
            
        latency = time.time() - start_time
        logger.info(f"Success ({format_duration(latency)}). Raw LLM Response: {text}")
        
        parsed_json = json.loads(text)
        return parsed_json
            
    except Exception as e:
        latency = time.time() - start_time
        error_info = parse_api_error(e)
        set_last_genai_error(error_info)

        logger.error(f"Failed after {format_duration(latency)}")
        logger.error(f"Exception Message: {error_info['message']}")
        logger.error(f"Stack Trace:\n{traceback.format_exc()}")
            
        return {
            "name": f"Error: {error_info['code']}",
            "description": error_info['message'],
            "error_info": error_info
        }


def generate_batch_topic_names(
    api_key: str,
    provider: str,
    topics_dict: dict,
    chunk_size: int = 25,
    total_topics: int = None,
    temperature: float = DEFAULT_LABELING_TEMPERATURE,
    global_theme_query: str = None,
    max_label_words: int = None,
    max_keywords_per_model: int = 25
) -> dict:
    """
    Generate names and descriptions for topics in batched API calls to prevent rate limiting and prompt truncation.
    Supports both legacy keyword lists and rich weighted payloads (up to 25 weighted BERTopic keywords,
    25 weighted GSDMM keywords, Consensus Core medoid paper titles, and optional Global Theme framing).
    Uses deterministic greedy decoding (temperature=0.0 by default, per Pham et al., 2024).
    Returns: {key: {'name': '...', 'description': '...'}, ...}
    """
    logger.info("--- New Batch Request ---")
    logger.info(f"Provider: {provider} (temperature={temperature})")
    logger.info(f"Topics to name: {len(topics_dict)}")

    if provider != "Ollama (Local)":
        api_key, key_err = _sanitize_api_key(api_key)
        if not key_err:
            key_err = validate_key_for_provider(api_key, provider)
        if key_err:
            set_last_genai_error(key_err)
            return {
                t_id: {"name": f"Error: {key_err['code']}", "description": key_err["message"]}
                for t_id in topics_dict
            }

    if not api_key and provider != "Ollama (Local)":
        logger.warning("Request blocked: No API key provided.")
        return {
            t_id: {"name": f"Topic {t_id}", "description": "No API key provided."}
            for t_id in topics_dict
        }

    num_topics = total_topics if total_topics is not None else len(topics_dict)
    if max_label_words is not None and int(max_label_words) >= 2:
        mw = int(max_label_words)
        word_instruction = (
            f"For EACH topic ID, generate a concise, specific academic title: "
            f"PREFER 2 TO {mw} WORDS (STRICTLY MAXIMUM {mw} WORDS ONLY, e.g., 'Deep Neural Networks', 'Clinical Decision Support'). "
            f"Ensure every topic ID receives a unique, non-duplicated title."
        )
        name_schema = f"Academic Label (2-{mw} words)"
    elif num_topics <= 15:
        word_instruction = (
            "For EACH topic ID, generate a concise, specific academic title: "
            "PREFER 2 TO 3 WORDS (STRICTLY MAXIMUM 3 WORDS ONLY, e.g., 'Graph Neural Networks', 'Predictive Process Monitoring'). "
            "Ensure every topic ID receives a unique, non-duplicated title."
        )
        name_schema = "Academic Label (2-3 words)"
    else:
        word_instruction = (
            "For EACH topic ID, generate a concise, specific academic title: "
            "PREFER 2 TO 4 WORDS for fine-grained taxonomic precision "
            "(STRICTLY MAXIMUM 4 WORDS ONLY). Ensure every topic ID receives a unique, non-duplicated title."
        )
        name_schema = "Academic Label (2-4 words)"

    global_theme_block = _build_global_theme_directive(global_theme_query)

    # Split into chunks of chunk_size to never exceed model context or output limits
    items = list(topics_dict.items())
    all_results = {}

    for chunk_start in range(0, len(items), chunk_size):
        chunk_items = items[chunk_start:chunk_start + chunk_size]
        sub_dict = dict(chunk_items)

        # Format the prompt with weighted topic keyword clusters & medoid titles
        clusters_formatted = "\n\n".join([
            f"  [Topic {t_id}]\n{_format_topic_context_for_prompt(payload, max_keywords_per_model=max_keywords_per_model)}"
            for t_id, payload in sub_dict.items()
        ])

        prompt = f"""
        You are an expert academic taxonomist. Analyze the following topic clusters, including their normalized keyword relevance weights in parentheses (where 1.00 is the most central term in the cluster) and representative medoid paper titles.
        {word_instruction}
        Also provide a substantive 1-sentence academic description for EACH topic ID.
        {global_theme_block}
        WEIGHT INTERPRETATION & GUARDRAILS AGAINST HALLUCINATION:
        - Pay strict attention to the relative keyword weights in parentheses: a term with weight (1.00) vs (0.45) is more than twice as central, whereas (1.00) and (0.92) indicate co-equal pillars.
        - Use the Representative Medoid Paper Titles (when provided) to understand the exact scientific context and avoid generic or ambiguous labels.
        - Your labels MUST be strictly grounded in established academic ontologies (e.g., Medical Subject Headings (MeSH), ACM Computing Classification System, or IEEE taxonomy).
        - Do NOT assign identical names to two different Topic IDs; differentiate sibling clusters by their distinct methodology, application, or sub-domain.

        Topic Clusters:
{clusters_formatted}

        Return ONLY a raw, valid JSON object mapping each topic ID (as a string) to its 'name' and 'description'.
        Do not include markdown code block formatting (e.g. do not wrap in ```json).
        
        Expected JSON schema format:
        {{
          "0": {{"name": "{name_schema}", "description": "1-sentence summary."}},
          "1": {{"name": "{name_schema}", "description": "1-sentence summary."}}
        }}
        """

        start_time = time.time()
        chunk_res = {}

        try:
            text = ""
            if provider == "Gemini":
                _configure_gemini_rest(api_key)
                model_names_to_try = get_candidate_gemini_models(api_key)
                safety_settings = _get_gemini_safety_settings()
                last_err = None
                for m_name in model_names_to_try:
                    try:
                        model = genai.GenerativeModel(
                            model_name=m_name,
                            generation_config={
                                "response_mime_type": "application/json",
                                "temperature": temperature
                            },
                            safety_settings=safety_settings,
                        )
                        response = model.generate_content(prompt, request_options={"timeout": 45})
                        text = _extract_gemini_text(response)
                        break
                    except Exception as ex:
                        last_err = ex
                        err_str = str(ex)
                        logger.warning(f"Batch Gemini model '{m_name}' failed: {err_str}")
                        if any(auth_err in err_str.lower() for auth_err in ["api_key_invalid", "permission_denied", "unauthorized"]) or "401" in err_str or "403" in err_str:
                            break
                        continue
                if not text and last_err:
                    raise last_err

            elif provider == "Groq (LLaMA 3)":
                text = _call_groq_chat(
                    api_key=api_key,
                    system_prompt="You are a helpful academic taxonomist that outputs strict JSON.",
                    prompt=prompt,
                    temperature=temperature,
                    json_mode=True,
                )

            elif provider == "OpenAI":
                text = _call_openai_chat(
                    api_key=api_key,
                    system_prompt="You are a helpful academic taxonomist that outputs strict JSON.",
                    prompt=prompt,
                    temperature=temperature,
                    json_mode=True,
                )

            elif provider == "Anthropic (Claude)":
                text = _call_anthropic_messages(
                    api_key=api_key,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=1500,
                    timeout=40,
                )

            elif provider == "Ollama (Local)":
                text = _call_ollama_chat(
                    system_prompt="You are a helpful academic taxonomist that outputs strict JSON.",
                    prompt=prompt,
                    temperature=temperature,
                    json_mode=True,
                )

            else:
                for t_id in sub_dict:
                    chunk_res[t_id] = {"name": f"Topic {t_id}", "description": "Unknown provider selected."}
                all_results.update(chunk_res)
                continue

            # Strip markdown fences if present
            if text.startswith("```json"):
                text = text[7:-3].strip()
            elif text.startswith("```"):
                text = text[3:-3].strip()

            parsed = json.loads(text)
            latency = time.time() - start_time
            logger.info(f"Batch chunk generation success ({format_duration(latency)}).")
            
            # Map back preserving key types (int or str)
            for orig_key in sub_dict.keys():
                str_k = str(orig_key)
                if str_k in parsed:
                    chunk_res[orig_key] = parsed[str_k]
                elif orig_key in parsed:
                    chunk_res[orig_key] = parsed[orig_key]
                else:
                    chunk_res[orig_key] = {"name": f"Topic {orig_key}", "description": "Unlabeled"}

        except Exception as e:
            latency = time.time() - start_time
            error_info = parse_api_error(e)
            set_last_genai_error(error_info)
            logger.error(f"Batch chunk generation failed after {format_duration(latency)}: {e}")
            logger.error(traceback.format_exc())
            
            # If the error is an authentication error or quota limit, do not repeat single calls
            if error_info["code"] in ["401", "403", "429"]:
                for t_id in sub_dict:
                    chunk_res[t_id] = {
                        "name": f"Error: {error_info['code']}",
                        "description": error_info['message'],
                        "error_info": error_info
                    }
            else:
                # Fallback to single calls if batch JSON parsing or structure failed
                for t_id, payload in sub_dict.items():
                    chunk_res[t_id] = generate_topic_name(
                        api_key, provider, payload, total_topics=num_topics,
                        temperature=temperature, global_theme_query=global_theme_query,
                        max_label_words=max_label_words, max_keywords_per_model=max_keywords_per_model
                    )

        all_results.update(chunk_res)

    return all_results


def run_qualitative_llm_audit(
    api_key: str,
    provider: str,
    audit_payload: dict,
    global_theme_query: str = None,
    temperature: float = 0.0
) -> dict:
    """
    Executes an automated LLM-as-a-Judge Qualitative Topic Audit (in English) grounded in:
      - Stammbach et al. (2023, EMNLP): Revisiting Automated Topic Model Evaluation with Large Language Models
      - Chang et al. (2009, NeurIPS): Reading Tea Leaves: How Humans Interpret Topic Models (Word Intrusion)

    For each topic ID in audit_payload, evaluates:
      1. cohesion_score (1-5 Likert): Intra-topic semantic & lexical unity
      2. fidelity_score (1-5 Likert): Accuracy of the assigned topic label relative to weighted keywords & medoid titles
      3. distinctiveness_score (1-5 Likert): Taxonomic separation from sibling clusters
      4. boundary_purity_score (1-5 Likert): Alignment between Consensus Core and Boundary documents
      5. detected_intruder (str): The word selected by the LLM from the 6-word intrusion candidate set
      6. audit_rationale (str): Concise 1-sentence qualitative critique in English

    Returns: {u_id: {cohesion_score, fidelity_score, distinctiveness_score, boundary_purity_score,
                     mean_rubric_score, detected_intruder, expected_intruder, intrusion_passed, audit_rationale}}
    """
    clear_last_genai_error()
    if not api_key and provider != "Ollama (Local)":
        err_info = {
            "code": "NO_KEY",
            "category": "API Key Required",
            "message": "No API key was provided for the Qualitative LLM Audit.",
            "advice": "Enter a valid API key in the audit panel."
        }
        set_last_genai_error(err_info)
        return {}

    blocks = []
    for u_id, item in audit_payload.items():
        t_name = item.get("topic_name", f"Topic {u_id}")
        b_kw = _format_weighted_kw_list(item.get("bert_weighted", []), 15)
        g_kw = _format_weighted_kw_list(item.get("gsdmm_weighted", []), 15)
        medoids = " | ".join([f"\"{str(m)[:110]}\"" for m in item.get("medoid_titles", [])[:3]]) or "None"
        boundaries = " | ".join([f"\"{str(b)[:110]}\"" for b in item.get("boundary_titles", [])[:2]]) or "None"
        intrusion_candidates = item.get("intrusion_candidates", [])
        cand_str = ", ".join(intrusion_candidates) if intrusion_candidates else "None"

        blocks.append(
            f"  [Topic {u_id} — Assigned Label: \"{t_name}\"]\n"
            f"    • Weighted BERTopic Keywords: {b_kw}\n"
            f"    • Weighted GSDMM Keywords: {g_kw}\n"
            f"    • Consensus Core Medoid Titles: {medoids}\n"
            f"    • Boundary / Edge Titles: {boundaries}\n"
            f"    • Word Intrusion Test Set (5 true topic words + 1 synthetic intruder): [{cand_str}]"
        )

    clusters_text = "\n\n".join(blocks)
    theme_note = f"\nOverarching Corpus Theme Context: `{global_theme_query}`\n" if global_theme_query else ""

    prompt = f"""
    You are an objective, rigorous academic peer reviewer conducting a Qualitative Topic Modeling Audit in English (following Stammbach et al., 2023 EMNLP and Chang et al., 2009 NeurIPS).
    {theme_note}
    Evaluate EACH topic below across four 1-to-5 Likert dimensions (1 = Poor/Chimeric, 3 = Acceptable, 5 = Exemplary):
      1. "cohesion_score" (1-5): Do the weighted BERTopic/GSDMM keywords and medoid titles represent a single coherent scientific theme?
      2. "fidelity_score" (1-5): Does the Assigned Label accurately and specifically capture the weighted keywords and medoid titles?
      3. "distinctiveness_score" (1-5): Is this topic clearly distinct from all other topics listed in this batch?
      4. "boundary_purity_score" (1-5): Are the boundary/edge titles reasonably related to the core theme without severe off-topic drift?
    Also solve the blinded Word Intrusion Test (Chang et al., 2009):
      - "detected_intruder": Identify the exact single word from the 6-word "Word Intrusion Test Set" that does NOT belong with the other 5 words.
      - "audit_rationale": A concise 1-sentence qualitative assessment in English summarizing strengths or weaknesses of this cluster.

    Topics to Audit:
{clusters_text}

    Return ONLY a valid raw JSON object mapping each topic ID (as string, e.g. "0", "1") to:
    {{
      "0": {{
        "cohesion_score": 5,
        "fidelity_score": 4,
        "distinctiveness_score": 5,
        "boundary_purity_score": 4,
        "detected_intruder": "intruder_word",
        "audit_rationale": "Concise 1-sentence qualitative review in English."
      }}
    }}
    """

    try:
        if provider != "Ollama (Local)":
            api_key, key_err = _sanitize_api_key(api_key)
            if not key_err:
                key_err = validate_key_for_provider(api_key, provider)
            if key_err:
                set_last_genai_error(key_err)
                return {}

        text = ""
        if provider == "Gemini":
            _configure_gemini_rest(api_key)
            safety_settings = _get_gemini_safety_settings()
            last_err = None
            for m_name in get_candidate_gemini_models(api_key):
                try:
                    model = genai.GenerativeModel(
                        model_name=m_name,
                        generation_config={"response_mime_type": "application/json", "temperature": temperature},
                        safety_settings=safety_settings,
                    )
                    response = model.generate_content(prompt, request_options={"timeout": 45})
                    text = _extract_gemini_text(response)
                    break
                except Exception as ex:
                    last_err = ex
                    if any(k in str(ex).lower() for k in ["401", "403", "api_key_invalid", "permission_denied"]):
                        break
                    continue
            if not text and last_err:
                raise last_err
        elif provider == "Groq (LLaMA 3)":
            text = _call_groq_chat(
                api_key=api_key,
                system_prompt="You are a rigorous academic NLP auditor that outputs strict JSON in English.",
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )
        elif provider == "OpenAI":
            text = _call_openai_chat(
                api_key=api_key,
                system_prompt="You are a rigorous academic NLP auditor that outputs strict JSON in English.",
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )
        elif provider == "Anthropic (Claude)":
            text = _call_anthropic_messages(
                api_key=api_key,
                prompt=prompt,
                temperature=temperature,
                max_tokens=2000,
                timeout=45,
            )
        elif provider == "Ollama (Local)":
            text = _call_ollama_chat(
                system_prompt="You are a rigorous academic NLP auditor that outputs strict JSON in English.",
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )

        if text.startswith("```json"):
            text = text[7:-3].strip()
        elif text.startswith("```"):
            text = text[3:-3].strip()

        parsed = json.loads(text)
        results = {}
        for u_id, item in audit_payload.items():
            raw_r = parsed.get(str(u_id), parsed.get(u_id, {}))
            if not isinstance(raw_r, dict):
                raw_r = {}
            c_s = float(raw_r.get("cohesion_score", 0.0))
            f_s = float(raw_r.get("fidelity_score", 0.0))
            d_s = float(raw_r.get("distinctiveness_score", 0.0))
            b_s = float(raw_r.get("boundary_purity_score", 0.0))
            mean_s = round((c_s + f_s + d_s + b_s) / 4.0, 2)
            det_int = str(raw_r.get("detected_intruder", "")).strip().lower()
            exp_int = str(item.get("expected_intruder", "")).strip().lower()
            passed = bool(det_int and exp_int and (det_int == exp_int or exp_int in det_int or det_int in exp_int))
            results[int(u_id) if str(u_id).isdigit() else u_id] = {
                "cohesion_score": c_s,
                "fidelity_score": f_s,
                "distinctiveness_score": d_s,
                "boundary_purity_score": b_s,
                "mean_rubric_score": mean_s,
                "detected_intruder": raw_r.get("detected_intruder", "N/A"),
                "expected_intruder": item.get("expected_intruder", "N/A"),
                "intrusion_passed": passed,
                "audit_rationale": str(raw_r.get("audit_rationale", "")).strip()
            }
        return results
    except Exception as e:
        error_info = parse_api_error(e)
        set_last_genai_error(error_info)
        logger.error(f"Qualitative LLM audit failed: {e}")
        return {}


def _recover_json_string_pairs(raw_text: str, expected_keys: dict[str, str]) -> dict[str, str]:
    """Recovers valid key->string pairs from slightly malformed or truncated JSON output."""
    recovered = {}
    for k in expected_keys:
        m = re.search(rf'"{re.escape(k)}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_text)
        if m:
            try:
                val = json.loads(f'"{m.group(1)}"')
                if isinstance(val, str) and val.strip():
                    recovered[k] = val.strip()
            except Exception:
                pass
    return recovered


def translate_text_batch_genai(
    api_key: str,
    provider: str,
    items_dict: dict[str, str],
    temperature: float = 0.0,
    _allow_split: bool = True,
) -> tuple[dict[str, str], dict | None]:
    """
    Translates a batch dictionary {cache_key: source_text} into academic English
    using the user's selected LLM provider and ephemeral API key.
    Returns (translated_map, error_info). On quota/rate-limit or API error,
    returns ({}, error_info) so the caller can persist prior batches and pause.
    """
    clear_last_genai_error()
    if not items_dict:
        return {}, None

    if provider != "Ollama (Local)":
        api_key, key_err = _sanitize_api_key(api_key)
        if not key_err:
            key_err = validate_key_for_provider(api_key, provider)
        if key_err:
            set_last_genai_error(key_err)
            return {}, key_err

    if not api_key and provider != "Ollama (Local)":
        err_info = {
            "code": "NO_KEY",
            "category": "API Key Required",
            "message": "No API key was provided for API translation.",
            "advice": "Enter a temporary API key or switch to Local Offline (Argos Translate + langdetect).",
        }
        set_last_genai_error(err_info)
        return {}, err_info

    trimmed_items = {str(k): str(v).strip()[:1800] for k, v in items_dict.items() if str(v).strip()}
    if not trimmed_items:
        return {}, None

    prompt = (
        "You are an expert academic translator. Translate each text in the following JSON object into clear, accurate academic English.\n"
        "Preserve technical terminology, domain keywords, and semicolon-separated keyword lists.\n"
        "Return ONLY a valid JSON object with the exact same keys mapped to their English translations. Do not add markdown fences or commentary.\n\n"
        f"INPUT_JSON:\n{json.dumps(trimmed_items, ensure_ascii=False)}"
    )

    start_time = time.time()
    try:
        text = ""
        if provider == "Gemini":
            _configure_gemini_rest(api_key)
            model_names_to_try = list(get_candidate_gemini_models(api_key))
            safety_settings = _get_gemini_safety_settings()
            with _state_lock:
                cached_working = _gemini_working_model_cache.get(api_key)
            if cached_working and cached_working in model_names_to_try:
                model_names_to_try.remove(cached_working)
                model_names_to_try.insert(0, cached_working)
            last_err = None
            for m_name in model_names_to_try:
                for attempt in range(2):
                    try:
                        model = genai.GenerativeModel(
                            model_name=m_name,
                            generation_config={
                                "response_mime_type": "application/json",
                                "temperature": temperature,
                            },
                            safety_settings=safety_settings,
                        )
                        response = model.generate_content(
                            prompt,
                            request_options={"timeout": 45},
                        )
                        text = _extract_gemini_text(response)
                        with _state_lock:
                            _gemini_working_model_cache[api_key] = m_name
                        break
                    except Exception as ex:
                        last_err = ex
                        err_str = str(ex)
                        err_lower = err_str.lower()
                        logger.warning(f"Translation Gemini model '{m_name}' failed: {err_str}")
                        if (
                            attempt == 0
                            and any(t in err_lower for t in ["500", "502", "503", "504", "timeout", "connection", "reset by peer", "unavailable"])
                            and not any(a in err_lower for a in ["429", "quota", "rate limit", "resourceexhausted"])
                        ):
                            time.sleep(1.5)
                            continue
                        break
                if text:
                    break
                if last_err is not None:
                    err_str = str(last_err)
                    err_lower = err_str.lower()
                    if (
                        any(a in err_lower for a in ["api_key_invalid", "permission_denied", "unauthorized", "resourceexhausted", "quota", "rate limit", "safety", "block_reason"])
                        or "401" in err_str
                        or "403" in err_str
                        or "429" in err_str
                    ):
                        break
                    continue
            if not text and last_err:
                err_lower = str(last_err).lower()
                if "safety" in err_lower or "block_reason" in err_lower or "empty parts" in err_lower:
                    if _allow_split and len(trimmed_items) > 1:
                        logger.warning(f"Gemini blocked batch of {len(trimmed_items)} items ({last_err}); bisecting.")
                        keys_rem = list(trimmed_items.keys())
                        mid = len(keys_rem) // 2
                        left_dict = {k: trimmed_items[k] for k in keys_rem[:mid]}
                        right_dict = {k: trimmed_items[k] for k in keys_rem[mid:]}
                        combined = {}
                        left_res, left_err = translate_text_batch_genai(api_key, provider, left_dict, temperature=temperature, _allow_split=False)
                        combined.update(left_res)
                        if left_err is not None and not left_res:
                            return combined, left_err
                        right_res, right_err = translate_text_batch_genai(api_key, provider, right_dict, temperature=temperature, _allow_split=False)
                        combined.update(right_res)
                        if right_err is not None and not right_res:
                            return combined, right_err
                        return combined, None
                    if len(trimmed_items) == 1:
                        logger.warning(f"Skipping single safety-blocked document without halting corpus: {last_err}")
                        return {}, None
                raise last_err

        elif provider == "Groq (LLaMA 3)":
            text = _call_groq_chat(
                api_key=api_key,
                system_prompt="You are an expert academic translator that outputs strict JSON.",
                prompt=prompt,
                temperature=temperature,
                models=GROQ_TRANSLATION_MODELS,
                json_mode=True,
                timeout=45.0,
                stop_on_rate_limit=True,
            )

        elif provider == "OpenAI":
            text = _call_openai_chat(
                api_key=api_key,
                system_prompt="You are an expert academic translator that outputs strict JSON.",
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
                timeout=45.0,
            )

        elif provider == "Anthropic (Claude)":
            text = _call_anthropic_messages(
                api_key=api_key,
                prompt=prompt,
                temperature=temperature,
                max_tokens=4096,
                timeout=45,
            )

        elif provider == "Ollama (Local)":
            text = _call_ollama_chat(
                system_prompt="You are an expert academic translator that outputs strict JSON.",
                prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )

        else:
            err_info = {
                "code": "PROVIDER_ERR",
                "category": "Unsupported Provider",
                "message": f"Unknown translation provider: {provider}",
                "advice": "Select Local Offline (Argos Translate + langdetect), Gemini, Groq (LLaMA 3), OpenAI, Anthropic (Claude), or Ollama (Local).",
            }
            set_last_genai_error(err_info)
            return {}, err_info

        if text.startswith("```json"):
            text = text[7:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        elif text.startswith("```"):
            text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as json_err:
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            parsed = None
            if first_brace != -1 and last_brace > first_brace:
                try:
                    parsed = json.loads(text[first_brace : last_brace + 1])
                except json.JSONDecodeError:
                    parsed = None

            if parsed is None:
                recovered = _recover_json_string_pairs(text, trimmed_items)
                missing_items = {k: v for k, v in trimmed_items.items() if k not in recovered}
                if missing_items and _allow_split and len(missing_items) > 1:
                    logger.warning(f"Batch JSON parse failed ({json_err}); recovered {len(recovered)} items and bisecting {len(missing_items)} remaining.")
                    keys_rem = list(missing_items.keys())
                    mid = len(keys_rem) // 2
                    left_dict = {k: missing_items[k] for k in keys_rem[:mid]}
                    right_dict = {k: missing_items[k] for k in keys_rem[mid:]}
                    left_res, left_err = translate_text_batch_genai(api_key, provider, left_dict, temperature=temperature, _allow_split=False)
                    recovered.update(left_res)
                    if left_err is not None and not left_res:
                        return recovered, left_err
                    right_res, right_err = translate_text_batch_genai(api_key, provider, right_dict, temperature=temperature, _allow_split=False)
                    recovered.update(right_res)
                    if right_err is not None and not right_res:
                        return recovered, right_err
                    return recovered, None
                if recovered:
                    logger.warning(f"Batch JSON parse partially failed ({json_err}); recovered {len(recovered)}/{len(trimmed_items)} items.")
                    return recovered, None
                raise json_err

        if not isinstance(parsed, dict):
            raise ValueError("LLM translation response was not a JSON object.")

        translated_map = {}
        for orig_k in trimmed_items:
            val = parsed.get(orig_k)
            if isinstance(val, str) and val.strip():
                translated_map[orig_k] = val.strip()

        latency = time.time() - start_time
        logger.info(f"Batch translation ({provider}) succeeded for {len(translated_map)}/{len(trimmed_items)} items ({format_duration(latency)}).")
        return translated_map, None

    except Exception as e:
        latency = time.time() - start_time
        error_info = parse_api_error(e)
        set_last_genai_error(error_info)
        logger.error(f"Batch translation ({provider}) failed after {format_duration(latency)}: {e}")
        return {}, error_info


def check_or_pull_ollama_model(model_name: str = "llama3", pull: bool = False) -> dict:
    """
    Checks whether Ollama is installed/running locally on port 11434 and lists downloaded models.
    When pull=True and Ollama CLI is available, invokes `ollama pull <model_name>`.
    Note: Groq (LLaMA 3) is a cloud API requiring zero local download; this helper supports
    the optional local Ollama runtime for offline LLaMA 3 execution.
    """
    import shutil
    import subprocess
    import urllib.request

    ollama_bin = shutil.which("ollama")
    installed_models: list[str] = []
    server_running = False

    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            installed_models = [
                str(m.get("name", "")).strip()
                for m in payload.get("models", [])
                if m.get("name")
            ]
            server_running = True
    except Exception:
        pass

    has_requested = any(
        m == model_name or m.startswith(f"{model_name}:")
        for m in installed_models
    )

    if not ollama_bin and not server_running:
        return {
            "ok": False,
            "ollama_installed": False,
            "server_running": False,
            "model_ready": False,
            "installed_models": [],
            "message": (
                "Ollama CLI/daemon was not found on this machine. Install Ollama from "
                "https://ollama.com/download (or use Groq Cloud API at https://console.groq.com/keys "
                "for instant free LLaMA 3.3 70B with zero download)."
            ),
        }

    if pull and not has_requested:
        if not ollama_bin:
            return {
                "ok": False,
                "ollama_installed": False,
                "server_running": server_running,
                "model_ready": False,
                "installed_models": installed_models,
                "message": (
                    "Ollama server responded on localhost:11434, but the `ollama` binary is not in PATH. "
                    f"Run `ollama pull {model_name}` in your terminal or use Groq Cloud API."
                ),
            }
        try:
            proc = subprocess.run(
                [ollama_bin, "pull", model_name],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode == 0:
                return {
                    "ok": True,
                    "ollama_installed": True,
                    "server_running": True,
                    "model_ready": True,
                    "installed_models": sorted(set(installed_models + [model_name])),
                    "message": f"Successfully pulled `{model_name}` into local Ollama. Select `Ollama (Local)` to use it offline.",
                }
            return {
                "ok": False,
                "ollama_installed": True,
                "server_running": server_running,
                "model_ready": False,
                "installed_models": installed_models,
                "message": f"`ollama pull {model_name}` returned code {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "ollama_installed": True,
                "server_running": server_running,
                "model_ready": False,
                "installed_models": installed_models,
                "message": f"Failed running `ollama pull {model_name}`: {exc}",
            }

    return {
        "ok": server_running and (has_requested or not pull),
        "ollama_installed": bool(ollama_bin),
        "server_running": server_running,
        "model_ready": has_requested,
        "installed_models": installed_models,
        "message": (
            f"Ollama is running with `{model_name}` ready."
            if (server_running and has_requested)
            else (
                f"Ollama CLI is installed (server running={server_running}). Installed models: {', '.join(installed_models) or 'none'}."
            )
        ),
    }
