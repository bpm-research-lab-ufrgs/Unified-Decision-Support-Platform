import streamlit as st
import sys
import tempfile
import os
import time
import datetime
import urllib.parse
import pandas as pd
import requests
import requests_cache
import re
import json
import xml.etree.ElementTree as ET
import difflib
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from core.ingestion import deduplicate_and_merge_columns, extract_valid_doi
from utils.formatters import format_duration
from utils.author_utils import (
    author_has_initials,
    split_authors_string,
    disambiguate_paper_authors,
    clean_author_text,
    standardize_author_string,
    standardize_author_name,
    prefetch_authors_and_orcids_for_works,
    flush_author_caches,
)

CACHE_DIR = "/tmp" if os.name == 'posix' else tempfile.gettempdir()
requests_cache.install_cache(os.path.join(CACHE_DIR, 'openalex_cache'), expire_after=604800)
SS_CACHE_FILE = os.path.join(CACHE_DIR, 'semanticscholar_cache.json')
DOI_SEARCH_CACHE_FILE = os.path.join(CACHE_DIR, 'doi_search_cache.json')
CR_CACHE_FILE = os.path.join(CACHE_DIR, 'crossref_works_cache.json')

# Polite Pool / Contact Header (Open science academic identification — no API key hardcoded)
HEADERS = {'User-Agent': 'mailto:pedro.alexandre@ufrgs.br'}

OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "")


def get_openalex_keys_file_path() -> str:
    """Returns the local git-ignored path for optional user-supplied OpenAlex API keys."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "openalex_keys.txt")


class OpenAlexKeyPool:
    """Thread-safe round-robin pool across optional user OpenAlex keys with graceful keyless mode."""
    def __init__(self):
        self.keys = []
        self._idx = 0
        self._lock = threading.Lock()
        self._exhausted = set()
        self._cooldown_until = {}
        self._no_key_exhausted = False
        self._no_key_cooldown_until = 0.0

    def _active_key_list(self) -> list:
        entries = list(self.keys)
        seen_keys = {k for _, k in entries}

        def _add_key_entry(raw_entry: str, default_label: str = "OPENALEX_EXTRA"):
            item = raw_entry.strip()
            if not item or item.startswith("#"):
                return
            if ":" in item and not item.startswith("http"):
                lbl, key_val = item.split(":", 1)
                lbl = lbl.strip() or default_label
                key_val = key_val.strip()
            else:
                lbl, key_val = default_label, item
            if key_val and key_val not in seen_keys:
                seen_keys.add(key_val)
                entries.append((lbl, key_val))

        env_k = os.environ.get("OPENALEX_API_KEY")
        if env_k and env_k.strip():
            _add_key_entry(env_k, "OPENALEX_API_KEY")

        env_multi = os.environ.get("OPENALEX_API_KEYS")
        if env_multi and env_multi.strip():
            for part in re.split(r"[,;\n]+", env_multi):
                _add_key_entry(part, "OPENALEX_API_KEYS")

        keys_file = get_openalex_keys_file_path()
        if os.path.exists(keys_file):
            try:
                with open(keys_file, "r", encoding="utf-8") as kf:
                    for line in kf:
                        _add_key_entry(line, "openalex_keys.txt")
            except Exception:
                pass

        return entries

    def get_headers(self) -> dict:
        with self._lock:
            now = time.time()
            entries = self._active_key_list()
            if not entries:
                return {"User-Agent": HEADERS["User-Agent"]}
            available = [
                k for k in entries
                if k[1] not in self._exhausted and self._cooldown_until.get(k[1], 0.0) <= now
            ]
            if not available:
                available = [k for k in entries if k[1] not in self._exhausted]
            if not available:
                available = entries  # fallback to all if every key was marked exhausted
            email, key = available[self._idx % len(available)]
            self._idx += 1
            ua_email = email if "@" in email else HEADERS["User-Agent"].replace("mailto:", "")
            return {
                "User-Agent": f"mailto:{ua_email}",
                "Authorization": f"Bearer {key}"
            }

    def peek_next_email(self) -> str:
        with self._lock:
            now = time.time()
            entries = self._active_key_list()
            if not entries:
                return HEADERS["User-Agent"].replace("mailto:", "")
            available = [
                k for k in entries
                if k[1] not in self._exhausted and self._cooldown_until.get(k[1], 0.0) <= now
            ]
            if not available:
                available = [k for k in entries if k[1] not in self._exhausted]
            if not available:
                return ""
            email, _ = available[self._idx % len(available)]
            return email if "@" in email else HEADERS["User-Agent"].replace("mailto:", "")

    def mark_cooldown(self, auth_header: str, seconds: float):
        with self._lock:
            until = time.time() + max(1.0, float(seconds))
            token = (auth_header or "").replace("Bearer", "").strip()
            entries = self._active_key_list()
            if not entries or not token:
                if until > self._no_key_cooldown_until:
                    self._no_key_cooldown_until = until
                return
            for _, k in entries:
                if k == token or (auth_header and k in auth_header):
                    prev = self._cooldown_until.get(k, 0.0)
                    if until > prev:
                        self._cooldown_until[k] = until

    def mark_exhausted(self, auth_header: str):
        with self._lock:
            token = (auth_header or "").replace("Bearer", "").strip()
            entries = self._active_key_list()
            if not entries or not token:
                self._no_key_exhausted = True
                return
            for _, k in entries:
                if k == token or (auth_header and k in auth_header):
                    self._exhausted.add(k)

    def reset_exhausted(self):
        with self._lock:
            self._exhausted.clear()
            self._cooldown_until.clear()
            self._no_key_exhausted = False
            self._no_key_cooldown_until = 0.0

    def reset_cooldowns(self):
        with self._lock:
            self._cooldown_until.clear()
            self._no_key_cooldown_until = 0.0

    def is_all_exhausted(self) -> bool:
        with self._lock:
            entries = self._active_key_list()
            if not entries:
                return self._no_key_exhausted
            return all(k in self._exhausted for _, k in entries)


def get_openalex_pool_status() -> dict:
    """Returns active OpenAlex key count and masked previews without exposing secrets."""
    entries = _oa_key_pool._active_key_list()
    masked_entries = []
    for lbl, key_val in entries:
        if len(key_val) > 8:
            masked = f"{key_val[:4]}...{key_val[-4:]}"
        else:
            masked = "****"
        masked_entries.append((lbl, masked))
    keys_file = get_openalex_keys_file_path()
    return {
        "count": len(entries),
        "masked_entries": masked_entries,
        "keys_file_exists": os.path.exists(keys_file),
        "keys_file_path": keys_file,
    }


def save_openalex_keys_file(raw_keys_text: str) -> tuple[int, str]:
    """Merges and saves user-supplied OpenAlex keys (one per line, optional email:key) to openalex_keys.txt."""
    keys_file = get_openalex_keys_file_path()
    new_lines = []
    for raw_line in (raw_keys_text or "").splitlines():
        item = raw_line.strip()
        if not item or item.startswith("#"):
            continue
        new_lines.append(item)

    if not new_lines:
        return 0, keys_file

    existing_lines = []
    if os.path.exists(keys_file):
        try:
            with open(keys_file, "r", encoding="utf-8") as kf:
                existing_lines = [l.strip() for l in kf if l.strip() and not l.strip().startswith("#")]
        except Exception:
            existing_lines = []

    merged = list(dict.fromkeys(existing_lines + new_lines))
    header = "# Local OpenAlex API keys (ignored by git). Format: email@example.com:API_KEY or API_KEY\n"
    with open(keys_file, "w", encoding="utf-8") as kf:
        kf.write(header + "\n".join(merged) + "\n")
    _oa_key_pool.reset_exhausted()
    return len(new_lines), keys_file


def clear_openalex_keys_file() -> bool:
    """Removes local openalex_keys.txt and resets key pool to keyless mode."""
    keys_file = get_openalex_keys_file_path()
    removed = False
    if os.path.exists(keys_file):
        os.remove(keys_file)
        removed = True
    _oa_key_pool.reset_exhausted()
    return removed


def render_openalex_keys_expander(is_sidebar: bool = False):
    """Renders an optional, step-by-step OpenAlex API key setup panel backed by git-ignored openalex_keys.txt."""
    suffix = "side" if is_sidebar else "main"
    status = get_openalex_pool_status()
    count = status["count"]
    header_label = (
        f"Optional: OpenAlex API Keys Setup ({count} active)"
        if count > 0
        else "Optional: OpenAlex API Keys Setup (Keyless Mode Active)"
    )
    with st.expander(header_label, icon=":material/key:", expanded=False):
        st.markdown(
            """
            **Does enrichment work without an API key?**
            **Yes.** By default, the platform starts in **Keyless Mode** (standard academic contact identification plus Crossref, PubMed, and Semantic Scholar fallbacks). Basic queries and single DOI/ID lookups work without a key (up to 10 req/s, small shared daily quota).

            **Why add free OpenAlex API keys (for large corpora)?**
            Adding one or more free OpenAlex keys raises the limit to **30 req/s** and **\\$1.00/day per key** with automatic round-robin failover.

            ---
            ### Step-by-Step: How to Get & Save Your OpenAlex Keys Locally
            1. Create or sign in to a free account at [openalex.org](https://openalex.org).
            2. Open **Settings -> API key** and copy your key.
            3. Paste one entry per line below using `email@example.com:YOUR_KEY` (or just `YOUR_KEY`).
            4. Click **Save Keys to `openalex_keys.txt`**. The file is stored **only on your computer** and excluded from Git via `.gitignore` so your keys are never published.
            """
        )

        if count > 0:
            previews = ", ".join(f"`{lbl}` (`{mask}`)" for lbl, mask in status["masked_entries"][:6])
            extra = f" (+{count - 6} more)" if count > 6 else ""
            st.info(f"**Active OpenAlex Key Pool:** {count} key(s) loaded — {previews}{extra}.", icon=":material/vpn_key:")
        else:
            st.caption("Currently running in **Keyless Mode** (0 OpenAlex API keys configured).")

        raw_input = st.text_area(
            "Add OpenAlex API Keys (one per line — optional):",
            value="",
            height=90,
            placeholder="your-email@example.com:your_openalex_api_key\nsecond-email@example.com:second_api_key",
            key=f"oa_keys_textarea_{suffix}",
            help="Stored only locally in openalex_keys.txt (git-ignored). Leave empty to run without keys.",
        )

        c_save, c_clear = st.columns(2, gap="small")
        with c_save:
            if st.button("Save Keys to openalex_keys.txt", icon=":material/save:", width="stretch", key=f"btn_save_oa_keys_{suffix}"):
                saved_cnt, saved_path = save_openalex_keys_file(raw_input)
                if saved_cnt > 0:
                    st.success(f"Saved {saved_cnt} OpenAlex key(s) locally to `{os.path.basename(saved_path)}` (git-ignored).")
                    st.rerun()
                else:
                    st.warning("No valid keys detected. Paste at least one key before saving.")
        with c_clear:
            if st.button(
                "Clear Saved Keys (Use Keyless Mode)",
                icon=":material/delete:",
                width="stretch",
                disabled=not status["keys_file_exists"],
                key=f"btn_clear_oa_keys_{suffix}",
            ):
                clear_openalex_keys_file()
                st.info("Removed local `openalex_keys.txt`. Switched back to Keyless Mode.")
                st.rerun()

_oa_key_pool = OpenAlexKeyPool()

def get_openalex_headers() -> dict:
    return _oa_key_pool.get_headers()

def _is_openalex_budget_exhausted(response) -> tuple[bool, str, int | None]:
    """Classifies HTTP 401/403/429 responses into quota/key exhaustion vs transient rate limit."""
    retry_after = None
    try:
        err_json = response.json()
        err_msg = str(err_json.get("message", response.text))
        retry_after = err_json.get("retryAfter")
    except Exception:
        err_msg = getattr(response, "text", "")
    if retry_after is None and getattr(response, "headers", None):
        ra_hdr = response.headers.get("Retry-After")
        if ra_hdr is not None:
            try:
                retry_after = int(float(ra_hdr))
            except (ValueError, TypeError):
                pass
    msg_lower = err_msg.lower()
    if retry_after is None:
        m_retry = re.search(r"retry\s+in\s+(\d+)\s+second", msg_lower)
        if m_retry:
            try:
                retry_after = int(m_retry.group(1))
            except (ValueError, TypeError):
                pass
    is_new_account_throttle = (
        "daily budget is unchanged" in msg_lower
        or "new accounts spend their first" in msg_lower
    )
    is_budget = (
        response.status_code in (401, 403)
        or (
            not is_new_account_throttle
            and (
                "insufficient budget" in msg_lower
                or "daily" in msg_lower
                or "credit" in msg_lower
                or "quota" in msg_lower
                or (isinstance(retry_after, (int, float)) and retry_after > 300)
            )
        )
    )
    return is_budget, err_msg, retry_after

_HTTP_THREAD_LOCAL = threading.local()
_HTTP_SESSION_GEN = 0
_HTTP_SESSION_LOCK = threading.Lock()


def _reset_http_sessions():
    """Invalidates thread-local HTTP sessions when requests_cache is reinstalled/uninstalled."""
    global _HTTP_SESSION_GEN
    with _HTTP_SESSION_LOCK:
        _HTTP_SESSION_GEN += 1


def _get_http_session():
    """
    Returns a thread-local requests.Session (or requests_cache.CachedSession when installed)
    configured with a persistent urllib3 connection pool (Keep-Alive).
    """
    sess = getattr(_HTTP_THREAD_LOCAL, "session", None)
    gen = getattr(_HTTP_THREAD_LOCAL, "gen", -1)
    if sess is None or gen != _HTTP_SESSION_GEN:
        from requests.adapters import HTTPAdapter
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _HTTP_THREAD_LOCAL.session = sess
        _HTTP_THREAD_LOCAL.gen = _HTTP_SESSION_GEN
    return sess


def _clean_pmid_str(pmid) -> str:
    """Safely extracts numeric PMID digits without stripping trailing zeros from valid integer PMIDs."""
    if pmid is None or pd.isna(pmid):
        return ""
    p_str = str(pmid).strip()
    if not p_str or p_str.upper().startswith("PMC"):
        return ""
    p_str = re.sub(r"\.0+$", "", p_str)
    return re.sub(r"\D", "", p_str)


def _openalex_get_with_failover(
    url: str,
    params: dict = None,
    timeout: int = 15,
    log_list: list = None,
    label: str = "OpenAlex batch",
    wait_limiter: bool = False,
    min_sleep: float = 0.0,
):
    """
    Executes an OpenAlex GET request with lossless key failover.
    Key/budget exhaustion triggers an immediate key switch without burning retry
    attempts so no batch or search record is ever dropped mid-transition.
    When all keys are exhausted, cached responses (HTTP 200) are still served
    without network calls; cache misses fail fast with ApiQuotaExceededError.
    """
    max_retries = 3
    max_key_switches = max(2, len(_oa_key_pool._active_key_list()) + 1)
    attempt = 0
    key_switches = 0

    while attempt < max_retries:
        oa_headers = get_openalex_headers()
        sess = _get_http_session()

        if _oa_key_pool.is_all_exhausted():
            if hasattr(sess, "cache"):
                try:
                    cached_resp = sess.get(
                        url, params=params, headers=oa_headers, timeout=timeout, only_if_cached=True
                    )
                    if cached_resp is not None and cached_resp.status_code == 200:
                        return cached_resp
                except Exception:
                    pass
            raise ApiQuotaExceededError(
                "OpenAlex",
                "All keys in pool exhausted daily budget or inactive",
                status_code=429,
            )

        try:
            if wait_limiter:
                _oa_limiter.wait()
            elif min_sleep > 0:
                time.sleep(min_sleep * (attempt + 1))

            response = sess.get(url, params=params, headers=oa_headers, timeout=timeout)
            if response.status_code == 200:
                return response
            elif response.status_code in (401, 403, 429):
                is_budget, err_msg, retry_after = _is_openalex_budget_exhausted(response)
                used_auth = (
                    response.request.headers.get("Authorization", "")
                    if getattr(response, "request", None) is not None
                    else oa_headers.get("Authorization", "")
                )
                if is_budget:
                    _oa_key_pool.mark_exhausted(used_auth)
                    if not _oa_key_pool.is_all_exhausted() and key_switches < max_key_switches:
                        key_switches += 1
                        next_email = _oa_key_pool.peek_next_email()
                        sys.__stdout__.write(
                            f"\n[Key Failover] Account exhausted ({response.status_code}) on {label}. "
                            f"Switching to '{next_email}' and retrying immediately!\n"
                        )
                        sys.__stdout__.flush()
                        continue
                    if response.status_code in (401, 403):
                        raise ApiQuotaExceededError(
                            "OpenAlex",
                            f"API Key Unauthorized / Inactive: {err_msg}",
                            status_code=response.status_code,
                        )
                    raise ApiQuotaExceededError(
                        "OpenAlex",
                        f"All keys in pool exhausted daily budget: {err_msg}",
                        status_code=429,
                        retry_after=retry_after,
                    )

                attempt += 1
                is_temp_throttle = (
                    "daily budget is unchanged" in err_msg.lower()
                    or "new accounts spend their first" in err_msg.lower()
                )
                wait_s = float(retry_after) if isinstance(retry_after, (int, float)) and 0 < retry_after <= 30 else 1.5 * attempt
                if is_temp_throttle:
                    _oa_key_pool.mark_cooldown(used_auth, max(wait_s, 10.0))
                    if key_switches < max_key_switches:
                        key_switches += 1
                        attempt = 0
                        time.sleep(min(wait_s, 3.0))
                        continue
                if attempt < max_retries:
                    if log_list is not None:
                        log_list.append(f"[API WARN] {label} throttled (HTTP 429). Retry {attempt}/{max_retries} in {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue

                if is_temp_throttle:
                    return None

                # Transient rate limit (is_budget=False): put key on short cooldown and switch keys without permanently blacklisting it
                _oa_key_pool.mark_cooldown(used_auth, 10.0)
                if key_switches < max_key_switches:
                    key_switches += 1
                    attempt = 0
                    continue
                return None
            elif response.status_code in (500, 502, 503, 504):
                attempt += 1
                if attempt < max_retries:
                    if log_list is not None:
                        log_list.append(f"[API WARN] {label} failed (HTTP {response.status_code}). Retry {attempt}/{max_retries}...")
                    time.sleep(1.0 * attempt)
                    continue
                return None
            else:
                return response
        except ApiQuotaExceededError:
            raise
        except Exception as e:
            attempt += 1
            if attempt >= max_retries:
                if log_list is not None:
                    log_list.append(f"[API ERROR] {label} dropped after {max_retries} retries: {str(e)}")
                return None
            if log_list is not None:
                log_list.append(f"[API WARN] {label} timeout/error. Retry {attempt}/{max_retries}...")
            time.sleep(0.5 * attempt)

    return None

class ApiQuotaExceededError(RuntimeError):
    """Raised when an external API budget is exhausted or blocked, preventing silent multi-hour hangs."""
    def __init__(self, service: str, message: str, status_code: int = 429, retry_after: int = None):
        super().__init__(f"[{service}] {message} (HTTP {status_code})")
        self.service = service
        self.status_code = status_code
        self.retry_after = retry_after
        self.raw_message = message

# ---------------------------------------------------------
# Thread-safe API Rate Limiters & Local Caches
# ---------------------------------------------------------
class RateLimiter:
    """Thread-safe rate limiter to strictly respect API politeness and prevent HTTP 429."""
    def __init__(self, min_interval_seconds: float):
        self.min_interval = min_interval_seconds
        self.last_call = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            elapsed = now - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.time()

# Crossref polite pool: ~8-10 req/s
_cr_limiter = RateLimiter(0.12)
# OpenAlex polite pool: ~6.6 req/s
_oa_limiter = RateLimiter(0.15)
# NCBI PubMed polite rate: <= 3 req/s
_pm_limiter = RateLimiter(0.35)
# Semantic Scholar unauthenticated: strictly <= 1 req/s
_ss_limiter = RateLimiter(1.05)

_DOI_SEARCH_CACHE = None
_DOI_CACHE_LOCK = threading.Lock()

def _load_doi_search_cache() -> dict:
    global _DOI_SEARCH_CACHE
    if _DOI_SEARCH_CACHE is not None:
        return _DOI_SEARCH_CACHE
    with _DOI_CACHE_LOCK:
        if _DOI_SEARCH_CACHE is not None:
            return _DOI_SEARCH_CACHE
        if os.path.exists(DOI_SEARCH_CACHE_FILE):
            try:
                with open(DOI_SEARCH_CACHE_FILE, "r", encoding="utf-8") as f:
                    _DOI_SEARCH_CACHE = json.load(f)
                    return _DOI_SEARCH_CACHE
            except Exception:
                _DOI_SEARCH_CACHE = {}
        else:
            _DOI_SEARCH_CACHE = {}
    return _DOI_SEARCH_CACHE

def _save_doi_search_cache(cache: dict):
    global _DOI_SEARCH_CACHE
    with _DOI_CACHE_LOCK:
        _DOI_SEARCH_CACHE = cache
        try:
            with open(DOI_SEARCH_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(dict(cache), f, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass

_CR_CACHE = None
_CR_CACHE_LOCK = threading.Lock()

def _load_cr_cache() -> dict:
    global _CR_CACHE
    if _CR_CACHE is not None:
        return _CR_CACHE
    with _CR_CACHE_LOCK:
        if _CR_CACHE is not None:
            return _CR_CACHE
        if os.path.exists(CR_CACHE_FILE):
            try:
                with open(CR_CACHE_FILE, "r", encoding="utf-8") as f:
                    _CR_CACHE = json.load(f)
                    return _CR_CACHE
            except Exception:
                _CR_CACHE = {}
        else:
            _CR_CACHE = {}
    return _CR_CACHE

def _save_cr_cache(cache: dict):
    global _CR_CACHE
    with _CR_CACHE_LOCK:
        _CR_CACHE = cache
        try:
            with open(CR_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(dict(cache), f, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass

# ---------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------
def format_authors(authorships: list) -> str:
    if not authorships:
        return pd.NA
    author_names = []
    for auth in authorships:
        if not isinstance(auth, dict):
            continue
        auth_obj = auth.get('author') or {}
        if isinstance(auth_obj, dict) and auth_obj.get('display_name'):
            name = clean_author_text(auth_obj['display_name'])
            if name:
                author_names.append(name)
    return ", ".join(author_names) if author_names else pd.NA

def format_references(referenced_works: list) -> str:
    if not referenced_works:
        return pd.NA
    ref_ids = [str(rw).replace("https://openalex.org/", "") for rw in referenced_works if rw]
    return "; ".join(ref_ids) if ref_ids else pd.NA

def reconstruct_abstract(inverted_index: dict) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return pd.NA
    try:
        max_idx = max([idx for positions in inverted_index.values() if positions for idx in positions])
        words = [""] * (max_idx + 1)
        for word, positions in inverted_index.items():
            if not positions:
                continue
            for pos in positions:
                words[pos] = str(word)
        return " ".join(words).strip()
    except Exception:
        return pd.NA

def format_affiliations_and_countries(authorships: list) -> tuple:
    if not authorships:
        return pd.NA, pd.NA
    affiliations, countries = [], []
    for auth in authorships:
        if not isinstance(auth, dict):
            continue
        for inst in (auth.get('institutions') or []):
            if not isinstance(inst, dict):
                continue
            if inst.get('display_name'):
                affiliations.append(str(inst['display_name']))
            if inst.get('country_code'):
                countries.append(str(inst['country_code']))
            
    aff_str = "; ".join(sorted(set(affiliations))) if affiliations else pd.NA
    cnt_str = "; ".join(sorted(set(countries))) if countries else pd.NA
    return aff_str, cnt_str

def format_addresses(authorships: list) -> str:
    if not authorships:
        return pd.NA
    addresses = []
    for auth in authorships:
        if not isinstance(auth, dict):
            continue
        for raw_aff in (auth.get('raw_affiliation_strings') or []):
            if raw_aff and str(raw_aff).strip():
                addresses.append(str(raw_aff).strip())
    return "; ".join(sorted(set(addresses))) if addresses else pd.NA

def format_location_from_oa(oa_data: dict) -> str:
    if not isinstance(oa_data, dict):
        return pd.NA
    primary_loc = oa_data.get('primary_location') or {}
    source = (primary_loc.get('source') if isinstance(primary_loc, dict) else None) or {}
    venue_name = source.get('display_name') if isinstance(source, dict) else None
    host_org = source.get('host_organization_name') if isinstance(source, dict) else None
    loc_parts = [str(p).strip() for p in [venue_name, host_org] if p and str(p).strip()]
    return " - ".join(loc_parts) if loc_parts else pd.NA

def format_list_of_dicts(data: list, key: str = 'display_name') -> str:
    if not data or not isinstance(data, list):
        return pd.NA
    items = [str(item.get(key)).strip() for item in data if isinstance(item, dict) and item.get(key) and str(item.get(key)).strip()]
    return "; ".join(items) if items else pd.NA

def _get_field(row: pd.Series, field_name: str):
    """Safely extracts a scalar non-null non-empty string value from a row, handling duplicate column names."""
    val = row.get(field_name)
    if val is None:
        return None
    if isinstance(val, pd.Series):
        for v in val:
            if pd.notna(v) and str(v).strip() != '' and str(v).strip().lower() != 'nan':
                return str(v).strip()
        return None
    if isinstance(val, (list, tuple)):
        for v in val:
            if pd.notna(v) and str(v).strip() != '' and str(v).strip().lower() != 'nan':
                return str(v).strip()
        return None
    if pd.notna(val) and str(val).strip() != '' and str(val).strip().lower() != 'nan':
        return str(val).strip()
    return None

def needs_enrichment(row: pd.Series, fields_to_enrich: list, is_ultimate: bool = False) -> bool:
    if is_ultimate:
        return True
    doi_val = _get_field(row, 'DOI')
    title_val = _get_field(row, 'Title')
    if not doi_val and title_val:
        return True
    # Mandatory author standardization: always enrich if authors contain initials
    author_val = _get_field(row, 'Author')
    if author_has_initials(author_val):
        return True
    for field in fields_to_enrich:
        val = _get_field(row, field)
        if val is None:
            return True
    return False

# ---------------------------------------------------------
# API Fetchers (Tiers)
# ---------------------------------------------------------

def _execute_openalex_chunks(batches: list, chunk_fn, partial_results: dict = None) -> dict:
    """Runs OpenAlex batch chunks concurrently with immediate queue cancellation on quota exhaustion."""
    results = partial_results if partial_results is not None else {}
    if not batches:
        return results

    max_w = min(4, len(batches))
    if max_w <= 1:
        for b in batches:
            results.update(chunk_fn(b))
        return results

    stop_event = threading.Event()

    def _guarded_chunk(batch):
        if stop_event.is_set():
            return {}
        return chunk_fn(batch)

    executor = ThreadPoolExecutor(max_workers=max_w)
    aborted = False
    try:
        futures = [executor.submit(_guarded_chunk, b) for b in batches]
        for fut in as_completed(futures):
            try:
                chunk_res = fut.result()
                if chunk_res:
                    results.update(chunk_res)
            except ApiQuotaExceededError:
                aborted = True
                stop_event.set()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        if not aborted:
            executor.shutdown(wait=True)
    return results


# Tier 1: OpenAlex Batch
def fetch_openalex_batch(dois: list, log_list: list = None, partial_results: dict = None) -> dict:
    if not dois:
        return partial_results if partial_results is not None else {}
    clean_dois = list(dict.fromkeys([
        str(doi).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
        for doi in dois if pd.notna(doi) and str(doi).strip()
    ]))
    if not clean_dois:
        return partial_results if partial_results is not None else {}

    batch_size = 50
    batches = [clean_dois[i:i + batch_size] for i in range(0, len(clean_dois), batch_size)]

    def _fetch_oa_doi_chunk(batch: list) -> dict:
        chunk_res = {}
        filter_str = "doi:" + "|".join(batch)
        url = f"https://api.openalex.org/works?filter={filter_str}&per-page={batch_size}"
        response = _openalex_get_with_failover(
            url,
            timeout=15,
            log_list=log_list,
            label="OpenAlex batch",
            wait_limiter=True,
        )
        if response is not None and response.status_code == 200:
            data = response.json() or {}
            for work in (data.get('results') or []):
                if not isinstance(work, dict):
                    continue
                work_doi = work.get('doi')
                if work_doi:
                    work_doi_clean = str(work_doi).replace("https://doi.org/", "").lower()
                    chunk_res[work_doi_clean] = work
        return chunk_res

    return _execute_openalex_chunks(batches, _fetch_oa_doi_chunk, partial_results=partial_results)

def fetch_openalex_batch_by_pmids(pmids: list, log_list: list = None, partial_results: dict = None) -> dict:
    if not pmids:
        return partial_results if partial_results is not None else {}
    clean_pmids = []
    for p in pmids:
        digits = _clean_pmid_str(p)
        if digits:
            clean_pmids.append(digits)
    if not clean_pmids:
        return partial_results if partial_results is not None else {}

    seen = set()
    unique_pmids = [p for p in clean_pmids if not (p in seen or seen.add(p))]

    batch_size = 50
    batches = [unique_pmids[i:i + batch_size] for i in range(0, len(unique_pmids), batch_size)]

    def _fetch_oa_pmid_chunk(batch: list) -> dict:
        chunk_res = {}
        filter_str = "pmid:" + "|".join(batch)
        url = f"https://api.openalex.org/works?filter={filter_str}&per-page={batch_size}"
        response = _openalex_get_with_failover(
            url,
            timeout=15,
            log_list=log_list,
            label="OpenAlex PMID batch",
            wait_limiter=True,
        )
        if response is not None and response.status_code == 200:
            data = response.json() or {}
            for work in (data.get('results') or []):
                if not isinstance(work, dict):
                    continue
                pmid_url = (work.get('ids') or {}).get('pmid', '')
                if pmid_url:
                    pmid_val = str(pmid_url).rstrip('/').split('/')[-1]
                    chunk_res[pmid_val] = work
        return chunk_res

    return _execute_openalex_chunks(batches, _fetch_oa_pmid_chunk, partial_results=partial_results)

# Tier 2: Crossref
def fetch_crossref_by_doi(doi: str, log_list: list = None, save_cache: bool = True) -> dict:
    if pd.isna(doi) or not str(doi).strip():
        return None
    clean_doi = str(doi).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
    if not clean_doi:
        return None

    cache = _load_cr_cache()
    if clean_doi in cache:
        entry = cache[clean_doi]
        if isinstance(entry, dict) and entry.get("_not_found"):
            return None
        return entry

    _cr_limiter.wait()
    url = f"https://api.crossref.org/works/{clean_doi}"
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = _get_http_session().get(url, headers=HEADERS, timeout=12)
            if response.status_code == 200:
                data = response.json().get('message')
                if data:
                    with _CR_CACHE_LOCK:
                        cache[clean_doi] = data
                    if save_cache:
                        _save_cr_cache(cache)
                    return data
                break
            elif response.status_code == 404:
                with _CR_CACHE_LOCK:
                    cache[clean_doi] = {"_not_found": True}
                if save_cache:
                    _save_cr_cache(cache)
                return None
            elif response.status_code in [429, 500, 502, 503, 504]:
                time.sleep(0.5 * (attempt + 1))
            else:
                break
        except Exception as e:
            if attempt == max_retries - 1 and log_list is not None:
                log_list.append(f"[API ERROR] Crossref dropped for DOI {clean_doi}: {str(e)[:100]}")
            time.sleep(0.5)
    return None

def fetch_crossref_batch_concurrent(dois: list, log_list: list = None, max_workers: int = 6, on_progress: callable = None) -> dict:
    """Concurrently fetches Crossref metadata for candidate DOIs using batch filter chunks (40 DOIs/call) with single-DOI fallback."""
    if not dois:
        return {}
    clean_dois = list(dict.fromkeys([
        str(d).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
        for d in dois if pd.notna(d) and str(d).strip()
    ]))
    if not clean_dois:
        return {}

    cache = _load_cr_cache()
    results = {}
    missing_dois = []
    for d in clean_dois:
        if d in cache:
            entry = cache[d]
            if isinstance(entry, dict) and not entry.get("_not_found"):
                results[d] = entry
        else:
            missing_dois.append(d)

    if not missing_dois:
        return results

    completed_count = len(clean_dois) - len(missing_dois)
    total_count = len(clean_dois)

    def _fetch_single(cd):
        res = fetch_crossref_by_doi(cd, log_list=log_list, save_cache=False)
        return cd, res

    # Separate DOIs containing commas (rare SICI DOIs incompatible with comma-delimited filter) from batchable DOIs
    comma_dois = [d for d in missing_dois if "," in d]
    batchable_dois = [d for d in missing_dois if "," not in d]
    chunk_size = 40
    chunks = [batchable_dois[i:i + chunk_size] for i in range(0, len(batchable_dois), chunk_size)]

    def _fetch_chunk(chunk: list) -> dict:
        chunk_found = {}
        flt = ",".join(f"doi:{d}" for d in chunk)
        url = "https://api.crossref.org/works"
        params = {"filter": flt, "rows": len(chunk)}
        success = False
        for attempt in range(3):
            _cr_limiter.wait()
            try:
                resp = _get_http_session().get(url, params=params, headers=HEADERS, timeout=18)
                if resp.status_code == 200:
                    items = ((resp.json() or {}).get("message") or {}).get("items") or []
                    for item in items:
                        if isinstance(item, dict) and item.get("DOI"):
                            idoi = str(item.get("DOI")).strip().lower()
                            chunk_found[idoi] = item
                    with _CR_CACHE_LOCK:
                        for d in chunk:
                            if d in chunk_found:
                                cache[d] = chunk_found[d]
                    # For any DOI in the chunk not returned by the filter index (e.g. alias DOIs), verify individually
                    for d in chunk:
                        if d not in chunk_found:
                            _, single_data = _fetch_single(d)
                            if single_data:
                                chunk_found[d] = single_data
                    success = True
                    break
                elif resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.5 * (attempt + 1))
                else:
                    break
            except Exception:
                time.sleep(0.5 * (attempt + 1))

        if not success:
            for d in chunk:
                _, single_data = _fetch_single(d)
                if single_data:
                    chunk_found[d] = single_data
        return chunk_found

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        chunk_futures = {executor.submit(_fetch_chunk, c): c for c in chunks}
        single_futures = {executor.submit(_fetch_single, d): d for d in comma_dois}

        for future in as_completed(chunk_futures):
            c_list = chunk_futures[future]
            completed_count += len(c_list)
            try:
                c_res = future.result()
                if c_res:
                    results.update(c_res)
            except Exception:
                pass
            if on_progress and (completed_count % 200 < len(c_list) or completed_count >= total_count):
                try:
                    on_progress(min(completed_count, total_count), total_count, len(results))
                except Exception:
                    pass

        for future in as_completed(single_futures):
            completed_count += 1
            try:
                cd, data = future.result()
                if data:
                    results[cd] = data
            except Exception:
                pass
            if on_progress and completed_count >= total_count:
                try:
                    on_progress(min(completed_count, total_count), total_count, len(results))
                except Exception:
                    pass

    _save_cr_cache(cache)
    return results

# Tier 3: PubMed (Batched up to 100 PMIDs per call, <= 3 req/sec)
def fetch_pubmed_batch(pmids: list) -> dict:
    if not pmids:
        return {}
    clean_pmids = []
    for p in pmids:
        cp = _clean_pmid_str(p)
        if cp:
            clean_pmids.append(cp)
    if not clean_pmids:
        return {}

    seen = set()
    unique_pmids = [p for p in clean_pmids if not (p in seen or seen.add(p))]

    results = {}
    batch_size = 100
    for i in range(0, len(unique_pmids), batch_size):
        chunk = unique_pmids[i:i+batch_size]
        id_str = ",".join(chunk)
        efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={id_str}&retmode=xml"
        try:
            _pm_limiter.wait()  # Strictly <= 3 req/sec NCBI polite rate limit
            response = _get_http_session().get(efetch_url, headers=HEADERS, timeout=20)
            if response.status_code == 200:
                try:
                    root = ET.fromstring(response.content)
                    for article in root.findall(".//PubmedArticle"):
                        pmid_node = article.find(".//MedlineCitation/PMID")
                        if pmid_node is None or not pmid_node.text:
                            continue
                        p_id = pmid_node.text.strip()
                        mesh_matches = [
                            desc.text.strip()
                            for desc in article.findall(".//MeshHeading/DescriptorName")
                            if desc.text
                        ]
                        abstract_parts = [
                            ab.text.strip()
                            for ab in article.findall(".//Abstract/AbstractText")
                            if ab.text
                        ]
                        abstract = " ".join(abstract_parts) if abstract_parts else None
                        pm_doi = None
                        for aid in article.findall(".//ArticleId"):
                            if aid.get('IdType') == 'doi' and aid.text:
                                pm_doi = extract_valid_doi(aid.text)
                                if pm_doi:
                                    break
                        results[p_id] = {
                            'mesh': mesh_matches,
                            'abstract': abstract,
                            'doi': pm_doi,
                        }
                except Exception:
                    # Regex fallback if malformed XML chunk
                    articles_raw = response.text.split("<PubmedArticle>")
                    for raw in articles_raw[1:]:
                        pmid_m = re.search(r'<PMID[^>]*>(.*?)</PMID>', raw)
                        if not pmid_m:
                            continue
                        p_id = pmid_m.group(1).strip()
                        mesh_matches = re.findall(r'<DescriptorName[^>]*>(.*?)</DescriptorName>', raw)
                        abstract_matches = re.findall(r'<AbstractText[^>]*>(.*?)</AbstractText>', raw)
                        doi_m = re.search(r'<ArticleId[^>]*IdType=["\']doi["\'][^>]*>(.*?)</ArticleId>', raw)
                        pm_doi = extract_valid_doi(doi_m.group(1)) if doi_m else None
                        results[p_id] = {
                            'mesh': mesh_matches,
                            'abstract': " ".join(abstract_matches) if abstract_matches else None,
                            'doi': pm_doi,
                        }
        except Exception:
            pass
    return results

def fetch_pubmed_by_pmid(pmid: str) -> dict:
    cp = _clean_pmid_str(pmid)
    if not cp:
        return None
    res = fetch_pubmed_batch([cp])
    return res.get(cp)

# Tier 4: Semantic Scholar (Batched up to 500 DOIs per call, adaptive cooldown & negative caching)
_SS_CACHE = None
_SS_CACHE_LOCK = threading.Lock()
_SS_STATE_LOCK = threading.Lock()
_ss_cooldown_until = 0.0


def _get_ss_headers() -> dict:
    h = dict(HEADERS)
    s2_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if s2_key and s2_key.strip():
        h["x-api-key"] = s2_key.strip()
    return h


def _load_ss_cache() -> dict:
    global _SS_CACHE
    if _SS_CACHE is not None:
        return _SS_CACHE
    with _SS_CACHE_LOCK:
        if _SS_CACHE is not None:
            return _SS_CACHE
        if os.path.exists(SS_CACHE_FILE):
            try:
                with open(SS_CACHE_FILE, "r", encoding="utf-8") as f:
                    _SS_CACHE = json.load(f)
                    return _SS_CACHE
            except Exception:
                _SS_CACHE = {}
        else:
            _SS_CACHE = {}
    return _SS_CACHE


def _save_ss_cache(cache: dict):
    global _SS_CACHE
    with _SS_CACHE_LOCK:
        _SS_CACHE = cache
        try:
            with open(SS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(dict(cache), f, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass


def _ss_request(method: str, url: str, is_batch: bool = False, log_list: list = None, **kwargs):
    """
    Executes a Semantic Scholar HTTP request with adaptive 429 cooldown,
    Retry-After support, and negative-stall protection for single-record fallbacks.
    """
    global _ss_cooldown_until
    label = "Semantic Scholar batch" if is_batch else "Semantic Scholar lookup"
    max_retries = 3 if is_batch else 2

    for attempt in range(max_retries):
        with _SS_STATE_LOCK:
            rem_cd = _ss_cooldown_until - time.time()
        if rem_cd > 0:
            if is_batch and rem_cd <= 35.0:
                time.sleep(rem_cd)
            else:
                return None

        try:
            _ss_limiter.wait()
            resp = _get_http_session().request(method, url, headers=_get_ss_headers(), **kwargs)
            if resp.status_code == 200:
                return resp
            elif resp.status_code == 429:
                ra_raw = resp.headers.get("Retry-After")
                try:
                    ra_sec = float(ra_raw) if ra_raw else 0.0
                except ValueError:
                    ra_sec = 0.0

                if is_batch and attempt < max_retries - 1:
                    wait_s = min(30.0, max(ra_sec, 6.0 * (attempt + 1)))
                    if log_list is not None:
                        log_list.append(
                            f"[API WARN] {label} rate-limited (HTTP 429). Waiting {wait_s:.0f}s (Retry {attempt+1}/{max_retries})..."
                        )
                    time.sleep(wait_s)
                    continue

                if not is_batch and ra_sec > 0 and ra_sec <= 8.0 and attempt < max_retries - 1:
                    time.sleep(ra_sec)
                    continue

                cd_secs = min(120.0, max(60.0, ra_sec))
                with _SS_STATE_LOCK:
                    first_cd = time.time() >= _ss_cooldown_until
                    _ss_cooldown_until = max(_ss_cooldown_until, time.time() + cd_secs)
                if first_cd and log_list is not None:
                    log_list.append(
                        f"[API WARN] {label} hit HTTP 429 limit; pausing Semantic Scholar requests for {cd_secs:.0f}s cooldown."
                    )
                return None
            elif resp.status_code in (500, 502, 503, 504):
                if attempt < max_retries - 1:
                    if log_list is not None:
                        log_list.append(f"[API WARN] {label} failed (HTTP {resp.status_code}). Retry {attempt+1}/{max_retries}...")
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return None
            else:
                return resp
        except Exception as e:
            if attempt == max_retries - 1:
                if log_list is not None:
                    log_list.append(f"[API WARN] {label} skipped after retries: {str(e)[:120]}")
                return None
            if log_list is not None:
                log_list.append(f"[API WARN] {label} timeout. Retry {attempt+1}/{max_retries}...")
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_semanticscholar_batch(dois: list, log_list: list = None) -> dict:
    if not dois:
        return {}
    clean_dois = [
        str(doi).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
        for doi in dois
        if pd.notna(doi) and str(doi).strip()
    ]
    if not clean_dois:
        return {}

    seen = set()
    unique_dois = [d for d in clean_dois if not (d in seen or seen.add(d))]

    cache = _load_ss_cache()
    results = {}
    missing_dois = []

    for d in unique_dois:
        if d in cache:
            entry = cache[d]
            if isinstance(entry, dict) and not entry.get("_not_found"):
                results[d] = entry
        else:
            missing_dois.append(d)

    if not missing_dois:
        return results

    batch_size = 500
    is_batch = len(missing_dois) > 1
    cache_dirty = False
    for i in range(0, len(missing_dois), batch_size):
        chunk = missing_dois[i:i+batch_size]
        ids_payload = [f"DOI:{c}" for c in chunk]
        url = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,tldr,authors,authors.name,authors.authorId"

        resp = _ss_request("POST", url, is_batch=is_batch, log_list=log_list, json={"ids": ids_payload}, timeout=30)
        if resp is not None and resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list):
                for doi_key, paper in zip(chunk, data):
                    if paper and isinstance(paper, dict) and not paper.get('error'):
                        results[doi_key] = paper
                        cache[doi_key] = paper
                    else:
                        # Negative cache so unindexed DOIs are not re-queried 1-by-1 in the loop
                        cache[doi_key] = {"_not_found": True}
                    cache_dirty = True

    if cache_dirty:
        _save_ss_cache(cache)

    return results

def fetch_semanticscholar_by_doi(doi: str, log_list: list = None) -> dict:
    if pd.isna(doi) or not str(doi).strip(): return None
    clean_doi = str(doi).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
    batch_res = fetch_semanticscholar_batch([clean_doi], log_list=log_list)
    return batch_res.get(clean_doi)

# ---------------------------------------------------------
# Title Normalization & Multi-Signal Triangulation
# ---------------------------------------------------------
def normalize_title_for_matching(title: str) -> str:
    if not title or pd.isna(title):
        return ""
    from utils.formatters import repair_mojibake
    t = repair_mojibake(str(title)).strip().lower()
    t = re.sub(r'^[\[\(]\s*|\s*[\]\)]$', '', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'[^\w\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def token_sort_similarity(s1: str, s2: str) -> float:
    w1 = " ".join(sorted(s1.split()))
    w2 = " ".join(sorted(s2.split()))
    if not w1 or not w2:
        return 0.0
    return difflib.SequenceMatcher(None, w1, w2).ratio()

def extract_author_surnames(author_str: str) -> list[str]:
    if not author_str or pd.isna(author_str):
        return []
    from utils.formatters import repair_mojibake
    author_str = repair_mojibake(str(author_str))
    surnames = []
    authors = re.split(r';|\band\b', str(author_str), flags=re.IGNORECASE)
    for auth in authors:
        cleaned = re.sub(r'[^\w\s]', '', auth).strip()
        tokens = [tok.lower() for tok in cleaned.split() if len(tok) >= 2]
        if tokens:
            surnames.extend([t for t in tokens if len(t) >= 3])
    return list(set(surnames))

def verify_candidate_match(query_title: str, query_author: str, query_year: str,
                           cand_title: str, cand_authors: list | str, cand_year: str) -> tuple[bool, float]:
    """
    Triangulates candidate bibliographic match across Title similarity,
    Author overlap, and Publication Year proximity to eliminate false positives.
    Grounded in multi-attribute bibliographic record linkage and string matching
    theory (Navarro, 2001; Christen, 2012, Data Matching; Visser et al., 2021):
      - Direct normalized title match threshold: >= 0.85 (Ratcliff-Obershelp / token-sort)
      - Composite multi-signal acceptance threshold: >= 0.82 (or >= 0.78 with verified
        first/co-author surname overlap and title_sim >= 0.76).
    """
    if not query_title or not cand_title:
        return False, 0.0

    q_norm = normalize_title_for_matching(query_title)
    c_norm = normalize_title_for_matching(cand_title)
    if not q_norm or not c_norm:
        return False, 0.0

    if q_norm == c_norm:
        title_sim = 1.0
    else:
        seq_sim = difflib.SequenceMatcher(None, q_norm, c_norm).ratio()
        tok_sim = token_sort_similarity(q_norm, c_norm)
        title_sim = max(seq_sim, tok_sim)
        
        # Subtitle handling (prefix containment or colon/dash split)
        prefix_match = False
        min_len = min(len(q_norm), len(c_norm))
        if min_len >= 18 and (q_norm.startswith(c_norm) or c_norm.startswith(q_norm)):
            prefix_match = True
        else:
            q_main = normalize_title_for_matching(re.split(r'[:\-\u2013\u2014]', str(query_title))[0])
            c_main = normalize_title_for_matching(re.split(r'[:\-\u2013\u2014]', str(cand_title))[0])
            if (len(q_main) >= 18 and q_main == c_norm) or (len(c_main) >= 18 and c_main == q_norm):
                prefix_match = True
        
        if prefix_match:
            title_sim = max(title_sim, 0.84)

    author_matched = False
    author_bonus = 0.0
    if query_author:
        q_surnames = set(extract_author_surnames(query_author))
        if q_surnames:
            c_author_text = ""
            if isinstance(cand_authors, list):
                for a in cand_authors:
                    if isinstance(a, dict):
                        c_author_text += " " + str(a.get('family') or '') + " " + str(a.get('name') or '') + " " + str((a.get('author') or {}).get('display_name') or '')
                    else:
                        c_author_text += " " + str(a or '')
            else:
                c_author_text = str(cand_authors or '')
            c_surnames = set(extract_author_surnames(c_author_text))
            
            overlap = q_surnames & c_surnames
            if overlap:
                author_matched = True
                author_bonus = 0.08
            elif len(q_surnames) >= 2 and len(c_surnames) >= 2 and title_sim < 0.90:
                author_bonus = -0.15

    year_bonus = 0.0
    if query_year and cand_year:
        try:
            m_qy = re.search(r'\b(19\d\d|20\d\d)\b', str(query_year))
            m_cy = re.search(r'\b(19\d\d|20\d\d)\b', str(cand_year))
            if m_qy and m_cy:
                diff = abs(int(m_qy.group(1)) - int(m_cy.group(1)))
                if diff == 0:
                    year_bonus = 0.05
                elif diff == 1:
                    year_bonus = 0.02
                elif diff > 3 and title_sim < 0.92:
                    year_bonus = -0.12
        except Exception:
            pass

    confidence = min(1.0, max(0.0, title_sim + author_bonus + year_bonus))

    if title_sim >= 0.85:
        return True, confidence
    if author_matched and title_sim >= 0.76 and confidence >= 0.78:
        return True, confidence
    if confidence >= 0.82:
        return True, confidence

    return False, confidence

# ---------------------------------------------------------
# Multi-Engine DOI Search Functions
# ---------------------------------------------------------
def fetch_doi_from_crossref(title: str, author: str = None, year: str = None, log_list: list = None) -> tuple[str | None, dict | None, float]:
    """Queries Crossref Works Search for a matching paper and returns (doi, item_data, confidence)."""
    if not title or pd.isna(title):
        return None, None, 0.0
    clean_title = normalize_title_for_matching(title)
    if not clean_title:
        return None, None, 0.0

    params = {'query.title': clean_title, 'rows': 3}
    if author:
        surnames = extract_author_surnames(author)
        if surnames:
            params['query.author'] = surnames[0]

    _cr_limiter.wait()
    try:
        resp = _get_http_session().get("https://api.crossref.org/works", params=params, headers=HEADERS, timeout=12)
        if resp.status_code == 200:
            items = ((resp.json() or {}).get('message') or {}).get('items') or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                cand_doi = extract_valid_doi(item.get('DOI'))
                if not cand_doi:
                    continue
                cand_titles = item.get('title') or []
                cand_title = cand_titles[0] if (isinstance(cand_titles, list) and cand_titles) else ""
                cand_authors = item.get('author') or []
                
                cand_year = None
                for date_key in ['published-print', 'published-online', 'issued', 'created']:
                    parts = (item.get(date_key) or {}).get('date-parts') or []
                    if parts and isinstance(parts[0], list) and parts[0] and parts[0][0]:
                        cand_year = str(parts[0][0])
                        break

                is_match, conf = verify_candidate_match(title, author, year, cand_title, cand_authors, cand_year)
                if is_match:
                    return cand_doi, item, conf
    except Exception as e:
        if log_list is not None:
            log_list.append(f"[DOI Crossref WARN] Search exception: {str(e)[:100]}")
    return None, None, 0.0

def fetch_doi_from_openalex(title: str, author: str = None, year: str = None, log_list: list = None) -> tuple[str | None, dict | None, float]:
    """Queries OpenAlex BM25 search for a matching work and returns (doi, work_data, confidence)."""
    if not title or pd.isna(title):
        return None, None, 0.0
    clean_title = normalize_title_for_matching(title)
    if not clean_title:
        return None, None, 0.0

    params = {'search': clean_title, 'per-page': 3}
    try:
        resp = _openalex_get_with_failover(
            "https://api.openalex.org/works",
            params=params,
            timeout=12,
            log_list=log_list,
            label="OpenAlex title search",
            wait_limiter=True,
        )
        if resp is not None and resp.status_code == 200:
            results = (resp.json() or {}).get('results') or []
            for cand in results:
                if not isinstance(cand, dict):
                    continue
                cand_doi = extract_valid_doi(cand.get('doi'))
                cand_title = cand.get('title') or ""
                cand_authors = cand.get('authorships') or []
                cand_year = str(cand.get('publication_year') or '')

                is_match, conf = verify_candidate_match(title, author, year, cand_title, cand_authors, cand_year)
                if is_match:
                    return cand_doi, cand, conf
    except ApiQuotaExceededError:
        raise
    except Exception as e:
        if log_list is not None:
            log_list.append(f"[DOI OpenAlex WARN] Search exception: {str(e)[:100]}")
    return None, None, 0.0

def fetch_doi_from_pubmed(title: str, author: str = None, year: str = None, log_list: list = None) -> tuple[str | None, dict | None, float]:
    """Queries PubMed eSearch & eFetch to recover a biomedical paper's DOI."""
    if not title or pd.isna(title):
        return None, None, 0.0
    clean_title = normalize_title_for_matching(title)
    if not clean_title or len(clean_title) < 10:
        return None, None, 0.0

    params = {
        'db': 'pubmed',
        'term': f"{clean_title}[Title]",
        'retmode': 'json',
        'retmax': 2
    }
    _pm_limiter.wait()
    try:
        sess = _get_http_session()
        resp = sess.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params=params, headers=HEADERS, timeout=12)
        if resp.status_code == 200:
            idlist = ((resp.json() or {}).get('esearchresult') or {}).get('idlist') or []
            if idlist:
                cand_pmid = idlist[0]
                _pm_limiter.wait()
                efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={cand_pmid}&retmode=xml"
                ef_resp = sess.get(efetch_url, headers=HEADERS, timeout=12)
                if ef_resp.status_code == 200:
                    try:
                        root = ET.fromstring(ef_resp.content)
                        article = root.find(".//PubmedArticle")
                        if article is not None:
                            cand_t_node = article.find(".//ArticleTitle")
                            cand_title = cand_t_node.text if cand_t_node is not None else ""
                            cand_doi = None
                            for aid in article.findall(".//ArticleId"):
                                if aid.get('IdType') == 'doi' and aid.text:
                                    cand_doi = extract_valid_doi(aid.text)
                                    break
                            cand_year = None
                            y_node = article.find(".//JournalIssue/PubDate/Year")
                            if y_node is not None:
                                cand_year = y_node.text

                            cand_authors = [
                                (a.find("LastName").text if a.find("LastName") is not None else "")
                                for a in article.findall(".//Author")
                            ]
                            is_match, conf = verify_candidate_match(title, author, year, cand_title, cand_authors, cand_year)
                            if is_match and cand_doi:
                                return cand_doi, {'pmid': cand_pmid, 'title': cand_title}, conf
                    except Exception:
                        pass
    except Exception as e:
        if log_list is not None:
            log_list.append(f"[DOI PubMed WARN] Search exception: {str(e)[:100]}")
    return None, None, 0.0

def fetch_doi_from_semanticscholar(title: str, author: str = None, year: str = None, log_list: list = None) -> tuple[str | None, dict | None, float]:
    """Queries Semantic Scholar Match API as a fallback to locate paper IDs and DOIs."""
    if not title or pd.isna(title):
        return None, None, 0.0
    clean_title = normalize_title_for_matching(title)
    if not clean_title or len(clean_title) < 10:
        return None, None, 0.0

    try:
        resp = _ss_request(
            "GET",
            "https://api.semanticscholar.org/graph/v1/paper/search/match",
            is_batch=False,
            log_list=log_list,
            params={'query': clean_title, 'fields': 'title,authors,year,externalIds'},
            timeout=15
        )
        if resp is not None and resp.status_code == 200:
            data = resp.json().get('data', [])
            if data:
                item = data[0]
                cand_doi = extract_valid_doi((item.get('externalIds') or {}).get('DOI'))
                cand_title = item.get('title') or ""
                cand_authors = item.get('authors', [])
                cand_year = str(item.get('year', ''))

                is_match, conf = verify_candidate_match(title, author, year, cand_title, cand_authors, cand_year)
                if is_match and cand_doi:
                    return cand_doi, item, conf
    except Exception as e:
        if log_list is not None:
            log_list.append(f"[DOI SemanticScholar WARN] Search exception: {str(e)[:100]}")
    return None, None, 0.0

def resolve_single_record_doi(
    rec: dict,
    log_list: list = None,
    save_cache: bool = True,
    graceful_on_oa_quota: bool = False,
    oa_quota_state: dict = None,
) -> dict:
    """Attempts to discover a DOI for a single record across Crossref, OpenAlex, PubMed, and Semantic Scholar."""
    row_idx = rec['row_idx']
    title = rec.get('title')
    author = rec.get('author')
    year = rec.get('year')
    oa_pmid_checked = rec.get('oa_pmid_checked', False)
    pm_pmid_checked = rec.get('pm_pmid_checked', False)

    cache = _load_doi_search_cache()
    norm_t = normalize_title_for_matching(title) if title else ""
    if norm_t and norm_t in cache:
        cached_entry = cache[norm_t]
        return {
            'row_idx': row_idx,
            'doi': cached_entry.get('doi'),
            'engine': cached_entry.get('engine', 'Cache'),
            'conf': cached_entry.get('conf', 1.0),
            'meta': None
        }

    # 1. Primary Engine: Crossref Works Search
    doi, cr_meta, conf = fetch_doi_from_crossref(title, author, year, log_list=log_list)
    if doi:
        if norm_t:
            with _DOI_CACHE_LOCK:
                cache[norm_t] = {'doi': doi, 'engine': 'Crossref', 'conf': conf}
            if save_cache:
                _save_doi_search_cache(cache)
        return {'row_idx': row_idx, 'doi': doi, 'engine': 'Crossref', 'conf': conf, 'meta': cr_meta}

    # 2. Secondary Engine: OpenAlex BM25 Search
    # Optimization (WATERMARK: PLATFORM-OPT-V2): Skip expensive 10-credit full-text search
    # if OpenAlex already confirmed via authoritative PMID lookup in Step 0A that this
    # specific work entity lacks a registered DOI.
    oa_skipped_due_to_quota = False
    if not oa_pmid_checked:
        try:
            doi, oa_meta, conf = fetch_doi_from_openalex(title, author, year, log_list=log_list)
            if doi:
                if norm_t:
                    with _DOI_CACHE_LOCK:
                        cache[norm_t] = {'doi': doi, 'engine': 'OpenAlex', 'conf': conf}
                    if save_cache:
                        _save_doi_search_cache(cache)
                return {'row_idx': row_idx, 'doi': doi, 'engine': 'OpenAlex', 'conf': conf, 'meta': oa_meta}
        except ApiQuotaExceededError as q_err:
            if not graceful_on_oa_quota:
                raise
            oa_skipped_due_to_quota = True
            if oa_quota_state is not None and not oa_quota_state.get("error"):
                oa_quota_state["error"] = str(q_err)

    # 3. Tertiary Engine: PubMed eSearch (Biomedical)
    # Skip redundant title-based PubMed search if Step 0A already inspected this record's exact PMID in PubMed eFetch XML.
    if not pm_pmid_checked:
        doi, pm_meta, conf = fetch_doi_from_pubmed(title, author, year, log_list=log_list)
        if doi:
            if norm_t:
                with _DOI_CACHE_LOCK:
                    cache[norm_t] = {'doi': doi, 'engine': 'PubMed', 'conf': conf}
                if save_cache:
                    _save_doi_search_cache(cache)
            return {'row_idx': row_idx, 'doi': doi, 'engine': 'PubMed', 'conf': conf, 'meta': pm_meta}

    # 4. Final Fallback: Semantic Scholar Match API
    doi, ss_meta, conf = fetch_doi_from_semanticscholar(title, author, year, log_list=log_list)
    if doi:
        if norm_t:
            with _DOI_CACHE_LOCK:
                cache[norm_t] = {'doi': doi, 'engine': 'Semantic Scholar', 'conf': conf}
            if save_cache:
                _save_doi_search_cache(cache)
        return {'row_idx': row_idx, 'doi': doi, 'engine': 'Semantic Scholar', 'conf': conf, 'meta': ss_meta}

    if norm_t and not oa_skipped_due_to_quota:
        with _DOI_CACHE_LOCK:
            cache[norm_t] = {'doi': None, 'engine': None, 'conf': 0.0}
        if save_cache:
            _save_doi_search_cache(cache)
    return {'row_idx': row_idx, 'doi': None, 'engine': None, 'conf': 0.0, 'meta': None}

def resolve_missing_dois_concurrent(
    records_to_resolve: list,
    log_list: list = None,
    max_workers: int = 8,
    on_progress: callable = None,
    graceful_on_oa_quota: bool = False,
    partial_results: dict = None,
    oa_quota_state: dict = None,
) -> dict:
    """Concurrently discovers DOIs for records using ThreadPoolExecutor with politeness rate limiters."""
    results = partial_results if partial_results is not None else {}
    if not records_to_resolve:
        return results

    completed_count = 0
    total_count = len(records_to_resolve)
    stop_event = threading.Event()
    if oa_quota_state is None:
        oa_quota_state = {}

    def _guarded_resolve(rec):
        if stop_event.is_set():
            return None
        return resolve_single_record_doi(
            rec,
            log_list=log_list,
            save_cache=False,
            graceful_on_oa_quota=graceful_on_oa_quota,
            oa_quota_state=oa_quota_state,
        )

    executor = ThreadPoolExecutor(max_workers=max_workers)
    aborted = False
    try:
        futures = {executor.submit(_guarded_resolve, rec): rec for rec in records_to_resolve}
        for future in as_completed(futures):
            completed_count += 1
            rec = futures[future]
            try:
                res = future.result()
                if res and res.get('doi'):
                    results[res['row_idx']] = res
                    if log_list is not None:
                        t_disp = str(rec.get('title') or '')[:60]
                        log_list.append(
                            f"[DOI Discovery] Row {res['row_idx']}: Found DOI '{res['doi']}' via {res.get('engine')} "
                            f"(conf: {res.get('conf', 1.0):.2f}) for Title: '{t_disp}'"
                        )
                elif res is not None:
                    if log_list is not None:
                        t_disp = str(rec.get('title') or '')[:60]
                        log_list.append(
                            f"[DOI Discovery - No Match] Row {rec['row_idx']}: No matching DOI found across engines for Title: '{t_disp}'"
                        )
            except ApiQuotaExceededError:
                aborted = True
                stop_event.set()
                _save_doi_search_cache(_load_doi_search_cache())
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            except Exception as e:
                if log_list is not None:
                    log_list.append(f"[DOI Resolver Exception] Row {rec['row_idx']}: {str(e)[:100]}")

            if completed_count % 200 == 0:
                _save_doi_search_cache(_load_doi_search_cache())

            if on_progress:
                try:
                    on_progress(completed_count, total_count, len(results))
                except Exception:
                    pass
    finally:
        if not aborted:
            executor.shutdown(wait=True)

    _save_doi_search_cache(_load_doi_search_cache())
    return results

def fetch_openalex_data_by_title(title: str, author: str = None, year: str = None) -> dict:
    """Residual helper for unindexed non-DOI records, using BM25 search with metadata triangulation."""
    doi, oa_cand, conf = fetch_doi_from_openalex(title, author=author, year=year)
    return oa_cand if conf >= 0.82 else None

def extract_openalex_publisher(oa_data: dict) -> str | None:
    """Extracts publisher or host organization comprehensively from OpenAlex work structure."""
    if not oa_data or not isinstance(oa_data, dict):
        return None
    prim = oa_data.get('primary_location') or {}
    src = (prim.get('source') if isinstance(prim, dict) else None) or {}
    if isinstance(src, dict):
        if src.get('host_organization_name'):
            return str(src['host_organization_name']).strip()
        if src.get('publisher'):
            return str(src['publisher']).strip()
    best = oa_data.get('best_oa_location') or {}
    b_src = (best.get('source') if isinstance(best, dict) else None) or {}
    if isinstance(b_src, dict):
        if b_src.get('host_organization_name'):
            return str(b_src['host_organization_name']).strip()
        if b_src.get('publisher'):
            return str(b_src['publisher']).strip()
    for loc in (oa_data.get('locations') or []):
        l_src = ((loc or {}).get('source') if isinstance(loc, dict) else None) or {}
        if isinstance(l_src, dict):
            if l_src.get('host_organization_name'):
                return str(l_src['host_organization_name']).strip()
            if l_src.get('publisher'):
                return str(l_src['publisher']).strip()
    for loc in (oa_data.get('locations') or []):
        l_src = ((loc or {}).get('source') if isinstance(loc, dict) else None) or {}
        lineage = (l_src.get('host_organization_lineage_names') if isinstance(l_src, dict) else None) or []
        if lineage and isinstance(lineage, list) and lineage[0]:
            return str(lineage[0]).strip()
    return None

# ---------------------------------------------------------
# Updates Applicator
# ---------------------------------------------------------
def apply_openalex_data(oa_data: dict, row: pd.Series, fields_to_enrich: list, updates: dict, missed: list, is_ultimate: bool = False):
    if not isinstance(oa_data, dict):
        return
    needs_update = lambda f: f in fields_to_enrich and (_get_field(row, f) is None or is_ultimate)
    has_doi = _get_field(row, 'DOI') is not None
    
    updates['enriched'] = True
    
    if not has_doi:
        new_doi = oa_data.get('doi')
        if new_doi: updates['DOI'] = str(new_doi).replace("https://doi.org/", "")
        else: missed.append('DOI')

    if needs_update('PMID') and _get_field(row, 'PMID') is None:
        pmid_raw = (oa_data.get('ids') or {}).get('pmid')
        pmid_clean = _clean_pmid_str(str(pmid_raw).rstrip('/').split('/')[-1]) if pmid_raw else ""
        if pmid_clean:
            updates['PMID'] = pmid_clean
        else:
            missed.append('PMID')
        
    updates['OpenAlex ID'] = str(oa_data.get('id') or '').replace("https://openalex.org/", "")

    # Fetch canonical English title if requested or missing
    if 'Title' in fields_to_enrich or needs_update('Title'):
        oa_title = oa_data.get('title')
        if oa_title and str(oa_title).strip():
            updates['Title'] = str(oa_title).strip()

    author_curr = _get_field(row, 'Author')
    if 'Author' in fields_to_enrich or needs_update('Author') or (author_curr and author_has_initials(str(author_curr))):
        oa_authorships = oa_data.get('authorships') or []
        if oa_authorships:
            if author_curr and pd.notna(author_curr) and str(author_curr).strip():
                raw_list = split_authors_string(str(author_curr))
                resolved, was_enr = disambiguate_paper_authors(raw_list, oa_authorships=oa_authorships)
                if was_enr:
                    updates['Author'] = "; ".join(a['full_name'] for a in resolved)
                else:
                    new_auth_str = "; ".join(a['full_name'] for a in resolved)
                    if new_auth_str and new_auth_str != str(author_curr).strip():
                        updates['Author'] = new_auth_str
                    else:
                        val = format_authors(oa_authorships)
                        if pd.notna(val) and str(val).strip():
                            updates['Author'] = standardize_author_string(str(val))
            else:
                val = format_authors(oa_authorships)
                if pd.notna(val) and str(val).strip():
                    updates['Author'] = standardize_author_string(str(val))
        elif pd.isna(author_curr):
            missed.append('Author')

    if needs_update('Affiliations') or needs_update('Country'):
        aff_val, cnt_val = format_affiliations_and_countries(oa_data.get('authorships'))
        if needs_update('Affiliations'):
            if pd.isna(aff_val): missed.append('Affiliations')
            else: updates['Affiliations'] = aff_val
        if needs_update('Country'):
            if pd.isna(cnt_val): missed.append('Country')
            else: updates['Country'] = cnt_val

    if needs_update('Address'):
        addr_val = format_addresses(oa_data.get('authorships'))
        if pd.notna(addr_val): updates['Address'] = addr_val
        else: missed.append('Address')

    if needs_update('Location'):
        loc_val = format_location_from_oa(oa_data)
        if pd.notna(loc_val): updates['Location'] = loc_val
        else: missed.append('Location')

    # Fetch canonical English abstract if requested or missing
    if 'Abstract' in fields_to_enrich or needs_update('Abstract'):
        val = reconstruct_abstract(oa_data.get('abstract_inverted_index'))
        if pd.notna(val) and str(val).strip():
            updates['Abstract'] = str(val).strip()
        else:
            missed.append('Abstract (OA)')
        
    if 'Keywords' in fields_to_enrich or needs_update('Keywords'):
        val = format_list_of_dicts(oa_data.get('keywords'))
        if pd.notna(val): updates['Keywords'] = val
        else: missed.append('Keywords')
        
    if 'Concepts' in fields_to_enrich or needs_update('Concepts'):
        val = format_list_of_dicts(oa_data.get('concepts'))
        if pd.notna(val): updates['Concepts'] = val
        else: missed.append('Concepts')

    if needs_update('Article References'):
        val = format_references(oa_data.get('referenced_works'))
        if pd.isna(val): missed.append('Article References')
        else: updates['Article References'] = val
         
    if needs_update('Publication Year'):
        val = oa_data.get('publication_year')
        from utils.formatters import clean_year_value
        val_clean = clean_year_value(val)
        if not val_clean: missed.append('Publication Year')
        else: updates['Publication Year'] = val_clean
        
    # In ultimate mode or if Times Cited requested, always refresh citation count
    if 'Times Cited' in fields_to_enrich or needs_update('Times Cited') or is_ultimate:
        val = oa_data.get('cited_by_count')
        if pd.isna(val): missed.append('Times Cited')
        else: updates['Times Cited'] = val

    if needs_update('Publisher'):
        val = extract_openalex_publisher(oa_data)
        if not val: missed.append('Publisher')
        else: updates['Publisher'] = val

    if needs_update('Journal'):
        primary_loc = oa_data.get('primary_location') or {}
        source = (primary_loc.get('source') if isinstance(primary_loc, dict) else None) or {}
        val = source.get('display_name') if isinstance(source, dict) and source.get('display_name') else pd.NA
        if pd.isna(val): missed.append('Journal')
        else: updates['Journal'] = str(val).strip()

    if needs_update('ISSN'):
        primary_loc = oa_data.get('primary_location') or {}
        source = (primary_loc.get('source') if isinstance(primary_loc, dict) else None) or {}
        issn_list = source.get('issn') if isinstance(source, dict) else None
        issn_val = (source.get('issn_l') if isinstance(source, dict) else None) or (
            ", ".join(str(x) for x in issn_list if x) if isinstance(issn_list, list) else issn_list
        )
        if issn_val and str(issn_val).strip(): updates['ISSN'] = str(issn_val).strip()
        else: missed.append('ISSN')
        
    if needs_update('Document Type'):
        val = oa_data.get('type')
        if pd.isna(val): missed.append('Document Type')
        else: updates['Document Type'] = str(val).title()
        
    if needs_update('Language'):
        val = oa_data.get('language')
        if pd.isna(val): missed.append('Language')
        else: updates['Language'] = str(val).upper()
        
    if needs_update('Open Access'):
        oa_status = (oa_data.get('open_access') or {}).get('is_oa')
        if oa_status is None: missed.append('Open Access')
        else: updates['Open Access'] = bool(oa_status)
        
    if needs_update('Funding'):
        val = format_list_of_dicts(oa_data.get('grants'), key='funder_display_name')
        if pd.isna(val): missed.append('Funding')
        else: updates['Funding'] = val

    biblio = oa_data.get('biblio') or {}
    if not isinstance(biblio, dict):
        biblio = {}
    if needs_update('Volume'):
        vol = biblio.get('volume')
        if vol is not None and pd.notna(vol) and str(vol).strip():
            updates['Volume'] = str(vol).strip()
        else:
            missed.append('Volume')
    if needs_update('Issue'):
        iss = biblio.get('issue')
        if iss is not None and pd.notna(iss) and str(iss).strip():
            updates['Issue'] = str(iss).strip()
        else:
            missed.append('Issue')
    if needs_update('Pages'):
        fp = biblio.get('first_page')
        lp = biblio.get('last_page')
        fp_s = str(fp).strip() if fp is not None and pd.notna(fp) and str(fp).strip() else ""
        lp_s = str(lp).strip() if lp is not None and pd.notna(lp) and str(lp).strip() else ""
        if fp_s and lp_s and fp_s != lp_s:
            updates['Pages'] = f"{fp_s}-{lp_s}"
        elif fp_s or lp_s:
            updates['Pages'] = fp_s or lp_s
        else:
            missed.append('Pages')

def extract_crossref_publication_year(cr_data: dict) -> tuple[str | None, str | None, dict]:
    """
    Extracts publication year from Crossref metadata with date intelligence:
    - Collects date-parts from published-online, published-print, issued, created.
    - If published-print is in the future (> current_year) and published-online or issued is present,
      prefers the actual publication date (online/issued).
    - If published-online is earlier than or equal to published-print (Early View / Advance Article),
      prefers published-online as the true public availability date.
    - Returns (cleaned_year, source_date_key, all_dates_dict).
    """
    if not isinstance(cr_data, dict):
        return None, None, {}
    from datetime import datetime
    current_year = datetime.now().year
    
    dates_found = {}
    for k in ['published-online', 'published-print', 'issued', 'created']:
        parts = (cr_data.get(k) or {}).get('date-parts') or []
        if parts and isinstance(parts[0], list) and parts[0] and parts[0][0]:
            try:
                p_strs = [str(x) for x in parts[0] if x is not None]
                dates_found[k] = '-'.join(p_strs)
            except (ValueError, TypeError):
                pass

    if not dates_found:
        return None, None, {}

    year_map = {}
    for k, d_str in dates_found.items():
        try:
            year_map[k] = int(d_str.split('-')[0])
        except (ValueError, IndexError):
            pass

    y_online = year_map.get('published-online')
    y_print = year_map.get('published-print')
    y_issued = year_map.get('issued')
    y_created = year_map.get('created')

    chosen_year = None
    chosen_key = None

    if y_print and y_print > current_year:
        if y_online and y_online <= current_year:
            chosen_year = y_online
            chosen_key = f"published-online ({dates_found.get('published-online')}; avoided future print date {dates_found.get('published-print')})"
        elif y_issued and y_issued <= current_year:
            chosen_year = y_issued
            chosen_key = f"issued ({dates_found.get('issued')}; avoided future print date {dates_found.get('published-print')})"
        elif y_created and y_created <= current_year:
            chosen_year = y_created
            chosen_key = f"created ({dates_found.get('created')}; avoided future print date {dates_found.get('published-print')})"
        else:
            chosen_year = y_print
            chosen_key = f"published-print ({dates_found.get('published-print')})"
    elif y_online:
        chosen_year = y_online
        chosen_key = f"published-online ({dates_found.get('published-online')})"
    elif y_issued:
        chosen_year = y_issued
        chosen_key = f"issued ({dates_found.get('issued')})"
    elif y_print:
        chosen_year = y_print
        chosen_key = f"published-print ({dates_found.get('published-print')})"
    elif y_created:
        chosen_year = y_created
        chosen_key = f"created ({dates_found.get('created')})"

    from utils.formatters import clean_year_value
    val_clean = clean_year_value(chosen_year) if chosen_year else None
    return val_clean, chosen_key, dates_found

def apply_crossref_data(cr_data: dict, row: pd.Series, fields_to_enrich: list, updates: dict, missed: list, existing_updates: dict = None, log_context: dict = None):
    needs_update = lambda f: (
        f in fields_to_enrich 
        and _get_field(row, f) is None 
        and (existing_updates is None or f not in existing_updates or _get_field(existing_updates, f) is None) 
        and f not in updates
    )
    
    if ('Title' in fields_to_enrich or needs_update('Title')) and needs_update('Title') and 'Title' not in updates:
        cr_title = cr_data.get('title')
        if cr_title and isinstance(cr_title, list) and len(cr_title) > 0 and str(cr_title[0]).strip():
            updates['Title'] = str(cr_title[0]).strip()

    if ('Abstract' in fields_to_enrich or needs_update('Abstract')) and needs_update('Abstract') and 'Abstract' not in updates:
        cr_abs = cr_data.get('abstract')
        if cr_abs and str(cr_abs).strip():
            clean_abs = re.sub(r'<[^>]+>', '', str(cr_abs)).strip()
            if clean_abs:
                updates['Abstract'] = clean_abs

    if needs_update('Journal'):
        c_title = cr_data.get('container-title')
        if c_title and isinstance(c_title, list) and len(c_title) > 0 and str(c_title[0]).strip():
            updates['Journal'] = str(c_title[0]).strip()
        elif isinstance(c_title, str) and c_title.strip():
            updates['Journal'] = c_title.strip()

    if needs_update('Publisher'):
        val = cr_data.get('publisher')
        if val:
            if isinstance(val, list):
                val = val[0] if len(val) > 0 else None
            if val and str(val).strip():
                updates['Publisher'] = str(val).strip()
        
    # Publication Year extraction with date intelligence
    cr_year, cr_year_reason, cr_dates = extract_crossref_publication_year(cr_data)
    if log_context is not None:
        log_context['crossref_dates'] = cr_dates
        log_context['crossref_year_reason'] = cr_year_reason
        log_context['crossref_year'] = cr_year

    if needs_update('Publication Year'):
        if cr_year:
            updates['Publication Year'] = cr_year
            
    author_curr = updates.get('Author') or (existing_updates.get('Author') if existing_updates else None) or _get_field(row, 'Author')
    if 'Author' in fields_to_enrich or needs_update('Author') or (author_curr and author_has_initials(str(author_curr))):
        authors = cr_data.get('author') or []
        if authors and isinstance(authors, list):
            if author_curr and pd.notna(author_curr) and str(author_curr).strip():
                raw_list = split_authors_string(str(author_curr))
                resolved, was_enr = disambiguate_paper_authors(raw_list, cr_authors=authors)
                if was_enr:
                    updates['Author'] = "; ".join(a['full_name'] for a in resolved)
                else:
                    new_auth_str = "; ".join(a['full_name'] for a in resolved)
                    if new_auth_str and new_auth_str != str(author_curr).strip():
                        updates['Author'] = new_auth_str
            elif 'Author' not in updates and (existing_updates is None or 'Author' not in existing_updates):
                author_names = [
                    standardize_author_name(f"{a.get('given') or ''} {a.get('family') or ''}".strip())
                    for a in authors if isinstance(a, dict) and a.get('family')
                ]
                author_names = [a for a in author_names if a]
                if author_names: updates['Author'] = "; ".join(author_names)

    if needs_update('Volume') and cr_data.get('volume'):
        updates['Volume'] = str(cr_data.get('volume')).strip()
    if needs_update('Issue') and cr_data.get('issue'):
        updates['Issue'] = str(cr_data.get('issue')).strip()
    if needs_update('Pages') and cr_data.get('page'):
        updates['Pages'] = str(cr_data.get('page')).strip()
    if needs_update('ISSN') and cr_data.get('ISSN'):
        issn_list = cr_data.get('ISSN')
        issn_val = ", ".join(str(x).strip() for x in issn_list if x and str(x).strip()) if isinstance(issn_list, list) else str(issn_list).strip()
        if issn_val:
            updates['ISSN'] = issn_val

    # Document Type mapping from Crossref type
    if needs_update('Document Type'):
        cr_type = cr_data.get('type')
        if cr_type:
            type_map = {
                'journal-article': 'Journal Article',
                'proceedings-article': 'Conference Paper',
                'book-chapter': 'Book Chapter',
                'book': 'Book',
                'posted-content': 'Preprint',
                'dataset': 'Dataset',
                'report': 'Report',
                'dissertation': 'Dissertation'
            }
            updates['Document Type'] = type_map.get(str(cr_type).lower(), str(cr_type).title())

    # Language from Crossref language
    if needs_update('Language'):
        lang = cr_data.get('language')
        if lang:
            updates['Language'] = str(lang).upper()

    # Funding from Crossref funder list
    if needs_update('Funding'):
        funders = cr_data.get('funder') or []
        if funders and isinstance(funders, list):
            f_names = [str(f.get('name')).strip() for f in funders if isinstance(f, dict) and f.get('name') and str(f.get('name')).strip()]
            if f_names:
                updates['Funding'] = "; ".join(f_names)

    # Open Access from Crossref license
    if needs_update('Open Access'):
        licenses = cr_data.get('license') or []
        if licenses and isinstance(licenses, list):
            is_oa = any(
                ('creativecommons.org' in str(lic.get('URL') or '').lower() or 'open' in str(lic.get('URL') or '').lower())
                for lic in licenses if isinstance(lic, dict)
            )
            updates['Open Access'] = is_oa

    # Article References from Crossref reference list
    if needs_update('Article References'):
        refs = cr_data.get('reference') or []
        if refs and isinstance(refs, list):
            ref_dois = [str(r.get('DOI')).strip() for r in refs if isinstance(r, dict) and r.get('DOI') and str(r.get('DOI')).strip()]
            if ref_dois:
                updates['Article References'] = "; ".join(ref_dois)

    # Times Cited from is-referenced-by-count
    if ('Times Cited' in fields_to_enrich or needs_update('Times Cited')) and needs_update('Times Cited') and 'Times Cited' not in updates:
        cit_count = cr_data.get('is-referenced-by-count')
        if cit_count is not None and pd.notna(cit_count):
            try:
                updates['Times Cited'] = int(cit_count)
            except Exception:
                pass

    # Affiliations & Country from Crossref author affiliations
    if needs_update('Affiliations') or needs_update('Country'):
        cr_authors = cr_data.get('author') or []
        affs = []
        if isinstance(cr_authors, list):
            for a in cr_authors:
                if isinstance(a, dict):
                    for aff in (a.get('affiliation') or []):
                        if isinstance(aff, dict) and aff.get('name'):
                            affs.append(str(aff['name']).strip())
                        elif isinstance(aff, str) and aff.strip():
                            affs.append(aff.strip())
        if affs:
            unique_affs = "; ".join(sorted(set(affs)))
            if needs_update('Affiliations') and 'Affiliations' not in updates:
                updates['Affiliations'] = unique_affs
            if needs_update('Country') and 'Country' not in updates:
                from core.ingestion import extract_country_from_text
                c_found = extract_country_from_text(unique_affs)
                if c_found:
                    updates['Country'] = c_found

    # Keywords from Crossref subject
    if needs_update('Keywords') and 'Keywords' not in updates:
        subjects = cr_data.get('subject') or []
        if subjects and isinstance(subjects, list):
            kw_list = [str(s).strip() for s in subjects if s is not None and str(s).strip()]
            if kw_list:
                updates['Keywords'] = "; ".join(kw_list)

def apply_pubmed_data(pm_data: dict, row: pd.Series, fields_to_enrich: list, updates: dict, missed: list, existing_updates: dict = None):
    needs_update = lambda f: (
        f in fields_to_enrich 
        and _get_field(row, f) is None 
        and (existing_updates is None or f not in existing_updates or _get_field(existing_updates, f) is None) 
        and f not in updates
    )
    if ('Abstract' in fields_to_enrich or needs_update('Abstract')) and needs_update('Abstract') and pm_data.get('abstract'):
        updates['Abstract'] = str(pm_data['abstract']).strip()
    if ('Concepts' in fields_to_enrich or needs_update('Concepts')) and needs_update('Concepts') and pm_data.get('mesh'):
        mesh_list = [str(m).strip() for m in (pm_data.get('mesh') or []) if m is not None and str(m).strip()]
        if mesh_list:
            updates['Concepts'] = "; ".join(mesh_list)

def apply_semanticscholar_data(ss_data: dict, row: pd.Series, fields_to_enrich: list, updates: dict, missed: list, existing_updates: dict = None):
    needs_update = lambda f: (
        f in fields_to_enrich 
        and _get_field(row, f) is None 
        and (existing_updates is None or f not in existing_updates or _get_field(existing_updates, f) is None) 
        and f not in updates
    )
    
    if needs_update('Title') and 'Title' not in updates:
        ss_title = ss_data.get('title')
        if ss_title and str(ss_title).strip():
            updates['Title'] = str(ss_title).strip()

    if needs_update('Abstract') and 'Abstract' not in updates:
        val = ss_data.get('abstract') or (ss_data.get('tldr') or {}).get('text')
        if val and str(val).strip():
            updates['Abstract'] = str(val).strip()

    # Author Disambiguation via Semantic Scholar AER
    author_curr = updates.get('Author') or (existing_updates.get('Author') if existing_updates else None) or _get_field(row, 'Author')
    if author_curr and pd.notna(author_curr) and str(author_curr).strip() and author_has_initials(str(author_curr)):
        ss_authors = ss_data.get('authors', [])
        if ss_authors:
            raw_list = split_authors_string(str(author_curr))
            resolved, was_enr = disambiguate_paper_authors(raw_list, ss_authors=ss_authors)
            if was_enr:
                updates['Author'] = "; ".join(a['full_name'] for a in resolved)
            else:
                new_auth_str = "; ".join(a['full_name'] for a in resolved)
                if new_auth_str and new_auth_str != str(author_curr).strip():
                    updates['Author'] = new_auth_str

# ---------------------------------------------------------
# Main Enrichment Engine
# ---------------------------------------------------------
def enrich_dataset_openalex(
    df: pd.DataFrame, 
    fields_to_enrich: list, 
    log_list: list, 
    file_manifest: dict = None, 
    is_ultimate: bool = False,
    tier_timings: dict = None,
    graceful_on_quota: bool = False,
    quota_warnings: list = None,
) -> pd.DataFrame:
    _oa_key_pool.reset_exhausted()
    df = deduplicate_and_merge_columns(df).reset_index(drop=True)
    # Ensure author standardization is mandatory across all enrichment runs
    if 'Author' not in fields_to_enrich:
        fields_to_enrich = list(fields_to_enrich) + ['Author']

    oa_quota_warnings = quota_warnings if quota_warnings is not None else []
    oa_exhausted_in_run = False
    try:
        st.session_state.last_enrichment_warnings = []
    except Exception:
        pass

    def _record_oa_quota_warning(stage: str, err: Exception):
        nonlocal oa_exhausted_in_run
        oa_exhausted_in_run = True
        msg = f"{stage}: {err}"
        if msg not in oa_quota_warnings:
            oa_quota_warnings.append(msg)
        if log_list is not None:
            log_list.append(f"[API QUOTA WARN] {msg} — preserving partial results & continuing fallbacks.")

    # Ensure text/metadata columns are object dtype to prevent float64 dtype FutureWarnings
    text_cols = [
        'Title', 'Author', 'DOI', 'PMID', 'OpenAlex ID', 'Abstract', 'Journal', 
        'Publisher', 'Country', 'Affiliations', 'Address', 'Location', 
        'Keywords', 'Concepts', 'Article References', 'Document Type', 
        'Language', 'ISSN', 'Volume', 'Issue', 'Pages', 'Funding', 'Open Access'
    ]
    for col in text_cols:
        if col in df.columns:
            if df[col].dtype != 'object':
                df[col] = df[col].astype(object)
        else:
            df[col] = pd.Series(pd.NA, index=df.index, dtype=object)

    # Ensure universal mojibake repair across input text columns
    from utils.formatters import repair_series_mojibake
    for col in text_cols:
        if col in df.columns and col != 'DOI':
            df[col] = repair_series_mojibake(df[col])

    st.write("Starting Data Enrichment Pipeline...")
    start_time = time.time()
    
    # 1. Pre-filter tasks
    tasks = []
    dois_to_fetch = []
    for idx, row in df.iterrows():
        if needs_enrichment(row, fields_to_enrich, is_ultimate=is_ultimate):
            tasks.append((idx, row))
            doi_val = _get_field(row, 'DOI')
            if doi_val:
                dois_to_fetch.append(doi_val)
                
    tasks_count = len(tasks)
    progress_bar = st.progress(0)
    
    if tasks_count == 0:
        if log_list is not None:
            log_list.append("Optimization: No API calls made. All selected fields are already populated in the dataset.")
        progress_bar.progress(1.0)
        return df

    # Baseline DOI Inventory & Pre-Enrichment 25-Column Completeness Snapshot
    initial_doi_mask = df['DOI'].notna() & (df['DOI'].astype(str).str.strip() != '') & (df['DOI'].astype(str).str.lower() != 'nan')
    initial_doi_count = int(initial_doi_mask.sum())
    total_records = len(df)
    pre_enrich_total = len(df)
    from core.ingestion import TARGET_COLUMNS as _CANONICAL_COLS
    pre_enrich_counts = {}
    for _c in _CANONICAL_COLS:
        if _c in df.columns:
            _s = df[_c].astype(str).str.strip().str.lower()
            pre_enrich_counts[_c] = int((df[_c].notna() & (~_s.isin({'', 'nan', 'none', 'null', '<na>', 'n/a', 'nat'}))).sum())
        else:
            pre_enrich_counts[_c] = 0
    t15_dois_discovered = 0
    doi_by_engine = Counter()

    if log_list is not None:
        log_list.append("=" * 75)
        log_list.append(f"STARTING ENRICHMENT PIPELINE: {total_records:,} total records ({initial_doi_count:,} with initial DOIs, {total_records - initial_doi_count:,} lacking DOIs)")
        log_list.append(f"Target fields requested ({len(fields_to_enrich)} fields): {fields_to_enrich}")
        log_list.append(f"DOI Baseline: {initial_doi_count:,} / {total_records:,} records ({(initial_doi_count/total_records*100 if total_records else 0):.1f}% coverage) already indexed.")
        log_list.append("=" * 75)

    # Granular Metric Counters
    t1_queried = len(dois_to_fetch)
    t1_resolved = 0
    t2_passed = 0
    t2_resolved = 0
    t3_passed = 0
    t3_resolved = 0
    t4_passed = 0
    t4_resolved = 0
    t5_passed = 0
    t5_resolved = 0

    t1_fields_cnt = Counter()
    t2_fields_cnt = Counter()
    t3_fields_cnt = Counter()
    t4_fields_cnt = Counter()
    t5_fields_cnt = Counter()

    failed_records_audit = []

    # Main Status Container
    status_box = st.container()
    with status_box:
        st.markdown("<h4 style='font-size: 16px; font-weight: 700; color: #1E293B; margin-bottom: 8px;'><i class='bi bi-activity' style='color: #697aa2;'></i> Live Multi-Tier Enrichment Execution</h4>", unsafe_allow_html=True)
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Dataset Records", f"{total_records:,}")
        m2.metric("Records Evaluated", f"{tasks_count:,}")
        m3.metric("DOIs Available", f"{t1_queried:,}")
        m4.metric("No DOIs (Discovery Target)", f"{tasks_count - t1_queried:,}")
        
        doi_tracker_line = st.empty()
        status_text = st.empty()
        progress_bar = st.progress(0)

    def render_doi_tracker_line(discovered_p0=0, discovered_fallback=0, current_phase=""):
        total_now = initial_doi_count + discovered_p0 + discovered_fallback
        pct_now = (total_now / total_records * 100) if total_records > 0 else 0
        new_now = discovered_p0 + discovered_fallback
        
        badge_text = f"🎯 DOIs Found Up to Now: {total_now:,} / {total_records:,} records ({pct_now:.1f}% coverage)"
        sub_text = f"Initial at Ingestion: {initial_doi_count:,} | Newly Discovered: +{new_now:,}"
        if current_phase:
            sub_text += f" | {current_phase}"
            
        doi_tracker_line.markdown(
            f"""
            <div style="background-color: #F0FDF4; border: 1px solid #BBF7D0; border-left: 5px solid #16A34A; padding: 10px 16px; border-radius: 6px; margin: 8px 0; font-family: inherit;">
                <div style="font-weight: 700; color: #15803D; font-size: 14.5px;">
                    <i class="bi bi-fingerprint" style="margin-right: 5px;"></i> {badge_text}
                </div>
                <div style="color: #166534; font-size: 12.5px; margin-top: 3px;">
                    Initial at Ingestion: <b>{initial_doi_count:,}</b> | Newly Discovered: <b>+{new_now:,}</b> {f'| <em>{current_phase}</em>' if current_phase else ''}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        return badge_text

    # Render initial DOI baseline immediately
    render_doi_tracker_line(0, 0, "Enrichment Initialized")

    # ---------------------------------------------------------
    # Granular Architectural Tier Latency Profiling
    # ---------------------------------------------------------
    dur_p0 = 0.0
    dur_t1_batch = 0.0
    dur_t15_batch = 0.0
    dur_t2_batch = 0.0
    dur_t3_batch = 0.0
    dur_t4_batch = 0.0
    dur_t1_loop = 0.0
    dur_t2_loop = 0.0
    dur_t3_loop = 0.0
    dur_t4_loop = 0.0
    dur_t5_loop = 0.0
    dur_post = 0.0

    # ---------------------------------------------------------
    # PHASE 0: CONCURRENT MULTI-ENGINE DOI DISCOVERY
    # (PubMed PMID -> Crossref Search -> OpenAlex Search -> PubMed Search -> Semantic Scholar)
    # ---------------------------------------------------------
    missing_doi_tasks = [
        (idx, row) for idx, row in tasks
        if not _get_field(row, 'DOI') and _get_field(row, 'Title')
    ]
    missing_doi_idx_set = {idx for idx, _ in missing_doi_tasks}

    t0_discovered = 0
    prefetched_meta = {}
    oa_pmid_batch_results = {}
    pm_batch_results = {}
    queried_oa_pmids = set()

    _t_p0_start = time.perf_counter()
    if missing_doi_tasks:
        status_text.markdown(f"**Phase 0 (DOI Discovery Engine):** Investigating **{len(missing_doi_tasks):,} records missing DOIs** across Crossref, OpenAlex, PubMed, and Semantic Scholar...")
        if log_list is not None:
            log_list.append(f"[Phase 0 Start] Initiating concurrent DOI discovery for {len(missing_doi_tasks):,} records lacking DOIs...")
        
        # Step 0A: Fast batch resolution for records having PMIDs (OpenAlex + PubMed XML eFetch in bulk)
        pmids_for_oa = [
            _clean_pmid_str(_get_field(r, 'PMID')) for _, r in missing_doi_tasks
            if _clean_pmid_str(_get_field(r, 'PMID'))
        ]
        if pmids_for_oa:
            queried_oa_pmids.update(pmids_for_oa)
            try:
                fetch_openalex_batch_by_pmids(
                    pmids_for_oa, log_list=log_list, partial_results=oa_pmid_batch_results
                )
            except ApiQuotaExceededError as q_err:
                if not graceful_on_quota:
                    raise
                _record_oa_quota_warning("Phase 0 PMID Batch (OpenAlex)", q_err)

        # For any PMID not resolved to a DOI by OpenAlex, batch-query PubMed eFetch XML (100 PMIDs/call)
        pmids_for_pm_doi = []
        for _, row in missing_doi_tasks:
            clean_pm = _clean_pmid_str(_get_field(row, 'PMID'))
            if clean_pm:
                oa_w = oa_pmid_batch_results.get(clean_pm)
                if not (oa_w and extract_valid_doi(oa_w.get('doi'))):
                    pmids_for_pm_doi.append(clean_pm)

        if pmids_for_pm_doi:
            pm_batch_results.update(fetch_pubmed_batch(pmids_for_pm_doi))
        checked_pm_pmids = set(pmids_for_pm_doi)

        records_for_search = []
        for idx, row in missing_doi_tasks:
            clean_pm = _clean_pmid_str(_get_field(row, 'PMID'))
            found_via_pmid = False
            if clean_pm and clean_pm in oa_pmid_batch_results:
                work = oa_pmid_batch_results[clean_pm]
                work_doi = extract_valid_doi(work.get('doi'))
                if work_doi:
                    df.at[idx, 'DOI'] = work_doi
                    dois_to_fetch.append(work_doi)
                    prefetched_meta[work_doi] = work
                    t0_discovered += 1
                    doi_by_engine['PMID Batch'] += 1
                    found_via_pmid = True
                    if log_list is not None:
                        t_disp = str(_get_field(row, 'Title') or '')[:55]
                        log_list.append(f"[DOI Discovery - PMID] Row {idx}: Discovered DOI '{work_doi}' via PMID {clean_pm} for Title: '{t_disp}'")

            if not found_via_pmid and clean_pm and clean_pm in pm_batch_results:
                pm_doi = extract_valid_doi(pm_batch_results[clean_pm].get('doi'))
                if pm_doi:
                    df.at[idx, 'DOI'] = pm_doi
                    dois_to_fetch.append(pm_doi)
                    t0_discovered += 1
                    doi_by_engine['PMID Batch'] += 1
                    found_via_pmid = True
                    if log_list is not None:
                        t_disp = str(_get_field(row, 'Title') or '')[:55]
                        log_list.append(f"[DOI Discovery - PMID] Row {idx}: Discovered DOI '{pm_doi}' via PubMed eFetch PMID {clean_pm} for Title: '{t_disp}'")

            if not found_via_pmid:
                records_for_search.append({
                    'row_idx': idx,
                    'title': _get_field(row, 'Title'),
                    'author': _get_field(row, 'Author'),
                    'year': _get_field(row, 'Publication Year'),
                    'pmid': clean_pm,
                    'oa_pmid_checked': bool(clean_pm and clean_pm in oa_pmid_batch_results),
                    'pm_pmid_checked': bool(clean_pm and clean_pm in checked_pm_pmids),
                })

        if t0_discovered > 0:
            render_doi_tracker_line(discovered_p0=t0_discovered, current_phase=f"Phase 0: PMID Resolution (+{t0_discovered})")

        # Step 0B: Concurrent Multi-Engine Search for remaining title records
        if records_for_search:
            status_text.markdown(f"**Phase 0 (DOI Discovery Engine):** Concurrently querying Crossref, OpenAlex, PubMed, and Semantic Scholar for **{len(records_for_search):,} records**...")
            _p0_ui_step = max(1, min(25, len(records_for_search) // 20))
            
            def _on_search_progress(comp, tot, disc):
                if comp % _p0_ui_step == 0 or comp == tot:
                    render_doi_tracker_line(
                        discovered_p0=t0_discovered + disc, 
                        current_phase=f"Phase 0 Search: {comp}/{tot} records checked (+{t0_discovered + disc} discovered)"
                    )
                    status_text.markdown(
                        f"**Phase 0 (DOI Discovery Engine):** Checked **{comp:,}/{tot:,} records** | "
                        f"Discovered **{disc:,} new DOIs** across Crossref, OpenAlex, PubMed & Semantic Scholar..."
                    )
                if comp % 100 == 0 or comp == tot:
                    now_str = datetime.datetime.now().strftime("%H:%M:%S")
                    pct_p0 = (comp / tot) * 100
                    sys.__stdout__.write(f"[{now_str}] [Phase 0 DOI Search] {comp:,}/{tot:,} records ({pct_p0:.1f}%) | Discovered: +{disc:,} DOIs\n")
                    sys.__stdout__.flush()

            discovered_dois = {}
            oa_p0_quota_state = {}
            try:
                resolve_missing_dois_concurrent(
                    records_for_search, 
                    log_list=log_list, 
                    max_workers=8,
                    on_progress=_on_search_progress,
                    graceful_on_oa_quota=graceful_on_quota,
                    partial_results=discovered_dois,
                    oa_quota_state=oa_p0_quota_state,
                )
            except ApiQuotaExceededError as q_err:
                if not graceful_on_quota:
                    raise
                _record_oa_quota_warning("Phase 0 DOI Discovery (OpenAlex)", q_err)
            if oa_p0_quota_state.get("error"):
                _record_oa_quota_warning("Phase 0 DOI Discovery (OpenAlex)", Exception(oa_p0_quota_state["error"]))
            for row_idx, res in discovered_dois.items():
                found_doi = res.get('doi')
                if found_doi:
                    df.at[row_idx, 'DOI'] = found_doi
                    dois_to_fetch.append(found_doi)
                    if res.get('meta'):
                        prefetched_meta[found_doi] = res['meta']
                    t0_discovered += 1
                    eng_name = res.get('engine', 'Multi-Engine')
                    doi_by_engine[eng_name] += 1

        render_doi_tracker_line(discovered_p0=t0_discovered, current_phase="Phase 0 Complete")
        if t0_discovered > 0:
            st.toast(f"🎯 Discovered {t0_discovered} missing DOIs!", icon="🔍")
            if log_list is not None:
                log_list.append(
                    f"[Phase 0 Summary] Successfully discovered {t0_discovered}/{len(missing_doi_tasks)} missing DOIs "
                    f"({(t0_discovered/len(missing_doi_tasks)*100 if missing_doi_tasks else 0):.1f}% success). "
                    f"Breakdown by Engine: {dict(doi_by_engine)}"
                )
                log_list.append(
                    f"[DOI Tracking] Total DOIs identified up to now: {initial_doi_count + t0_discovered:,} / {total_records:,} records "
                    f"({((initial_doi_count + t0_discovered)/total_records*100):.1f}% coverage) (+{t0_discovered:,} newly discovered)."
                )
    dur_p0 = time.perf_counter() - _t_p0_start

    # Deduplicate clean DOIs
    dois_to_fetch = list(dict.fromkeys([
        str(d).replace("https://doi.org/", "").replace("doi:", "").lower().strip()
        for d in dois_to_fetch if d and str(d).strip()
    ]))
    t1_queried = len(dois_to_fetch)

    # TIER 1: OpenAlex Batch API (The bulk)
    # Reset exhausted/cooldown flags before Tier 1: Phase 0 ?search= calls cost $0.001 (10x more than filter=doi: at $0.0001),
    # so keys that hit $0.001 budget on Phase 0 search can still have sufficient balance for all Tier 1 batch filter calls.
    _oa_key_pool.reset_exhausted()
    _pool_cnt = len(_oa_key_pool._active_key_list())
    _pool_label = f"{_pool_cnt}-Key Pool" if _pool_cnt else "Keyless Mode"
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    sys.__stdout__.write(f"[{now_str}] [Tier 1] Querying OpenAlex Batch API for {t1_queried:,} DOIs in batches of 50 ({_pool_label})...\n")
    sys.__stdout__.flush()
    status_text.markdown(f"**Tier 1:** Querying OpenAlex Batch API for **{t1_queried:,} DOIs** (including {t0_discovered} newly discovered) in batches of 50...")
    _t_t1_batch_start = time.perf_counter()
    oa_batch_results = {}
    try:
        fetch_openalex_batch(dois_to_fetch, log_list=log_list, partial_results=oa_batch_results)
    except ApiQuotaExceededError as q_err:
        if not graceful_on_quota:
            raise
        _record_oa_quota_warning("Tier 1 Batch (OpenAlex)", q_err)
    dur_t1_batch = time.perf_counter() - _t_t1_batch_start
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    sys.__stdout__.write(f"[{now_str}] [Tier 1 Complete] Retrieved metadata for {len(oa_batch_results):,}/{t1_queried:,} DOIs in {dur_t1_batch:.1f}s.\n")
    sys.__stdout__.flush()
    status_text.markdown(f"**Tier 1 Complete:** Fetched metadata for **{len(oa_batch_results):,} / {t1_queried:,} DOIs**. Now processing fallbacks (Tiers 2-5)...")

    # Pre-fetch candidate PMIDs for OpenAlex lookup when DOI is missing (Identifier-first resolution, deduplicated against Step 0A)
    _t_t15_batch_start = time.perf_counter()
    extra_pmids_for_oa = [
        _clean_pmid_str(_get_field(df.loc[idx], 'PMID'))
        for idx, _ in tasks
        if not _get_field(df.loc[idx], 'DOI')
        and _clean_pmid_str(_get_field(df.loc[idx], 'PMID'))
        and _clean_pmid_str(_get_field(df.loc[idx], 'PMID')) not in queried_oa_pmids
    ]
    if extra_pmids_for_oa:
        try:
            fetch_openalex_batch_by_pmids(
                extra_pmids_for_oa, log_list=log_list, partial_results=oa_pmid_batch_results
            )
        except ApiQuotaExceededError as q_err:
            if not graceful_on_quota:
                raise
            _record_oa_quota_warning("Tier 1.5 PMID Batch (OpenAlex)", q_err)
    dur_t15_batch = time.perf_counter() - _t_t15_batch_start

    # Pre-fetch OpenAlex Author Entities (batches of 50) & ORCIDs (concurrently) for initialed authors before the loop
    _t_auth_pref_start = time.perf_counter()
    try:
        all_oa_works = list(oa_batch_results.values()) + list(oa_pmid_batch_results.values()) + [
            w for w in prefetched_meta.values() if isinstance(w, dict) and 'authorships' in w
        ]
        if all_oa_works:
            prefetch_authors_and_orcids_for_works(all_oa_works, max_orcid_workers=8)
    except ApiQuotaExceededError as q_err:
        if not graceful_on_quota:
            raise
        _record_oa_quota_warning("Author Prefetch (OpenAlex)", q_err)
    except Exception:
        pass
    dur_t1_batch += (time.perf_counter() - _t_auth_pref_start)

    # TIER 2 PRE-FETCH: Concurrent Crossref resolution for DOIs missing in OpenAlex or needing any of the 15 Tier-2 fields
    cr_candidate_dois = []
    _cr_target_set = set(fields_to_enrich)
    for idx, _task_row in tasks:
        r_row = df.loc[idx]
        r_doi = _get_field(r_row, 'DOI')
        if not r_doi:
            continue
        c_doi = str(r_doi).replace("https://doi.org/", "").replace("doi:", "").lower().strip()
        oa_w = oa_batch_results.get(c_doi)
        if not oa_w and c_doi in prefetched_meta:
            pref = prefetched_meta[c_doi]
            if isinstance(pref, dict) and ('authorships' in pref or 'abstract_inverted_index' in pref):
                oa_w = pref
        if not oa_w:
            cr_candidate_dois.append(c_doi)
        else:
            def _needs_t2_field(f_name: str, oa_has_val: bool) -> bool:
                if f_name not in _cr_target_set:
                    return False
                if _get_field(r_row, f_name) is not None and not is_ultimate:
                    return False
                return not oa_has_val

            auths = oa_w.get('authorships') or []
            has_aff = any((inst or {}).get('display_name') for a in auths if isinstance(a, dict) for inst in (a.get('institutions') or []) if isinstance(inst, dict))
            has_cnt = any((inst or {}).get('country_code') for a in auths if isinstance(a, dict) for inst in (a.get('institutions') or []) if isinstance(inst, dict))
            has_fnd = any(g.get('funder_display_name') for g in (oa_w.get('grants') or []) if isinstance(g, dict))
            has_kw = any(k.get('display_name') for k in (oa_w.get('keywords') or []) if isinstance(k, dict))
            prim_loc = oa_w.get('primary_location') or {}
            prim_src = (prim_loc.get('source') if isinstance(prim_loc, dict) else None) or {}
            has_jnl = bool(prim_src.get('display_name') if isinstance(prim_src, dict) else False)
            has_issn = bool((prim_src.get('issn_l') or prim_src.get('issn')) if isinstance(prim_src, dict) else False)
            biblio = oa_w.get('biblio') or {}
            if not isinstance(biblio, dict):
                biblio = {}

            needs_more = (
                _needs_t2_field('Publisher', bool(extract_openalex_publisher(oa_w)))
                or _needs_t2_field('Publication Year', bool(oa_w.get('publication_year')))
                or _needs_t2_field('Journal', has_jnl)
                or _needs_t2_field('Abstract', bool(oa_w.get('abstract_inverted_index')))
                or _needs_t2_field('Author', bool(auths))
                or _needs_t2_field('Document Type', bool(oa_w.get('type')))
                or _needs_t2_field('Language', bool(oa_w.get('language')))
                or _needs_t2_field('Funding', has_fnd)
                or _needs_t2_field('Open Access', (oa_w.get('open_access') or {}).get('is_oa') is not None)
                or _needs_t2_field('Article References', bool(oa_w.get('referenced_works')))
                or _needs_t2_field('Times Cited', oa_w.get('cited_by_count') is not None)
                or _needs_t2_field('Affiliations', has_aff)
                or _needs_t2_field('Country', has_cnt)
                or _needs_t2_field('Keywords', has_kw)
                or _needs_t2_field('Volume', bool(biblio.get('volume')))
                or _needs_t2_field('Issue', bool(biblio.get('issue')))
                or _needs_t2_field('Pages', bool(biblio.get('first_page') or biblio.get('last_page')))
                or _needs_t2_field('ISSN', has_issn)
            )
            if needs_more:
                cr_candidate_dois.append(c_doi)

    cr_candidate_dois = list(dict.fromkeys(cr_candidate_dois))
    cr_attempted_dois = set(cr_candidate_dois)
    _t_t2_batch_start = time.perf_counter()
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    if cr_candidate_dois:
        sys.__stdout__.write(f"[{now_str}] [Tier 2] Concurrently querying Crossref for {len(cr_candidate_dois):,} candidate DOIs in batch chunks of 40 (ThreadPoolExecutor max_workers=6)...\n")
        sys.__stdout__.flush()
        status_text.markdown(f"**Tier 2:** Concurrently querying Crossref for **{len(cr_candidate_dois):,} candidate DOIs**...")
        
        def _on_cr_progress(comp, tot, succ):
            now_c = datetime.datetime.now().strftime("%H:%M:%S")
            sys.__stdout__.write(f"[{now_c}] [Tier 2 Crossref] {comp:,}/{tot:,} DOIs checked ({comp/tot*100:.1f}%) | Retrieved: {succ:,}\n")
            sys.__stdout__.flush()

        cr_batch_results = fetch_crossref_batch_concurrent(cr_candidate_dois, log_list=log_list, max_workers=6, on_progress=_on_cr_progress)
    else:
        cr_batch_results = {}
    dur_t2_batch = time.perf_counter() - _t_t2_batch_start
    if cr_candidate_dois:
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        sys.__stdout__.write(f"[{now_str}] [Tier 2 Complete] Retrieved Crossref metadata for {len(cr_batch_results):,}/{len(cr_candidate_dois):,} DOIs in {dur_t2_batch:.1f}s.\n")
        sys.__stdout__.flush()
        status_text.markdown(f"**Tier 2 Complete:** Fetched Crossref metadata for **{len(cr_batch_results):,} / {len(cr_candidate_dois):,} DOIs** in {dur_t2_batch:.1f}s.")

    # Pre-fetch candidate PMIDs for Tier 3 in fast polite batches (only for records still missing Abstract or Concepts after Tier 1/1.5/2)
    pmids_to_fetch = []
    _want_abs = 'Abstract' in _cr_target_set
    _want_conc = 'Concepts' in _cr_target_set
    for idx, _r_task in tasks:
        r_row = df.loc[idx]
        cp = _clean_pmid_str(_get_field(r_row, 'PMID'))
        if not cp or cp in pm_batch_results:
            continue
        r_doi = _get_field(r_row, 'DOI')
        c_doi = str(r_doi).replace("https://doi.org/", "").replace("doi:", "").lower().strip() if r_doi else ""
        oa_w = (oa_batch_results.get(c_doi) if c_doi else None) or oa_pmid_batch_results.get(cp)
        if not oa_w and c_doi and c_doi in prefetched_meta:
            pref = prefetched_meta[c_doi]
            if isinstance(pref, dict) and ('authorships' in pref or 'abstract_inverted_index' in pref):
                oa_w = pref
        cr_w = cr_batch_results.get(c_doi) if c_doi else None

        has_abs_already = (
            (_get_field(r_row, 'Abstract') is not None and not is_ultimate)
            or bool(oa_w and (oa_w.get('abstract_inverted_index') or oa_w.get('abstract')))
            or bool(cr_w and cr_w.get('abstract'))
        )
        has_conc_already = (
            (_get_field(r_row, 'Concepts') is not None and not is_ultimate)
            or bool(oa_w and oa_w.get('concepts'))
        )
        if (_want_abs and not has_abs_already) or (_want_conc and not has_conc_already):
            pmids_to_fetch.append(cp)

    pmids_to_fetch = list(dict.fromkeys(pmids_to_fetch))
    pm_attempted_pmids = set(pm_batch_results.keys()) | set(pmids_to_fetch)

    _t_t3_batch_start = time.perf_counter()
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    if pmids_to_fetch:
        sys.__stdout__.write(f"[{now_str}] [Tier 3] Querying PubMed eFetch for {len(pmids_to_fetch):,} PMIDs in batches of 100...\n")
        sys.__stdout__.flush()
        pm_batch_results.update(fetch_pubmed_batch(pmids_to_fetch))
    dur_t3_batch = time.perf_counter() - _t_t3_batch_start
    if pmids_to_fetch:
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        sys.__stdout__.write(f"[{now_str}] [Tier 3 Complete] Retrieved PubMed records for {len(pm_batch_results):,}/{len(pm_attempted_pmids):,} PMIDs in {dur_t3_batch:.1f}s.\n")
        sys.__stdout__.flush()

    # Tier 4 Pre-fetch: Batch query Semantic Scholar for records that still need Abstract (or still have initialed authors after Tier 1/2 in ultimate mode)
    s2_candidate_dois = []
    for idx, _task_row in tasks:
        r_row = df.loc[idx]
        r_doi = _get_field(r_row, 'DOI')
        if not r_doi:
            continue
        c_doi = str(r_doi).replace("https://doi.org/", "").replace("doi:", "").lower().strip()
        pm_clean = _clean_pmid_str(_get_field(r_row, 'PMID'))
        
        oa_w = oa_batch_results.get(c_doi) or (oa_pmid_batch_results.get(pm_clean) if pm_clean else None)
        if not oa_w and c_doi in prefetched_meta:
            pref = prefetched_meta[c_doi]
            if isinstance(pref, dict) and ('authorships' in pref or 'abstract_inverted_index' in pref):
                oa_w = pref
        cr_w = cr_batch_results.get(c_doi)

        has_oa_abs = bool(oa_w and (oa_w.get('abstract_inverted_index') or oa_w.get('abstract')))
        has_cr_abs = bool(cr_w and cr_w.get('abstract'))
        has_pm_abs = bool(pm_clean and pm_clean in pm_batch_results and pm_batch_results[pm_clean].get('abstract'))
                
        needs_abs = _want_abs and (_get_field(r_row, 'Abstract') is None or is_ultimate) and not has_oa_abs and not has_cr_abs and not has_pm_abs
        needs_aer = False
        if is_ultimate:
            raw_auth_str = str(_get_field(r_row, 'Author') or '').strip()
            if raw_auth_str and author_has_initials(raw_auth_str):
                oa_auths = (oa_w.get('authorships') if isinstance(oa_w, dict) else None) or []
                cr_auths = (cr_w.get('author') if isinstance(cr_w, dict) else None) or []
                if oa_auths or cr_auths:
                    resolved_preview, _ = disambiguate_paper_authors(
                        split_authors_string(raw_auth_str),
                        oa_authorships=oa_auths,
                        cr_authors=cr_auths,
                    )
                    preview_str = "; ".join(a['full_name'] for a in resolved_preview)
                    needs_aer = author_has_initials(preview_str)
                else:
                    needs_aer = True
        
        if needs_abs or needs_aer:
            s2_candidate_dois.append(c_doi)
    s2_candidate_dois = list(dict.fromkeys(s2_candidate_dois))

    _t_t4_batch_start = time.perf_counter()
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    if s2_candidate_dois:
        sys.__stdout__.write(f"[{now_str}] [Tier 4] Querying Semantic Scholar Batch for {len(s2_candidate_dois):,} candidate DOIs in batches of 500...\n")
        sys.__stdout__.flush()
    s2_attempted_dois = set(s2_candidate_dois)
    ss_batch_results = fetch_semanticscholar_batch(s2_candidate_dois, log_list=log_list) if s2_candidate_dois else {}
    dur_t4_batch = time.perf_counter() - _t_t4_batch_start
    if s2_candidate_dois:
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        sys.__stdout__.write(f"[{now_str}] [Tier 4 Complete] Retrieved Semantic Scholar records for {len(ss_batch_results):,}/{len(s2_candidate_dois):,} DOIs in {dur_t4_batch:.1f}s.\n")
        sys.__stdout__.flush()

    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    sys.__stdout__.write(f"[{now_str}] [Per-Record Processing] Commencing sequential enrichment loop for {tasks_count:,} records...\n")
    sys.__stdout__.flush()
    _last_console_print = time.time()
    _last_10min_heartbeat = time.time()
    _ui_step = max(1, min(50, tasks_count // 50))
    
    completed = 0
    records_audit_trail = []
    for idx, _task_row in tasks:
        # Use latest record state from df (contains Phase 0 discovered DOI)
        row = df.loc[idx]
        doi = _get_field(row, 'DOI')
        title = _get_field(row, 'Title')
        clean_pm = _clean_pmid_str(_get_field(row, 'PMID'))
        has_doi = doi is not None and str(doi).strip() != ''
        clean_doi = str(doi).replace("https://doi.org/", "").lower().strip() if has_doi else ""
        
        all_updates = {}
        missed = []
        
        rec_audit = {
            'row': idx,
            'source_file': str(_get_field(row, 'Source File') or 'Unknown File'),
            'title': str(title) if title else 'Untitled Record',
            'doi': clean_doi if clean_doi else None,
            'doi_url': f"https://doi.org/{clean_doi}" if clean_doi else None,
            'pmid': clean_pm if clean_pm else None,
            'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{clean_pm}/" if clean_pm else None,
            'openalex_id': None,
            'openalex_url': None,
            'openalex_api': None,
            'crossref_id': clean_doi if (has_doi or clean_doi) else None,
            'crossref_api': f"https://api.crossref.org/works/{clean_doi}" if (has_doi or clean_doi) else None,
            'semanticscholar_id': None,
            'tier_actions': [],
            'field_values_assigned': {},
            'cr_dates_info': None,
            'failed_columns': []
        }
        
        needs_update = lambda f: f in fields_to_enrich and (_get_field(row, f) is None or is_ultimate) and f not in all_updates
        
        # Tier 1 Apply (by DOI)
        _t_t1_rec_start = time.perf_counter()
        oa_data = oa_batch_results.get(clean_doi)
        if not oa_data and clean_doi in prefetched_meta:
            pref = prefetched_meta[clean_doi]
            if isinstance(pref, dict) and ('authorships' in pref or 'abstract_inverted_index' in pref):
                oa_data = pref

        if oa_data:
            up_t1 = {}
            apply_openalex_data(oa_data, row, fields_to_enrich, up_t1, missed, is_ultimate=is_ultimate)
            if up_t1.get('enriched'):
                t1_resolved += 1
                fields_p = []
                for k, v in up_t1.items():
                    if k != 'enriched':
                        t1_fields_cnt[k] += 1
                        all_updates[k] = v
                        fields_p.append(k)
                        rec_audit['field_values_assigned'][k] = (v, "Tier 1 OpenAlex")
                
                oa_id_val = up_t1.get('OpenAlex ID') or oa_data.get('id')
                if oa_id_val:
                    clean_oa = str(oa_id_val).replace("https://openalex.org/", "").replace("works/", "").strip()
                    rec_audit['openalex_id'] = clean_oa
                    rec_audit['openalex_url'] = f"https://openalex.org/works/{clean_oa}"
                    rec_audit['openalex_api'] = f"https://api.openalex.org/works/{clean_oa}"

                oa_disp = rec_audit['openalex_id'] or 'Found'
                oa_url_disp = rec_audit['openalex_url'] or ''
                tier1_msg = f"Tier 1 (OpenAlex): Matched Work {oa_disp} (Web Link: {oa_url_disp}). Populated {len(fields_p)} field(s): {', '.join(fields_p)}"
                rec_audit['tier_actions'].append(tier1_msg)
                if fields_p and log_list is not None:
                    log_list.append(f"[Tier 1 OpenAlex] Row {idx} ({clean_doi}): Work {oa_disp} ({oa_url_disp}) → Populated {len(fields_p)} field(s) ({', '.join(fields_p)})")

        # Tier 1.5: If record has NO DOI, but HAS a valid PMID: query OpenAlex by PMID directly!
        if not has_doi and clean_pm:
            oa_pm_data = oa_pmid_batch_results.get(clean_pm)
            if oa_pm_data:
                up_pm = {}
                apply_openalex_data(oa_pm_data, row, fields_to_enrich, up_pm, missed, is_ultimate=is_ultimate)
                if up_pm.get('enriched'):
                    t1_resolved += 1
                    fields_p = []
                    for k, v in up_pm.items():
                        if k != 'enriched':
                            t1_fields_cnt[k] += 1
                            all_updates[k] = v
                            fields_p.append(k)
                            rec_audit['field_values_assigned'][k] = (v, "Tier 1.5 OpenAlex PMID")
                    if 'DOI' in up_pm:
                        clean_doi = str(up_pm['DOI']).replace("https://doi.org/", "").lower().strip()
                        has_doi = True
                        t15_dois_discovered += 1
                        doi_by_engine['Tier 1.5 PMID'] += 1
                        rec_audit['doi'] = clean_doi
                        rec_audit['doi_url'] = f"https://doi.org/{clean_doi}"
                        rec_audit['crossref_id'] = clean_doi
                        rec_audit['crossref_api'] = f"https://api.crossref.org/works/{clean_doi}"
                    
                    oa_id_val = up_pm.get('OpenAlex ID') or oa_pm_data.get('id')
                    if oa_id_val:
                        clean_oa = str(oa_id_val).replace("https://openalex.org/", "").replace("works/", "").strip()
                        rec_audit['openalex_id'] = clean_oa
                        rec_audit['openalex_url'] = f"https://openalex.org/works/{clean_oa}"
                        rec_audit['openalex_api'] = f"https://api.openalex.org/works/{clean_oa}"
                    
                    oa_disp = rec_audit['openalex_id'] or 'Found'
                    oa_url_disp = rec_audit['openalex_url'] or ''
                    tier15_msg = f"Tier 1.5 (OpenAlex via PMID {clean_pm}): Matched Work {oa_disp} ({oa_url_disp}). Populated {len(fields_p)} field(s): {', '.join(fields_p)}"
                    rec_audit['tier_actions'].append(tier15_msg)
                    if fields_p and log_list is not None:
                        log_list.append(f"[Tier 1.5 PMID Match] Row {idx} (PMID {clean_pm}): Work {oa_disp} ({oa_url_disp}) → Populated {len(fields_p)} field(s) ({', '.join(fields_p)})")
            
        dur_t1_loop += (time.perf_counter() - _t_t1_rec_start)

        # Tier 2: Crossref (if unresolved DOI, missing OpenAlex data, or any missing metadata field)
        _t_t2_rec_start = time.perf_counter()
        needs_cr = (
            not oa_data 
            or needs_update('Publisher') 
            or needs_update('Publication Year') 
            or needs_update('Journal') 
            or needs_update('Abstract') 
            or needs_update('Author')
            or needs_update('Document Type')
            or needs_update('Language')
            or needs_update('Funding')
            or needs_update('Open Access')
            or needs_update('Article References')
            or needs_update('Times Cited')
            or needs_update('Affiliations')
            or needs_update('Country')
            or needs_update('Keywords')
            or needs_update('Volume')
            or needs_update('Issue')
            or needs_update('Pages')
            or needs_update('ISSN')
        )
        if has_doi and needs_cr:
            t2_passed += 1
            cr_data = None
            if clean_doi in prefetched_meta:
                pref = prefetched_meta[clean_doi]
                if isinstance(pref, dict) and ('author' in pref or 'container-title' in pref):
                    cr_data = pref
            if not cr_data:
                cr_data = cr_batch_results.get(clean_doi)
            if not cr_data and clean_doi not in cr_attempted_dois:
                cr_data = fetch_crossref_by_doi(doi or clean_doi, log_list=log_list)
            if cr_data:
                up_t2 = {}
                cr_log_ctx = {}
                apply_crossref_data(cr_data, row, fields_to_enrich, up_t2, missed, existing_updates=all_updates, log_context=cr_log_ctx)
                
                cr_dates_found = cr_log_ctx.get('crossref_dates', {})
                cr_dates_str = ", ".join(f"{k}={v}" for k, v in cr_dates_found.items()) if cr_dates_found else "None"
                cr_reason = cr_log_ctx.get('crossref_year_reason') or "Standard date extraction"
                rec_audit['cr_dates_info'] = f"Dates found: [{cr_dates_str}]. Date Resolution: {cr_reason}"
                
                if up_t2:
                    t2_resolved += 1
                    for k, v in up_t2.items():
                        t2_fields_cnt[k] += 1
                        all_updates[k] = v
                        rec_audit['field_values_assigned'][k] = (v, "Tier 2 Crossref")
                        
                tier2_msg = (
                    f"Tier 2 (Crossref): API endpoint https://api.crossref.org/works/{clean_doi} "
                    f"| Dates: [{cr_dates_str}] | Date Resolution: {cr_reason} "
                    f"| Populated {len(up_t2)} field(s): {', '.join(up_t2.keys()) if up_t2 else 'None (preserved earlier tier values)'}"
                )
                rec_audit['tier_actions'].append(tier2_msg)
                if log_list is not None:
                    log_list.append(
                        f"[Tier 2 Crossref] Row {idx} ({clean_doi}): API https://api.crossref.org/works/{clean_doi} "
                        f"| Dates: [{cr_dates_str}] → {len(up_t2)} field(s) populated ({', '.join(up_t2.keys()) if up_t2 else 'preserved earlier values'})"
                    )
                
        dur_t2_loop += (time.perf_counter() - _t_t2_rec_start)

        # Tier 3: PubMed (Only if PMID exists)
        _t_t3_rec_start = time.perf_counter()
        if clean_pm:
            if needs_update('Abstract') or needs_update('Concepts'):
                t3_passed += 1
                pm_data = pm_batch_results.get(clean_pm)
                if not pm_data and clean_pm not in pm_attempted_pmids:
                    pm_data = fetch_pubmed_by_pmid(clean_pm)
                if pm_data:
                    up_t3 = {}
                    apply_pubmed_data(pm_data, row, fields_to_enrich, up_t3, missed, existing_updates=all_updates)
                    if up_t3:
                        t3_resolved += 1
                        for k, v in up_t3.items():
                            t3_fields_cnt[k] += 1
                            all_updates[k] = v
                            rec_audit['field_values_assigned'][k] = (v, "Tier 3 PubMed")
                    tier3_msg = (
                        f"Tier 3 (PubMed): PMID {clean_pm} (https://pubmed.ncbi.nlm.nih.gov/{clean_pm}/) "
                        f"| Populated {len(up_t3)} field(s): {', '.join(up_t3.keys()) if up_t3 else 'None'}"
                    )
                    rec_audit['tier_actions'].append(tier3_msg)
                    if log_list is not None and up_t3:
                        log_list.append(f"[Tier 3 PubMed] Row {idx} (PMID {clean_pm}): Populated {len(up_t3)} field(s) ({', '.join(up_t3.keys())})")
                    
        dur_t3_loop += (time.perf_counter() - _t_t3_rec_start)

        # Tier 4: Semantic Scholar (if still missing Abstract OR if author still has initials in ultimate mode)
        _t_t4_rec_start = time.perf_counter()
        curr_auth = all_updates.get('Author') or _get_field(row, 'Author')
        needs_author_aer = is_ultimate and bool(curr_auth and pd.notna(curr_auth) and author_has_initials(str(curr_auth)))
        if has_doi and (needs_update('Abstract') or needs_author_aer):
            t4_passed += 1
            ss_data = ss_batch_results.get(clean_doi)
            if not ss_data and clean_doi not in s2_attempted_dois:
                ss_data = fetch_semanticscholar_by_doi(doi or clean_doi, log_list=log_list)
            if ss_data:
                up_t4 = {}
                apply_semanticscholar_data(ss_data, row, fields_to_enrich, up_t4, missed, existing_updates=all_updates)
                if up_t4:
                    t4_resolved += 1
                    for k, v in up_t4.items():
                        t4_fields_cnt[k] += 1
                        all_updates[k] = v
                        rec_audit['field_values_assigned'][k] = (v, "Tier 4 Semantic Scholar")
                ss_id = ss_data.get('paperId') or ''
                ss_url = f"https://www.semanticscholar.org/paper/{ss_id}" if ss_id else "N/A"
                rec_audit['semanticscholar_id'] = ss_id
                tier4_msg = (
                    f"Tier 4 (Semantic Scholar): Paper ID {ss_id} ({ss_url}) "
                    f"| Populated {len(up_t4)} field(s): {', '.join(up_t4.keys()) if up_t4 else 'None'}"
                )
                rec_audit['tier_actions'].append(tier4_msg)
                if log_list is not None and up_t4:
                    log_list.append(f"[Tier 4 Semantic Scholar] Row {idx} ({clean_doi}): Populated {len(up_t4)} field(s) ({', '.join(up_t4.keys())})")
                
        dur_t4_loop += (time.perf_counter() - _t_t4_rec_start)

        # Tier 5: Residual Title Fallback (ONLY if STILL no DOI, no OpenAlex PMID match, and NOT already searched in Phase 0)
        _t_t5_rec_start = time.perf_counter()
        has_matched_pmid = bool(clean_pm and clean_pm in oa_pmid_batch_results)
        # Avoid burning API quota on duplicate title search if Phase 0 already queried this exact record (O(1) set lookup)
        already_searched_in_p0 = idx in missing_doi_idx_set
        if not has_doi and not has_matched_pmid and title and not already_searched_in_p0 and not oa_exhausted_in_run:
            t5_passed += 1
            author_val = _get_field(row, 'Author')
            year_val = _get_field(row, 'Publication Year')
            oa_title_data = None
            try:
                oa_title_data = fetch_openalex_data_by_title(title, author=author_val, year=year_val)
            except ApiQuotaExceededError as q_err:
                if not graceful_on_quota:
                    raise
                _record_oa_quota_warning("Tier 5 Title Search (OpenAlex)", q_err)
            if oa_title_data:
                up_t5 = {}
                apply_openalex_data(oa_title_data, row, fields_to_enrich, up_t5, missed, is_ultimate=is_ultimate)
                if up_t5.get('enriched'):
                    t5_resolved += 1
                    fields_p = []
                    for k, v in up_t5.items():
                        if k != 'enriched':
                            t5_fields_cnt[k] += 1
                            all_updates[k] = v
                            fields_p.append(k)
                            rec_audit['field_values_assigned'][k] = (v, "Tier 5 OpenAlex Title Search")
                    if 'DOI' in up_t5:
                        clean_doi = str(up_t5['DOI']).replace("https://doi.org/", "").lower().strip()
                        t15_dois_discovered += 1
                        doi_by_engine['Tier 5 Title'] += 1
                        rec_audit['doi'] = clean_doi
                        rec_audit['doi_url'] = f"https://doi.org/{clean_doi}"
                        rec_audit['crossref_id'] = clean_doi
                        rec_audit['crossref_api'] = f"https://api.crossref.org/works/{clean_doi}"
                    
                    oa_id_val = up_t5.get('OpenAlex ID') or oa_title_data.get('id')
                    if oa_id_val:
                        clean_oa = str(oa_id_val).replace("https://openalex.org/", "").replace("works/", "").strip()
                        rec_audit['openalex_id'] = clean_oa
                        rec_audit['openalex_url'] = f"https://openalex.org/works/{clean_oa}"
                        rec_audit['openalex_api'] = f"https://api.openalex.org/works/{clean_oa}"
                    
                    oa_disp = rec_audit['openalex_id'] or 'Found'
                    oa_url_disp = rec_audit['openalex_url'] or ''
                    tier5_msg = f"Tier 5 (OpenAlex Title Search): Matched Work {oa_disp} ({oa_url_disp}). Populated {len(fields_p)} field(s): {', '.join(fields_p)}"
                    rec_audit['tier_actions'].append(tier5_msg)
                    if fields_p and log_list is not None:
                        log_list.append(f"[Tier 5 Title Match] Row {idx}: Work {oa_disp} ({oa_url_disp}) → Populated {len(fields_p)} field(s) ({', '.join(fields_p)}) for Title '{str(title)[:55]}'")
                
        dur_t5_loop += (time.perf_counter() - _t_t5_rec_start)

        # Apply all updates to dataframe
        if all_updates:
            for col, val in all_updates.items():
                if col != 'enriched':
                    if col not in df.columns:
                        df[col] = pd.Series(pd.NA, index=df.index, dtype=object)
                    elif df[col].dtype != 'object' and (isinstance(val, bool) or not isinstance(val, (int, float, np.number))):
                        df[col] = df[col].astype(object)
                    df.at[idx, col] = val
                    
        # Column-level failure audit for this record (in-memory check avoiding 25x df.loc[idx] Series slices per row)
        still_missing = []
        for f in fields_to_enrich:
            val_check = _get_field(all_updates, f) if f in all_updates else _get_field(row, f)
            if val_check is None:
                still_missing.append(f)
                
        rec_audit['failed_columns'] = still_missing
        records_audit_trail.append(rec_audit)

        if still_missing:
            failed_records_audit.append({
                "row": idx,
                "title": str(title)[:55] if title else 'Untitled Record',
                "doi": str(doi) if doi else 'No DOI',
                "source_file": str(_get_field(row, 'Source File') or 'Unknown File'),
                "enriched_count": len([k for k in all_updates if k != 'enriched']),
                "failed_columns": still_missing
            })

        completed += 1
        pct = completed / tasks_count

        # Real-time console progress update (every 500 records or 3 minutes) & 10-minute heartbeat
        now_time = time.time()
        should_print_progress = (completed % 500 == 0) or (completed == tasks_count) or (now_time - _last_console_print >= 180)
        if should_print_progress:
            _last_console_print = now_time
            now_str = datetime.datetime.now().strftime("%H:%M:%S")
            elapsed_sec = time.time() - start_time
            cur_tp = completed / max(0.001, elapsed_sec)
            cur_dois = initial_doi_count + t0_discovered + t15_dois_discovered
            elapsed_fmt = format_duration(elapsed_sec)
            est_remaining_sec = max(0.0, (tasks_count - completed) / max(0.1, cur_tp))
            est_remaining_fmt = format_duration(est_remaining_sec)
            
            sys.__stdout__.write(
                f"[{now_str}] [Progress] {completed:,} / {tasks_count:,} records ({pct*100:.1f}%) "
                f"| Elapsed: {elapsed_fmt} (ETA: ~{est_remaining_fmt}) "
                f"| Speed: {cur_tp:.2f} rec/s ({cur_tp*3600:,.0f} rec/h) "
                f"| DOIs: {cur_dois:,} | Enriched: {t1_resolved + t2_resolved + t3_resolved + t4_resolved:,}\n"
            )
            sys.__stdout__.flush()

        # 10-Minute Prominent Heartbeat Banner
        if now_time - _last_10min_heartbeat >= 600:
            _last_10min_heartbeat = now_time
            now_str = datetime.datetime.now().strftime("%H:%M:%S")
            elapsed_sec = time.time() - start_time
            cur_tp = completed / max(0.001, elapsed_sec)
            elapsed_fmt = format_duration(elapsed_sec)
            est_remaining_fmt = format_duration(max(0.0, (tasks_count - completed) / max(0.1, cur_tp)))
            sys.__stdout__.write(
                f"\n{'='*88}\n"
                f"[{now_str}] *** 10-MINUTE HEARTBEAT: HARNESS IS ACTIVELY PROCESSING ***\n"
                f"    Records Processed  : {completed:,} / {tasks_count:,} ({pct*100:.1f}% Complete)\n"
                f"    Elapsed Wall Time  : {elapsed_fmt} (Current Clock Time: {now_str})\n"
                f"    Processing Speed   : {cur_tp:.2f} rec/s ({cur_tp*3600:,.0f} rec/h)\n"
                f"    Estimated Time Left: ~{est_remaining_fmt}\n"
                f"    Status             : Active HTTP queries (Dual-Key Pool, Crossref, PubMed)\n"
                f"{'='*88}\n\n"
            )
            sys.__stdout__.flush()
        
        if completed % _ui_step == 0 or completed == tasks_count:
            progress_bar.progress(pct)
            current_dois_now = initial_doi_count + t0_discovered + t15_dois_discovered
            render_doi_tracker_line(
                discovered_p0=t0_discovered, 
                discovered_fallback=t15_dois_discovered, 
                current_phase=f"Enrichment Loop: {completed:,}/{tasks_count:,} records ({pct:.0%})"
            )
            status_text.markdown(
                f"**Progress: {completed:,}/{tasks_count:,} ({pct:.0%})** | "
                f"**DOIs Found Up to Now: {current_dois_now:,}** | "
                f"T1 (OA Batch): **{t1_resolved:,}** | "
                f"T2 (Crossref): **{t2_resolved:,}/{t2_passed:,}** | "
                f"T3 (PubMed): **{t3_resolved:,}/{t3_passed:,}** | "
                f"T4 (Semantic): **{t4_resolved:,}/{t4_passed:,}** | "
                f"T5 (Title): **{t5_resolved:,}/{t5_passed:,}**"
            )

    try:
        flush_author_caches()
    except Exception:
        pass

    # Post-enrichment Heuristics & Deduplication Timing
    _t_post_start = time.perf_counter()

    # Post-enrichment Heuristic: Deduce Affiliations from Address if missing
    aff_deduced_count = 0
    if 'Affiliations' in df.columns and 'Address' in df.columns:
        if df['Affiliations'].dtype != 'object':
            df['Affiliations'] = df['Affiliations'].astype(object)
        aff_m = df['Affiliations'].isna() | (df['Affiliations'].astype(str).str.strip() == '')
        addr_v = df['Address'].notna() & (df['Address'].astype(str).str.strip() != '')
        mask_aff = aff_m & addr_v
        aff_deduced_count = int(mask_aff.sum())
        if mask_aff.any():
            df.loc[mask_aff, 'Affiliations'] = df.loc[mask_aff, 'Address']
            if log_list is not None:
                log_list.append(f"[Heuristic] Deduced Affiliations from Address for {aff_deduced_count:,} records.")

    # Post-enrichment Heuristic: Deduce Country strictly from author Address / Affiliations (excluding conference Location)
    cnt_deduced_count = 0
    if 'Country' in df.columns:
        if df['Country'].dtype != 'object':
            df['Country'] = df['Country'].astype(object)
        from core.ingestion import extract_country_from_text
        cnt_missing = df['Country'].isna() | (df['Country'].astype(str).str.strip() == '')
        for idx in df[cnt_missing].index:
            for col_c in ['Address', 'Affiliations']:
                if col_c in df.columns and pd.notna(df.at[idx, col_c]):
                    deduced_c = extract_country_from_text(str(df.at[idx, col_c]))
                    if deduced_c:
                        df.at[idx, 'Country'] = deduced_c
                        cnt_deduced_count += 1
                        break
        if cnt_deduced_count > 0 and log_list is not None:
            log_list.append(f"[Heuristic] Deduced Country from Author Affiliations/Address for {cnt_deduced_count:,} records.")

    # Post-enrichment Heuristic: Deduce Language if still missing
    lang_deduced_count = 0
    if 'Language' in df.columns:
        if df['Language'].dtype != 'object':
            df['Language'] = df['Language'].astype(object)
        lang_missing = df['Language'].isna() | (df['Language'].astype(str).str.strip() == '')
        for idx in df[lang_missing].index:
            cnt_val = str(df.at[idx, 'Country']) if 'Country' in df.columns and pd.notna(df.at[idx, 'Country']) else ""
            if any(k in cnt_val.lower() for k in ['brazil', 'brasil', 'portugal']):
                df.at[idx, 'Language'] = 'PT'
                lang_deduced_count += 1
            elif any(k in cnt_val.lower() for k in ['united states', 'united kingdom', 'australia', 'canada']):
                df.at[idx, 'Language'] = 'EN'
                lang_deduced_count += 1
        if lang_deduced_count > 0 and log_list is not None:
            log_list.append(f"[Heuristic] Deduced Language for {lang_deduced_count:,} records.")

    # Final normalization: Standardize Author names into Western format (First Name First) and strip academic degrees
    if 'Author' in df.columns:
        def _std_author(val):
            if pd.notna(val) and str(val).strip() and str(val).strip().lower() not in ('nan', '<na>', 'none'):
                std = standardize_author_string(str(val))
                return std if std else val
            return val
        df['Author'] = df['Author'].apply(_std_author)
        if log_list is not None:
            log_list.append("[Normalization] Standardized author names into Western standard format (First Name First).")

    # Automatic Post-Enrichment Deduplication: Consolidate any records that now share identical DOIs or OpenAlex IDs
    from core.deduplication import deduplicate_dataset
    df, post_enrich_dups, new_dups = deduplicate_dataset(df, return_duplicates=True, phase_name="Post-Enrichment")
    if 'prisma_duplicates' not in st.session_state:
        st.session_state.prisma_duplicates = []
    st.session_state.prisma_duplicates.extend(new_dups)
    if post_enrich_dups > 0 and log_list is not None:
        log_list.append(f"[Deduplication] Consolidated {post_enrich_dups:,} duplicate records sharing newly enriched identifiers.")

    dur_post = time.perf_counter() - _t_post_start

    start_timestamp = datetime.datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')
    end_timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    duration = time.time() - start_time
    
    fully_enriched = tasks_count - len(failed_records_audit)
    partially_enriched = sum(1 for r in failed_records_audit if r.get("enriched_count", 0) > 0)
    failed_enriched = sum(1 for r in failed_records_audit if r.get("enriched_count", 0) == 0)
    
    total_successful_runs = fully_enriched + partially_enriched
    success_rate = (total_successful_runs / tasks_count * 100) if tasks_count > 0 else 0

    formatted_duration = format_duration(duration)

    dur_phase0 = dur_p0
    dur_tier1 = dur_t1_batch + dur_t15_batch + dur_t1_loop
    dur_tier2 = dur_t2_batch + dur_t2_loop
    dur_tier3 = dur_t3_batch + dur_t3_loop
    dur_tier4 = dur_t4_batch + dur_t4_loop
    dur_tier5 = dur_t5_loop
    dur_accounted = dur_phase0 + dur_tier1 + dur_tier2 + dur_tier3 + dur_tier4 + dur_tier5 + dur_post
    dur_overhead = max(0.0, duration - dur_accounted)

    timing_summary = {
        'phase0_sec': round(dur_phase0, 3),
        'tier1_sec': round(dur_tier1, 3),
        'tier2_sec': round(dur_tier2, 3),
        'tier3_sec': round(dur_tier3, 3),
        'tier4_sec': round(dur_tier4, 3),
        'tier5_sec': round(dur_tier5, 3),
        'post_dedup_sec': round(dur_post, 3),
        'overhead_sec': round(dur_overhead, 3),
        'total_sec': round(duration, 3),
        'phase0_pct': round((dur_phase0 / max(0.001, duration)) * 100.0, 1),
        'tier1_pct': round((dur_tier1 / max(0.001, duration)) * 100.0, 1),
        'tier2_pct': round((dur_tier2 / max(0.001, duration)) * 100.0, 1),
        'tier3_pct': round((dur_tier3 / max(0.001, duration)) * 100.0, 1),
        'tier4_pct': round((dur_tier4 / max(0.001, duration)) * 100.0, 1),
        'tier5_pct': round((dur_tier5 / max(0.001, duration)) * 100.0, 1),
        'post_dedup_pct': round((dur_post / max(0.001, duration)) * 100.0, 1),
        'overhead_pct': round((dur_overhead / max(0.001, duration)) * 100.0, 1),
    }
    if tier_timings is not None:
        tier_timings.clear()
        tier_timings.update(timing_summary)
    if 'last_tier_timings' not in st.session_state:
        st.session_state.last_tier_timings = {}
    st.session_state.last_tier_timings = dict(timing_summary)

    final_dois_count = initial_doi_count + t0_discovered + t15_dois_discovered
    final_doi_pct = (final_dois_count / total_records * 100) if total_records > 0 else 0
    final_doi_summary_line = (
        f"🎯 DOIs Found Up to Now: {final_dois_count:,} / {total_records:,} records "
        f"({final_doi_pct:.1f}% coverage) — ({initial_doi_count:,} initial at ingestion + {t0_discovered + t15_dois_discovered:,} newly discovered)"
    )
    st.session_state.last_doi_summary_line = final_doi_summary_line
    render_doi_tracker_line(
        discovered_p0=t0_discovered, 
        discovered_fallback=t15_dois_discovered, 
        current_phase="Enrichment Complete"
    )

    dedup_warnings = list(dict.fromkeys(oa_quota_warnings))
    try:
        st.session_state.last_enrichment_warnings = dedup_warnings
    except Exception:
        pass

    post_dedup_msg = f" · Consolidated {post_enrich_dups} duplicate records." if post_enrich_dups > 0 else ""
    if dedup_warnings:
        status_text.warning(
            f"⚠️ **Enrichment Completed with Partial OpenAlex Quota in {formatted_duration}**\n\n"
            f"**{final_doi_summary_line}**\n\n"
            f"Saved partial & fallback metadata (Crossref, PubMed, Semantic Scholar, and local caches) for "
            f"**{total_successful_runs:,}/{tasks_count:,} records** ({success_rate:.1f}% hit rate).{post_dedup_msg}"
        )
    else:
        status_text.success(
            f"🎉 **Enrichment Pipeline Completed in {formatted_duration}!**\n\n"
            f"**{final_doi_summary_line}**\n\n"
            f"Enhanced metadata for **{total_successful_runs:,}/{tasks_count:,} records** ({success_rate:.1f}% hit rate).{post_dedup_msg}"
        )

    from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer

    throughput_rps = tasks_count / max(0.001, duration)
    ms_per_rec = (duration * 1000.0) / max(1, tasks_count)

    audit_extra_meta = {
        "Execution Window": f"{start_timestamp} -> {end_timestamp}",
        "Records Evaluated": f"{tasks_count:,} / {pre_enrich_total:,}",
        "Effective Throughput": f"{throughput_rps:.2f} records/s ({ms_per_rec:.1f} ms/record)",
        "Overall Hit Rate": f"{total_successful_runs:,} / {tasks_count:,} ({success_rate:.1f}%)",
        "Post-Enrich Dedup": f"{post_enrich_dups:,} duplicate records consolidated",
    }
    if dedup_warnings:
        audit_extra_meta["Execution Status"] = "DEGRADED / PARTIAL (OpenAlex Quota Exhausted; Fallbacks Preserved)"
        audit_extra_meta["Quota Warnings"] = " | ".join(dedup_warnings)

    audit_lines = build_audit_header(
        module_title="5-Tier Cascaded Bibliometric Metadata Enrichment",
        module_code="MOD-02-CASCADED-ENRICHMENT",
        duration_sec=duration,
        input_rows=pre_enrich_total,
        output_rows=total_records,
        extra_meta=audit_extra_meta,
    )

    audit_lines.extend(
        build_parameter_ledger(
            {
                "Fuzzy Record-Linkage Acceptance": "composite title+author+year confidence >= 0.82 (or >= 0.78 with author overlap and title_sim >= 0.76); Ratcliff-Obershelp title similarity (Christen, 2012; Visser et al., 2021)",
                "Phase 0 Discovery Workers": "8 concurrent threads (PMID Batch [OpenAlex+PubMed] -> Crossref -> OpenAlex -> PubMed -> S2)",
                "Tier 1 OpenAlex Batch Size": "50 DOIs per single HTTP filter request (4 concurrent batches)",
                "Tier 3 PubMed eFetch Batch": "100 PMIDs per XML request",
                "Tier 4 Semantic Scholar Batch": "500 DOIs per batch request",
                "Ultimate Author Resolution": str(is_ultimate),
                "Requested Target Fields": f"{len(fields_to_enrich)} fields ({', '.join(fields_to_enrich)})",
                "Source Files in Cluster": f"{len(file_manifest or {})} files ({dict(file_manifest) if file_manifest else 'Single/Unspecified'})",
            }
        )
    )

    # Block III: Quantitative & Statistical KPI Summary
    audit_lines.extend([
        "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
        "  3.1. DOI Identification & Multi-Engine Discovery Summary:",
        f"    - DOIs Present at Ingestion            : {initial_doi_count:>7,} / {pre_enrich_total:,} ({(initial_doi_count/pre_enrich_total*100 if pre_enrich_total else 0):.1f}%)",
        f"    - Missing DOI Records Investigated     : {len(missing_doi_tasks):>7,}",
        f"    - DOIs Discovered in Phase 0           : {t0_discovered:>7,} ({(t0_discovered/len(missing_doi_tasks)*100 if missing_doi_tasks else 0):.1f}% hit rate)",
        f"        * via Crossref Works Search        : {doi_by_engine['Crossref']:>7,}",
        f"        * via OpenAlex BM25 Search         : {doi_by_engine['OpenAlex']:>7,}",
        f"        * via PubMed eSearch/eFetch        : {doi_by_engine['PubMed']:>7,}",
        f"        * via Semantic Scholar Match       : {doi_by_engine['Semantic Scholar']:>7,}",
        f"        * via PubMed PMID Batch            : {doi_by_engine['PMID Batch']:>7,}",
        f"    - DOIs Discovered in Tiers 1.5 / 5     : {t15_dois_discovered:>7,}",
        f"    - FINAL DOIS INDEXED POST-ENRICHMENT   : {final_dois_count:>7,} / {total_records:,} ({final_doi_pct:.1f}% coverage)",
        "",
        "  3.2. Tier-by-Tier Waterfall Resolution & Field Population:",
        f"    - Fully Enriched (100% target fields)  : {fully_enriched:>7,} ({(fully_enriched/tasks_count*100 if tasks_count else 0):.1f}%)",
        f"    - Partially Enriched (+ >=1 field)     : {partially_enriched:>7,} ({(partially_enriched/tasks_count*100 if tasks_count else 0):.1f}%)",
        f"    - Unresolved (0 new fields found)      : {failed_enriched:>7,} ({(failed_enriched/tasks_count*100 if tasks_count else 0):.1f}%)",
        f"    - TIER 1 (OpenAlex Batch API)          : {t1_resolved:>7,} / {t1_queried:,} resolved | {sum(t1_fields_cnt.values()):,} field values -> {dict(t1_fields_cnt) if t1_fields_cnt else '{}'}",
        f"    - TIER 2 (Crossref REST API)           : {t2_resolved:>7,} / {t2_passed:,} resolved | {sum(t2_fields_cnt.values()):,} field values -> {dict(t2_fields_cnt) if t2_fields_cnt else '{}'}",
        f"    - TIER 3 (PubMed Entrez API)           : {t3_resolved:>7,} / {t3_passed:,} resolved | {sum(t3_fields_cnt.values()):,} field values -> {dict(t3_fields_cnt) if t3_fields_cnt else '{}'}",
        f"    - TIER 4 (Semantic Scholar API)        : {t4_resolved:>7,} / {t4_passed:,} resolved | {sum(t4_fields_cnt.values()):,} field values -> {dict(t4_fields_cnt) if t4_fields_cnt else '{}'}",
        f"    - TIER 5 (OpenAlex Fuzzy Title Search) : {t5_resolved:>7,} / {t5_passed:,} resolved | {sum(t5_fields_cnt.values()):,} field values -> {dict(t5_fields_cnt) if t5_fields_cnt else '{}'}",
        f"    - Post-Enrichment Heuristic Deductions : Affiliations={aff_deduced_count:,}, Country={cnt_deduced_count:,}, Language={lang_deduced_count:,}",
        "",
        "  3.2.1. Cascaded Architectural Timing & Tier Latency Profiling:",
        f"    - Phase 0 (Concurrent Multi-Engine DOI Discovery) : {dur_phase0:>7.2f} s ({timing_summary['phase0_pct']:5.1f}%)",
        f"    - Tier 1  (OpenAlex Batch API - 50 DOIs/chunk)    : {dur_tier1:>7.2f} s ({timing_summary['tier1_pct']:5.1f}%)",
        f"    - Tier 2  (Crossref REST Fallback API)            : {dur_tier2:>7.2f} s ({timing_summary['tier2_pct']:5.1f}%)",
        f"    - Tier 3  (PubMed Entrez XML Batch Engine)        : {dur_tier3:>7.2f} s ({timing_summary['tier3_pct']:5.1f}%)",
        f"    - Tier 4  (Semantic Scholar Graph API)            : {dur_tier4:>7.2f} s ({timing_summary['tier4_pct']:5.1f}%)",
        f"    - Tier 5  (Residual OpenAlex Fuzzy Title Search)  : {dur_tier5:>7.2f} s ({timing_summary['tier5_pct']:5.1f}%)",
        f"    - Post-Enrichment (Heuristics & Deduplication)    : {dur_post:>7.2f} s ({timing_summary['post_dedup_pct']:5.1f}%)",
        f"    - Pipeline Overhead & Data Marshalling            : {dur_overhead:>7.2f} s ({timing_summary['overhead_pct']:5.1f}%)",
        f"    - Total Cascaded Pipeline Execution Time          : {duration:>7.2f} s (100.0%)",
        "",
        "  3.3. Canonical 25-Column Completeness Matrix (Before vs. After Enrichment):",
        f"  {'#':>3} | {'Canonical Column':<26} | {'Before (N, %)':>18} | {'After (N, %)':>18} | {'Net Gain (Records)':>18} | {'Delta (%)':>10}",
        "  " + "-" * 103,
    ])

    for idx_col, col_name in enumerate(_CANONICAL_COLS, start=1):
        b_cnt = pre_enrich_counts.get(col_name, 0)
        b_pct = (b_cnt / pre_enrich_total * 100.0) if pre_enrich_total > 0 else 0.0
        if col_name in df.columns:
            _s_after = df[col_name].astype(str).str.strip().str.lower()
            a_cnt = int((df[col_name].notna() & (~_s_after.isin({'', 'nan', 'none', 'null', '<na>', 'n/a', 'nat'}))).sum())
        else:
            a_cnt = 0
        a_pct = (a_cnt / total_records * 100.0) if total_records > 0 else 0.0
        gain_cnt = a_cnt - b_cnt
        gain_pct = a_pct - b_pct
        b_str = f"{b_cnt:,} ({b_pct:5.1f}%)"
        a_str = f"{a_cnt:,} ({a_pct:5.1f}%)"
        audit_lines.append(
            f"  {idx_col:>3} | {col_name:<26} | {b_str:>18} | {a_str:>18} | {gain_cnt:>+18,} | {gain_pct:>+9.1f}%"
        )

    audit_lines.append("-" * 88)

    # Block IV: Bounded Stratified Sample & Anomaly Audit Trail
    MAX_SAMPLE_TRACE = 50
    audit_lines.extend([
        "[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]",
        f"  4.1. Unresolved / Partially Missing Target Fields ({len(failed_records_audit):,} / {tasks_count:,} records):",
    ])
    if failed_records_audit:
        sample_failed = failed_records_audit[:MAX_SAMPLE_TRACE]
        if len(failed_records_audit) > MAX_SAMPLE_TRACE:
            audit_lines.append(f"  (Showing stratified sample of {MAX_SAMPLE_TRACE} out of {len(failed_records_audit):,} records with remaining missing fields)")
        for rec in sample_failed:
            audit_lines.append(
                f"    - [Row {rec['row']}] ({rec['source_file']}) DOI: {rec['doi']} | Enriched: +{rec['enriched_count']} fields | Missing ({len(rec['failed_columns'])}): {rec['failed_columns']} | Title: \"{str(rec['title'])[:65]}\""
            )
    else:
        audit_lines.append("    * 100% Complete: Zero evaluated records have remaining missing target fields.")

    if records_audit_trail:
        sample_trace = records_audit_trail[:MAX_SAMPLE_TRACE]
        audit_lines.extend([
            "",
            f"  4.2. Stratified Record-Level Identifier & Tier Provenance Sample (Showing {len(sample_trace)} of {len(records_audit_trail):,} evaluated records):",
            "       (Note: Direct verification URLs: https://openalex.org/works/<ID> and https://api.crossref.org/works/<DOI>)",
        ])
        for ra in sample_trace:
            t_title = str(ra.get('title', 'Untitled'))[:75]
            ids_compact = []
            if ra.get('doi'):
                ids_compact.append(f"DOI={ra['doi']}")
            if ra.get('openalex_id'):
                ids_compact.append(f"OA={ra['openalex_id']}")
            if ra.get('pmid'):
                ids_compact.append(f"PMID={ra['pmid']}")
            if ra.get('semanticscholar_id'):
                ids_compact.append(f"S2={ra['semanticscholar_id']}")
            ids_str = " | ".join(ids_compact) if ids_compact else "No External ID"
            audit_lines.append(f"    * [Row {ra['row']}] ({ra['source_file']}) [{ids_str}] \"{t_title}\"")
            for act in ra.get('tier_actions', []):
                audit_lines.append(f"        -> {act}")

    audit_lines.extend(build_audit_footer("MOD-02-CASCADED-ENRICHMENT"))

    report_text = "\n".join(audit_lines)

    from utils.project_manager import save_project_file, get_timestamp_str
    log_filename_base = f"enrichment_{get_timestamp_str()}.log"
    log_filename = save_project_file("logs", log_filename_base, report_text)
            
    # Push rich metrics into Streamlit System Logs & trigger immediate confirmation toast
    if log_list is not None:
        log_list.append(report_text)
    st.session_state.last_enrichment_report = report_text
    st.session_state.last_enrichment_logfile = log_filename
    st.toast(f"💾 Audit log automatically saved to `{log_filename}`!", icon="📄")
    
    return df


def render_enrichment_feedback():
    """Displays persistent error or partial-quota warnings from the last UI enrichment run."""
    last_err = st.session_state.get("last_enrichment_error")
    if last_err:
        st.error(
            f"**Enrichment Stopped Due to an Error:** {last_err}\n\n"
            "Your previously saved dataset remains intact, and any API responses already retrieved "
            "were preserved in local caches so re-running later will resume quickly.",
            icon=":material/error:",
        )

    warnings = st.session_state.get("last_enrichment_warnings") or []
    if warnings:
        st.warning(
            "**Partial OpenAlex Quota Reached During Enrichment**\n\n"
            "OpenAlex API keys exhausted or became unavailable mid-run, so remaining records used "
            "cached responses and fallback sources (Crossref, PubMed, Semantic Scholar). "
            "All partial results were saved to your project dataset.\n\n"
            + "\n".join(f"- `{w}`" for w in warnings),
            icon=":material/warning:",
        )


def run_enrichment_for_ui(
    df: pd.DataFrame,
    fields_to_enrich: list,
    log_list: list = None,
    file_manifest: dict = None,
    is_ultimate: bool = False,
) -> tuple[pd.DataFrame | None, list[str], str | None]:
    """
    Safe UI wrapper around enrich_dataset_openalex that preserves partial progress,
    persists master_dataset.csv, and prevents raw Streamlit tracebacks on quota/API errors.
    """
    from utils.project_manager import save_master_dataset

    st.session_state.last_enrichment_error = None
    st.session_state.last_enrichment_warnings = []
    warnings: list[str] = []

    try:
        df_processed = enrich_dataset_openalex(
            df.copy(),
            fields_to_enrich,
            log_list,
            file_manifest=file_manifest,
            is_ultimate=is_ultimate,
            graceful_on_quota=True,
            quota_warnings=warnings,
        )
        dedup_warnings = list(dict.fromkeys(warnings))
        st.session_state.master_df = df_processed
        if "raw_df_backup" in st.session_state and st.session_state.raw_df_backup is not None:
            st.session_state.raw_df_backup = df_processed.copy()
        save_master_dataset(st.session_state.master_df)
        st.session_state.last_enrichment_warnings = dedup_warnings
        return df_processed, dedup_warnings, None
    except ApiQuotaExceededError as q_err:
        err_msg = str(q_err)
        st.session_state.last_enrichment_error = err_msg
        if log_list is not None:
            log_list.append(f"[API QUOTA ERROR] {err_msg}")
        return None, list(dict.fromkeys(warnings)), err_msg
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        st.session_state.last_enrichment_error = err_msg
        if log_list is not None:
            log_list.append(f"[ENRICHMENT ERROR] {err_msg}")
        return None, list(dict.fromkeys(warnings)), err_msg

