"""Pure author parsing, standardization, and disambiguation helpers.

Extracted from features.gender so core and dashboard modules can use author
utilities without eagerly importing heavy feature UI/visualization dependencies.
"""

import functools
import json
import os
import re
import time
import unicodedata
from urllib.parse import quote

import pandas as pd
import requests

try:
    from unidecode import unidecode
    HAS_UNIDECODE = True
except ImportError:
    HAS_UNIDECODE = False

CACHE_DIR = os.path.join("utils", "cache")
OA_AUTHORS_CACHE_FILE = os.path.join(CACHE_DIR, "openalex_authors_cache.json")
OA_AUTHOR_ENTITIES_CACHE_FILE = os.path.join(CACHE_DIR, "openalex_author_entities_cache.json")
ORCID_CACHE_FILE = os.path.join(CACHE_DIR, "orcid_authors_cache.json")
SS_AUTHORS_CACHE_FILE = os.path.join(CACHE_DIR, "semanticscholar_authors_cache.json")

_OA_AUTHORS_CACHE = None
_OA_AUTHOR_ENTITIES_CACHE = None
_ORCID_CACHE = None
_SS_AUTHORS_CACHE = None


ACADEMIC_DEGREES_AND_TITLES = {
    'phd', 'ph.d', 'ph.d.', 'md', 'm.d', 'm.d.', 'ms', 'm.s', 'm.s.', 'msc', 'm.sc', 'm.sc.', 
    'ma', 'm.a', 'm.a.', 'ba', 'b.a', 'b.a.', 'bs', 'b.s', 'b.s.', 'bsc', 'b.sc', 'b.sc.',
    'mph', 'm.p.h', 'm.p.h.', 'pharmd', 'pharm.d', 'pharm.d.', 'dphil', 'd.phil', 'd.phil.', 
    'edd', 'ed.d', 'ed.d.', 'dvm', 'd.v.m', 'd.v.m.', 'dds', 'd.d.s', 'd.d.s.', 'do', 'd.o', 'd.o.',
    'rn', 'r.n', 'r.n.', 'mbbs', 'm.b.b.s', 'm.b.b.s.', 'frcp', 'frcs', 'facs', 'scd', 'sc.d', 'sc.d.',
    'jd', 'j.d', 'j.d.', 'llm', 'll.m', 'll.m.', 'llb', 'll.b', 'll.b.', 'psyd', 'psy.d', 'psy.d.',
    'obe', 'cbe', 'mbe', 'kbe', 'frs', 'fmedsci', 'dr', 'dr.', 'prof', 'prof.', 'professor'
}

def is_degree_token(t: str) -> bool:
    """Returns True if a token represents an academic credential or honorific rather than an author name."""
    if not t or not isinstance(t, str):
        return False
    clean = t.strip().lower().rstrip(' ,;.')
    return clean in ACADEMIC_DEGREES_AND_TITLES or t.strip().lower() in ACADEMIC_DEGREES_AND_TITLES

def strip_academic_degrees(s: str) -> str:
    """Removes trailing or leading academic degrees (e.g. ', PhD', ', MD', 'Prof.') from an author string."""
    if not s or not isinstance(s, str):
        return ""
    deg_list = [
        r'ph\.?d\.?', r'm\.?d\.?', r'm\.?s\.?', r'm\.?sc\.?', r'm\.?a\.?',
        r'b\.?a\.?', r'b\.?s\.?', r'b\.?sc\.?', r'm\.?p\.?h\.?', r'pharm\.?d\.?',
        r'd\.?phil\.?', r'ed\.?d\.?', r'd\.?v\.?m\.?', r'd\.?d\.?s\.?', r'd\.?o\.?',
        r'r\.?n\.?', r'm\.?b\.?b\.?s\.?', r'frcp', r'frcs', r'facs', r'sc\.?d\.?',
        r'j\.?d\.?', r'll\.?m\.?', r'll\.?b\.?', r'psy\.?d\.?', r'obe', r'cbe', r'mbe',
        r'kbe', r'frs', r'fmedsci', r'dr\.?', r'prof(?:essor)?\.?'
    ]
    pattern = r'(?:^|,\s*|\s+)(?:' + '|'.join(deg_list) + r')(?=\b|[,\s;.]|$)'
    prev = None
    curr = s.strip()
    while curr != prev:
        prev = curr
        curr = re.sub(pattern, '', curr, flags=re.IGNORECASE).strip(" ,;.")
    return curr

def contains_non_latin(s: str) -> bool:
    """Returns True if the string contains non-Latin alphabetic characters (e.g. CJK, Cyrillic, Greek, Arabic)."""
    if not s or not isinstance(s, str):
        return False
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith('L'):
            name = unicodedata.name(ch, '')
            if not name.startswith('LATIN'):
                return True
    return False

def romanize_text(s: str) -> str:
    """
    Transliterates non-Latin scripts (Chinese, Cyrillic, Greek, Arabic, Japanese, Korean)
    into Latin characters while preserving European Latin diacritics (accents/tildes/cedillas).
    """
    if not s or not isinstance(s, str):
        return ""
    if not contains_non_latin(s):
        return s
    if HAS_UNIDECODE:
        res = unidecode(s)
        # Normalize whitespace around delimiters and redundant multiple spaces
        res = re.sub(r'\s*,\s*', ', ', res)
        res = re.sub(r'\s*;\s*', '; ', res)
        res = re.sub(r'[ \t]+', ' ', res).strip()
        return res
    return s

@functools.lru_cache(maxsize=32768)
def clean_author_text(s: str) -> str:
    """
    Cleans author strings by fixing broken character encodings (e.g. \\ufffd, \\x92, smart quotes)
    into standard apostrophes, removing quotation marks, stripping academic degrees,
    romanizing non-Latin scripts (e.g. Chinese 峰 王 -> Feng Wang), and trimming whitespace.
    Preserves trailing period on initials like 'K.' or 'I.'.
    """
    if not s or pd.isna(s) or not isinstance(s, str):
        return ""
    cleaned = re.sub(r'[\ufffd\x92\u2019\u2018`´]', "'", str(s))
    cleaned = re.sub(r'["“”]', '', cleaned)
    cleaned = strip_academic_degrees(cleaned)
    if contains_non_latin(cleaned):
        cleaned = romanize_text(cleaned)
    return cleaned.strip(" ,;-'\"")

@functools.lru_cache(maxsize=32768)
def norm_surname(s: str) -> str:
    """
    Normalizes a surname for comparison by removing all non-alphanumeric characters (apostrophes, hyphens, spaces)
    and converting to lowercase.
    E.g. "O'Neill" -> "oneill", "O-Neill" -> "oneill", "De La Cruz" -> "delacruz"
    """
    if not s or not isinstance(s, str):
        return ""
    return re.sub(r'[^a-zA-Z0-9]', '', s).lower()

INVALID_AUTHOR_TOKENS = frozenset({
    'nan', '<na>', 'none', 'null', 'n/a', 'unknown', 'et al', 'et al.',
    'anonymous', '[anonymous]', 'no author', 'no authors',
    'no author name available', '[no author name available]', ''
})

def split_authors_string(authors_str: str) -> list:
    """
    Splits an authors string into individual author strings robustly.
    Filters out academic degrees and credentials like 'PhD' or 'MD' so they are never recognized as authors.
    """
    if not authors_str or pd.isna(authors_str) or not isinstance(authors_str, str):
        return []
        
    s = re.sub(r'[\ufffd\x92\u2019\u2018`´]', "'", str(authors_str).strip())
    s = re.sub(r'["“”]', '', s).strip()
    if not s or s.lower() in INVALID_AUTHOR_TOKENS:
        return []

    def _filter_valid(author_list):
        out = []
        for a in author_list:
            if a and str(a).strip().lower() not in INVALID_AUTHOR_TOKENS and len(str(a).strip()) >= 2:
                out.append(str(a).strip())
        return list(dict.fromkeys(out))

    # 1. Semicolon separated
    if ';' in s:
        res = []
        for a in s.split(';'):
            c = clean_author_text(a)
            if c and not is_degree_token(c):
                res.append(c)
        return _filter_valid(res)

    # 2. 'and' separated
    if ' and ' in s.lower():
        parts = re.split(r'\s+and\s+', s, flags=re.IGNORECASE)
        if len(parts) > 1:
            res = []
            for p in parts:
                c = clean_author_text(p)
                if c and not is_degree_token(c):
                    res.append(c)
            return _filter_valid(res)

    # 3. Comma separated list of authors
    if ',' in s:
        raw_parts = [p.strip() for p in s.split(',') if p.strip()]
        # Filter out standalone degree tokens (e.g. "PhD", "MD")
        comma_parts = []
        for p in raw_parts:
            if is_degree_token(p):
                continue
            cleaned_p = clean_author_text(p)
            if cleaned_p and not is_degree_token(cleaned_p):
                comma_parts.append(cleaned_p)

        if not comma_parts:
            return []
        if len(comma_parts) == 1:
            return _filter_valid([comma_parts[0]])
        if len(comma_parts) == 2:
            p0_words = comma_parts[0].split()
            p1_words = comma_parts[1].split()
            if len(p0_words) >= 2 and len(p1_words) >= 2:
                return _filter_valid(comma_parts)
            return _filter_valid([f"{comma_parts[0]}, {comma_parts[1]}"])
        else:
            multi_word_parts = sum(1 for p in comma_parts if len(p.split()) >= 2)
            if multi_word_parts >= len(comma_parts) - 1:
                return _filter_valid(comma_parts)
            elif len(comma_parts) % 2 == 0:
                paired = []
                for i in range(0, len(comma_parts), 2):
                    paired.append(f"{comma_parts[i]}, {comma_parts[i+1]}")
                return _filter_valid(paired)
            else:
                return _filter_valid(comma_parts)

    clean_single = clean_author_text(s)
    return _filter_valid([clean_single]) if clean_single and not is_degree_token(clean_single) else []

@functools.lru_cache(maxsize=16384)
def is_initial_token(t: str, is_mixed_case: bool = True) -> bool:
    """
    Determines whether a token represents initials (e.g. 'J', 'J.', 'JB', 'RSK', 'A.B.').
    """
    clean = t.strip().rstrip('.')
    if not clean:
        return False
    # Single letter (e.g. 'J', 'J.', 'A', 'A.')
    if len(clean) == 1 and clean[0].isupper():
        return True
    # Dotted initials (e.g. 'J.B.', 'R.S.K.', 'A.B.')
    if '.' in t and clean.isupper() and len(clean) <= 4:
        return True
    # If the author string contains lowercase letters (like 'Cross JB', 'Kihlberg J', 'da Silva AB'):
    # Any all-uppercase token of 1 to 4 letters is an initials token!
    if is_mixed_case:
        if 2 <= len(clean) <= 4 and clean.isupper():
            return True
    else:
        # All-caps string (e.g. 'CROSS JB', 'VIJAYAN RSK')
        if 2 <= len(clean) <= 4 and clean.isupper() and not any(v in clean for v in 'AEIOUY'):
            return True
        if len(clean) <= 2 and clean.isupper():
            return True
    return False

@functools.lru_cache(maxsize=32768)
def extract_name_parts(full_name: str) -> tuple:
    """
    Extracts first name and surname robustly across all academic formats:
    - PubMed/MEDLINE Inverted: 'Surname Initials' (e.g. 'Vijayan RSK', 'Kihlberg J', 'Cross JB', 'Poongavanam V', 'Cosic K')
    - Western Format: 'FirstName Middle... Surname' (e.g. 'Christhian Henrique Gomes Fonseca', 'Jan Kihlberg')
    - Dotted / Leading Initials: 'Initials Surname' (e.g. 'J. B. Cross', 'RSK Vijayan', 'K Cosic')
    - Comma Formats: 'LastName, FirstName Middle' or 'LastName, Initials' (e.g. 'Smith, John' / 'Santos, I.')
    
    Returns (cleaned_first_name, cleaned_last_name, is_initial).
    """
    if not full_name or pd.isna(full_name) or not isinstance(full_name, str):
        return None, None, True
        
    cleaned = clean_author_text(str(full_name))
    clean_name = re.sub(r'\(.*?\)|\[.*?\]|<.*?>', '', cleaned).strip()
    clean_name = clean_name.strip(" '\"")
    if not clean_name or clean_name.lower() == 'nan' or is_degree_token(clean_name):
        return None, None, True

    is_mixed = any(c.islower() for c in clean_name)

    # Case 1: Comma format: "LastName, FirstName Middle" or "LastName, Initials"
    if ',' in clean_name:
        parts = [strip_academic_degrees(p.strip()) for p in clean_name.split(',') if strip_academic_degrees(p.strip()) and not is_degree_token(p)]
        if not parts:
            return None, None, True
        last_part = parts[0]
        if len(parts) > 1:
            first_words = parts[1].split()
            first_part = first_words[0] if first_words else None
        else:
            first_part = None

        if not first_part:
            return None, last_part.title(), True

        is_init = is_initial_token(first_part, is_mixed) or len(first_part.rstrip('.')) <= 1
        return first_part.strip().title(), last_part.strip().title(), is_init

    parts = clean_name.split()
    if not parts:
        return None, None, True
    if len(parts) == 1:
        return parts[0].title(), '', is_initial_token(parts[0], is_mixed)

    # Case 2: Trailing initials (PubMed/NLM style): e.g. 'Vijayan RSK', 'Kihlberg J', 'Cross JB', 'Poongavanam V', 'da Silva AB'
    trailing_initials = []
    idx = len(parts) - 1
    while idx >= 1 and is_initial_token(parts[idx], is_mixed):
        trailing_initials.insert(0, parts[idx])
        idx -= 1

    if trailing_initials:
        last_part = ' '.join(parts[:idx+1])
        first_part = ' '.join(trailing_initials)
        return first_part, last_part.title(), True

    # Case 3: Leading initials: e.g. 'J. B. Cross', 'RSK Vijayan', 'J. Doe'
    leading_initials = []
    idx = 0
    while idx < len(parts) - 1 and is_initial_token(parts[idx], is_mixed):
        leading_initials.append(parts[idx])
        idx += 1

    if leading_initials:
        first_part = ' '.join(leading_initials)
        last_part = ' '.join(parts[idx:])
        return first_part, last_part.title(), True

    # Case 4: Standard Western: 'FirstName Middle... LastName' (e.g. 'Christhian Henrique Gomes Fonseca')
    first_part = parts[0]
    last_part = parts[-1]
    
    # Handle hyphenated first names (e.g. 'Marie-Claire' -> 'Marie')
    if '-' in first_part:
        first_part = first_part.split('-')[0].strip()

    return first_part.title(), last_part.title(), False

@functools.lru_cache(maxsize=65536)
def has_no_authors(author_str) -> bool:
    """Returns True if an author value is missing, empty, or resolves to zero valid authors."""
    if author_str is None or pd.isna(author_str):
        return True
    s = str(author_str).strip()
    if not s or s.lower() in INVALID_AUTHOR_TOKENS or len(s) < 2:
        return True
    return len(split_authors_string(s)) == 0


def get_no_authors_mask(df: pd.DataFrame) -> pd.Series:
    """Returns a boolean Series aligned to df.index, True where an article has no valid authors."""
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    if "Author" not in df.columns:
        return pd.Series(True, index=df.index)
    col = df["Author"]
    is_missing = col.isna()
    s_str = col.fillna("").astype(str).str.strip()
    fast_invalid = is_missing | s_str.str.lower().isin(INVALID_AUTHOR_TOKENS) | (s_str.str.len() < 2)
    mask = fast_invalid.copy()
    remaining_idx = mask.index[~fast_invalid]
    if len(remaining_idx) > 0:
        mask.loc[remaining_idx] = col.loc[remaining_idx].apply(has_no_authors)
    return mask


@functools.lru_cache(maxsize=32768)
def author_has_initials(author_str: str) -> bool:
    """
    Returns True if an author string is missing, contains initials instead of full given names,
    or contains un-romanized non-Latin characters (e.g. Chinese ideographs).
    """
    if not author_str or pd.isna(author_str) or not isinstance(author_str, str):
        return True
    s = author_str.strip()
    if not s or s.lower() in ['nan', 'none']:
        return True
    if contains_non_latin(s):
        return True
    
    authors = split_authors_string(s)
    if not authors:
        return True
    for a in authors:
        _, _, is_init = extract_name_parts(a)
        if is_init:
            return True
    return False

def standardize_author_name(author_token: str) -> str:
    """
    Standardizes an individual author name to natural Western format:
    Always First Name / Initials first, followed by Surname.
    Handles:
    - Trailing Initials (PubMed/NLM): 'Cosic K' -> 'K Cosic', 'Denton F' -> 'F Denton', 'O'Neill DW' -> 'DW O'Neill'
    - Comma Formats: 'Cosic, K.' -> 'K. Cosic', 'Smith, John' -> 'John Smith', 'Fonseca, Christhian Henrique Gomes' -> 'Christhian Henrique Gomes Fonseca'
    - Leading Initials: 'K Cosic', 'F Denton', 'J. B. Cross' -> preserved as-is
    - Full Western Names: 'Felix Creutzig', 'Christhian Henrique Gomes Fonseca' -> preserved as-is
    - Academic degrees like ', PhD' are stripped.
    """
    if not author_token or pd.isna(author_token) or not isinstance(author_token, str):
        return ""
    
    cleaned = clean_author_text(author_token)
    if not cleaned or is_degree_token(cleaned) or cleaned.lower() == 'nan':
        return ""
    
    # Check if manual override exists for this exact token or cleaned token
    try:
        from utils.project_manager import get_manual_author_overrides
        overrides = get_manual_author_overrides()
        if cleaned in overrides:
            return overrides[cleaned]
        if author_token.strip() in overrides:
            return overrides[author_token.strip()]
    except Exception:
        pass
        
    # Comma format: "Smith, John" or "Fonseca, Christhian Henrique Gomes" or "Cosic, K."
    if ',' in cleaned:
        raw_parts = [strip_academic_degrees(p.strip()) for p in cleaned.split(',') if strip_academic_degrees(p.strip()) and not is_degree_token(p)]
        if not raw_parts:
            return ""
        if len(raw_parts) == 1:
            return raw_parts[0]
        last_part = raw_parts[0]
        first_part = ' '.join(raw_parts[1:])
        return f"{first_part} {last_part}".strip()

    fn, ln, is_init = extract_name_parts(cleaned)
    
    if not fn and not ln:
        return cleaned
    if not fn:
        return ln
    if not ln:
        return fn

    # Trailing initials format (e.g. "Cosic K", "Denton F", "O'Neill DW"):
    # extract_name_parts gave fn="K", ln="Cosic" -> flip to "K Cosic"
    parts = cleaned.split()
    is_mixed = any(c.islower() for c in cleaned)
    if len(parts) >= 2 and is_initial_token(parts[-1], is_mixed):
        return f"{fn} {ln}".strip()
        
    # If already Western format with first name first (e.g. "Felix Creutzig", "Christhian Henrique Gomes Fonseca", "K Cosic"):
    # Keep cleaned directly so middle names and punctuation are preserved intact
    return cleaned

def standardize_author_string(authors_str: str) -> str:
    """
    Takes an author string and returns all authors in Western format separated by '; '.
    Guarantees first name / initials always appear first for every author and non-Latin scripts (e.g. Chinese) are romanized.
    """
    if not authors_str or pd.isna(authors_str) or not isinstance(authors_str, str):
        return ""
    if contains_non_latin(authors_str):
        authors_str = romanize_text(authors_str)
    tokens = split_authors_string(authors_str)
    std_tokens = []
    for t in tokens:
        std_name = standardize_author_name(t)
        if std_name and not is_degree_token(std_name):
            std_tokens.append(std_name)
    return "; ".join(std_tokens)


# -----------------------------------------------------------------------------
# OpenAlex, ORCID & Semantic Scholar Author Disambiguation Cache & Resolvers
# -----------------------------------------------------------------------------
import atexit
import threading

_AUTHOR_CACHE_LOCK = threading.Lock()
_ORCID_CACHE_DIRTY = 0
_OA_AUTHOR_ENTITIES_DIRTY = 0
_OA_AUTHORS_DIRTY = 0
_SS_AUTHORS_DIRTY = 0
_FLUSH_EVERY_N = 25

_ORCID_SESSION = None


def _get_orcid_session():
    global _ORCID_SESSION
    if _ORCID_SESSION is None:
        import requests
        from requests.adapters import HTTPAdapter
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _ORCID_SESSION = sess
    return _ORCID_SESSION


def _write_json_cache_atomic(path: str, cache: dict):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(cache), f, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        pass


def flush_author_caches():
    """Persists any buffered in-memory author disambiguation caches to disk."""
    global _ORCID_CACHE_DIRTY, _OA_AUTHOR_ENTITIES_DIRTY, _OA_AUTHORS_DIRTY, _SS_AUTHORS_DIRTY
    with _AUTHOR_CACHE_LOCK:
        if _ORCID_CACHE_DIRTY and _ORCID_CACHE is not None:
            _write_json_cache_atomic(ORCID_CACHE_FILE, _ORCID_CACHE)
            _ORCID_CACHE_DIRTY = 0
        if _OA_AUTHOR_ENTITIES_DIRTY and _OA_AUTHOR_ENTITIES_CACHE is not None:
            _write_json_cache_atomic(OA_AUTHOR_ENTITIES_CACHE_FILE, _OA_AUTHOR_ENTITIES_CACHE)
            _OA_AUTHOR_ENTITIES_DIRTY = 0
        if _OA_AUTHORS_DIRTY and _OA_AUTHORS_CACHE is not None:
            _write_json_cache_atomic(OA_AUTHORS_CACHE_FILE, _OA_AUTHORS_CACHE)
            _OA_AUTHORS_DIRTY = 0
        if _SS_AUTHORS_DIRTY and _SS_AUTHORS_CACHE is not None:
            _write_json_cache_atomic(SS_AUTHORS_CACHE_FILE, _SS_AUTHORS_CACHE)
            _SS_AUTHORS_DIRTY = 0


atexit.register(flush_author_caches)


def load_oa_authors_cache() -> dict:
    global _OA_AUTHORS_CACHE
    if _OA_AUTHORS_CACHE is not None:
        return _OA_AUTHORS_CACHE
    with _AUTHOR_CACHE_LOCK:
        if _OA_AUTHORS_CACHE is not None:
            return _OA_AUTHORS_CACHE
        if os.path.exists(OA_AUTHORS_CACHE_FILE):
            try:
                with open(OA_AUTHORS_CACHE_FILE, "r", encoding="utf-8") as f:
                    _OA_AUTHORS_CACHE = json.load(f)
                    return _OA_AUTHORS_CACHE
            except Exception:
                _OA_AUTHORS_CACHE = {}
        else:
            _OA_AUTHORS_CACHE = {}
    return _OA_AUTHORS_CACHE

def save_oa_authors_cache(cache: dict, force: bool = True):
    global _OA_AUTHORS_CACHE, _OA_AUTHORS_DIRTY
    with _AUTHOR_CACHE_LOCK:
        _OA_AUTHORS_CACHE = cache
        _OA_AUTHORS_DIRTY += 1
        if force or _OA_AUTHORS_DIRTY >= _FLUSH_EVERY_N:
            _write_json_cache_atomic(OA_AUTHORS_CACHE_FILE, cache)
            _OA_AUTHORS_DIRTY = 0

def load_oa_author_entities_cache() -> dict:
    global _OA_AUTHOR_ENTITIES_CACHE
    if _OA_AUTHOR_ENTITIES_CACHE is not None:
        return _OA_AUTHOR_ENTITIES_CACHE
    with _AUTHOR_CACHE_LOCK:
        if _OA_AUTHOR_ENTITIES_CACHE is not None:
            return _OA_AUTHOR_ENTITIES_CACHE
        if os.path.exists(OA_AUTHOR_ENTITIES_CACHE_FILE):
            try:
                with open(OA_AUTHOR_ENTITIES_CACHE_FILE, "r", encoding="utf-8") as f:
                    _OA_AUTHOR_ENTITIES_CACHE = json.load(f)
                    return _OA_AUTHOR_ENTITIES_CACHE
            except Exception:
                _OA_AUTHOR_ENTITIES_CACHE = {}
        else:
            _OA_AUTHOR_ENTITIES_CACHE = {}
    return _OA_AUTHOR_ENTITIES_CACHE

def save_oa_author_entities_cache(cache: dict, force: bool = True):
    global _OA_AUTHOR_ENTITIES_CACHE, _OA_AUTHOR_ENTITIES_DIRTY
    with _AUTHOR_CACHE_LOCK:
        _OA_AUTHOR_ENTITIES_CACHE = cache
        _OA_AUTHOR_ENTITIES_DIRTY += 1
        if force or _OA_AUTHOR_ENTITIES_DIRTY >= _FLUSH_EVERY_N:
            _write_json_cache_atomic(OA_AUTHOR_ENTITIES_CACHE_FILE, cache)
            _OA_AUTHOR_ENTITIES_DIRTY = 0

def load_orcid_cache() -> dict:
    global _ORCID_CACHE
    if _ORCID_CACHE is not None:
        return _ORCID_CACHE
    with _AUTHOR_CACHE_LOCK:
        if _ORCID_CACHE is not None:
            return _ORCID_CACHE
        if os.path.exists(ORCID_CACHE_FILE):
            try:
                with open(ORCID_CACHE_FILE, "r", encoding="utf-8") as f:
                    _ORCID_CACHE = json.load(f)
                    return _ORCID_CACHE
            except Exception:
                _ORCID_CACHE = {}
        else:
            _ORCID_CACHE = {}
    return _ORCID_CACHE

def save_orcid_cache(cache: dict, force: bool = True):
    global _ORCID_CACHE, _ORCID_CACHE_DIRTY
    with _AUTHOR_CACHE_LOCK:
        _ORCID_CACHE = cache
        _ORCID_CACHE_DIRTY += 1
        if force or _ORCID_CACHE_DIRTY >= _FLUSH_EVERY_N:
            _write_json_cache_atomic(ORCID_CACHE_FILE, cache)
            _ORCID_CACHE_DIRTY = 0

def load_ss_authors_cache() -> dict:
    global _SS_AUTHORS_CACHE
    if _SS_AUTHORS_CACHE is not None:
        return _SS_AUTHORS_CACHE
    with _AUTHOR_CACHE_LOCK:
        if _SS_AUTHORS_CACHE is not None:
            return _SS_AUTHORS_CACHE
        if os.path.exists(SS_AUTHORS_CACHE_FILE):
            try:
                with open(SS_AUTHORS_CACHE_FILE, "r", encoding="utf-8") as f:
                    _SS_AUTHORS_CACHE = json.load(f)
                    return _SS_AUTHORS_CACHE
            except Exception:
                _SS_AUTHORS_CACHE = {}
        else:
            _SS_AUTHORS_CACHE = {}
    return _SS_AUTHORS_CACHE

def save_ss_authors_cache(cache: dict, force: bool = True):
    global _SS_AUTHORS_CACHE, _SS_AUTHORS_DIRTY
    with _AUTHOR_CACHE_LOCK:
        _SS_AUTHORS_CACHE = cache
        _SS_AUTHORS_DIRTY += 1
        if force or _SS_AUTHORS_DIRTY >= _FLUSH_EVERY_N:
            _write_json_cache_atomic(SS_AUTHORS_CACHE_FILE, cache)
            _SS_AUTHORS_DIRTY = 0


def _clean_orcid_id(orcid_id: str) -> str | None:
    if not orcid_id or pd.isna(orcid_id):
        return None
    clean_id = str(orcid_id).replace("https://orcid.org/", "").replace("http://orcid.org/", "").strip()
    if not clean_id or len(clean_id) < 15:
        return None
    return clean_id


def fetch_orcid_author_profile(orcid_id: str) -> dict:
    """
    Fetches researcher's verified personal profile from Public ORCID API
    using a persistent keep-alive HTTP session and buffered compact disk caching.
    Returns {'given_name': ..., 'family_name': ..., 'credit_name': ..., 'orcid': ...}
    """
    clean_id = _clean_orcid_id(orcid_id)
    if not clean_id:
        return None

    cache = load_orcid_cache()
    if clean_id in cache:
        return cache[clean_id]

    url = f"https://pub.orcid.org/v3.0/{clean_id}/personal-details"
    headers = {
        'Accept': 'application/json',
        'User-Agent': 'mailto:pedro.alexandre@inf.ufrgs.br'
    }
    try:
        resp = _get_orcid_session().get(url, headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            name_obj = data.get('name') or {}
            given = (name_obj.get('given-names') or {}).get('value')
            family = (name_obj.get('family-name') or {}).get('value')
            credit = (name_obj.get('credit-name') or {}).get('value')
            res = {
                'given_name': given,
                'family_name': family,
                'credit_name': credit,
                'orcid': clean_id
            }
            cache[clean_id] = res
            save_orcid_cache(cache, force=False)
            return res
        elif resp.status_code in (404, 410, 400, 500, 502, 503, 504):
            cache[clean_id] = None
            save_orcid_cache(cache, force=False)
    except Exception:
        cache[clean_id] = None
        save_orcid_cache(cache, force=False)
    return None


def fetch_openalex_author_entities_batch(author_ids: list) -> dict:
    """
    Batch fetches OpenAlex author entities by ID to extract display_name_alternatives and ORCID.
    Uses concurrent batching with global rate limiting and negative caching so unindexed/merged
    author IDs are never re-queried inside the per-record loop.
    """
    if not author_ids:
        return {}
    clean_ids = []
    seen_ids = set()
    for aid in author_ids:
        if aid and pd.notna(aid):
            cid = str(aid).replace("https://openalex.org/", "").strip()
            if cid.startswith("A") and cid not in seen_ids:
                seen_ids.add(cid)
                clean_ids.append(cid)

    if not clean_ids:
        return {}

    cache = load_oa_author_entities_cache()
    needed = [cid for cid in clean_ids if cid not in cache]

    if needed:
        try:
            from core.enrichment import _openalex_get_with_failover, ApiQuotaExceededError
        except Exception:
            _openalex_get_with_failover = None
            ApiQuotaExceededError = RuntimeError

        headers = {'User-Agent': 'mailto:pedro.alexandre@inf.ufrgs.br'}
        batch_size = 50
        batches = [needed[i:i + batch_size] for i in range(0, len(needed), batch_size)]

        def _fetch_entity_chunk(batch_chunk: list) -> dict:
            chunk_map = {}
            filter_str = "openalex:" + "|".join(batch_chunk)
            url = f"https://api.openalex.org/authors?filter={filter_str}&per-page={batch_size}"
            if _openalex_get_with_failover is not None:
                resp = _openalex_get_with_failover(
                    url,
                    timeout=12,
                    label="OpenAlex author entities",
                    wait_limiter=True,
                )
            else:
                time.sleep(0.15)
                resp = _get_orcid_session().get(url, headers=headers, timeout=12)
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                for author_obj in data.get('results', []):
                    aid = str(author_obj.get('id', '')).replace("https://openalex.org/", "").strip()
                    if aid:
                        chunk_map[aid] = {
                            'display_name': author_obj.get('display_name', ''),
                            'display_name_alternatives': author_obj.get('display_name_alternatives', []),
                            'orcid': author_obj.get('orcid', '')
                        }
            return chunk_map

        from concurrent.futures import ThreadPoolExecutor, as_completed
        max_w = min(4, len(batches))
        if max_w <= 1:
            for b_chunk in batches:
                try:
                    found_map = _fetch_entity_chunk(b_chunk)
                    for cid in b_chunk:
                        cache[cid] = found_map.get(cid, {})
                except ApiQuotaExceededError:
                    raise
                except Exception:
                    for cid in b_chunk:
                        cache.setdefault(cid, {})
        else:
            with ThreadPoolExecutor(max_workers=max_w) as executor:
                fut_map = {executor.submit(_fetch_entity_chunk, b_chunk): b_chunk for b_chunk in batches}
                for fut in as_completed(fut_map):
                    b_chunk = fut_map[fut]
                    try:
                        found_map = fut.result()
                        for cid in b_chunk:
                            cache[cid] = found_map.get(cid, {})
                    except ApiQuotaExceededError:
                        raise
                    except Exception:
                        for cid in b_chunk:
                            cache.setdefault(cid, {})

        save_oa_author_entities_cache(cache)

    return {cid: cache.get(cid) for cid in clean_ids if cid in cache}


def prefetch_authors_and_orcids_for_works(works: list, max_orcid_workers: int = 8):
    """
    Pre-fetches OpenAlex author entities (in batches of 50) and ORCID profiles (concurrently)
    for all OpenAlex authorships whose primary display_name still contains initials.
    This guarantees that disambiguate_paper_authors() runs 100% in-memory during the
    per-record enrichment loop with zero accuracy loss.
    """
    if not works:
        return

    oa_entity_cache = load_oa_author_entities_cache()
    orcid_cache = load_orcid_cache()

    needed_aids = []
    seen_aids = set()
    needed_orcids = []
    seen_orcids = set()

    for work in works:
        if not isinstance(work, dict):
            continue
        for auth in (work.get('authorships') or []):
            if not isinstance(auth, dict):
                continue
            auth_obj = auth.get('author') or {}
            if not isinstance(auth_obj, dict):
                auth_obj = {}
            disp_name = clean_author_text(auth_obj.get('display_name') or '')
            raw_oa = clean_author_text(auth.get('raw_author_name') or '')
            name_to_check = disp_name or raw_oa
            if not name_to_check:
                continue
            oa_f, _, oa_init = extract_name_parts(name_to_check)
            # Only authors whose OpenAlex display_name still has initials trigger external lookups
            if oa_init or not oa_f or len(oa_f.rstrip('.')) <= 1:
                aid = str(auth_obj.get('id') or '').replace("https://openalex.org/", "").strip()
                if aid.startswith("A") and aid not in oa_entity_cache and aid not in seen_aids:
                    seen_aids.add(aid)
                    needed_aids.append(aid)
                cand_orcid = _clean_orcid_id(auth_obj.get('orcid') or auth.get('raw_orcid'))
                if cand_orcid and cand_orcid not in orcid_cache and cand_orcid not in seen_orcids:
                    seen_orcids.add(cand_orcid)
                    needed_orcids.append(cand_orcid)

    if needed_aids:
        fetch_openalex_author_entities_batch(needed_aids)
        oa_entity_cache = load_oa_author_entities_cache()

    # Check if any newly fetched author entities have an ORCID and still lack a full alternative name
    for aid in needed_aids:
        ent = oa_entity_cache.get(aid) or {}
        if not isinstance(ent, dict):
            continue
        ent_orcid = _clean_orcid_id(ent.get('orcid'))
        if ent_orcid and ent_orcid not in orcid_cache and ent_orcid not in seen_orcids:
            has_full_alt = False
            for alt in (ent.get('display_name_alternatives') or []):
                if not alt:
                    continue
                alt_clean = clean_author_text(alt)
                alt_f, _, alt_init = extract_name_parts(alt_clean)
                if not alt_init and alt_f and len(alt_f.rstrip('.')) > 1:
                    has_full_alt = True
                    break
            if not has_full_alt:
                seen_orcids.add(ent_orcid)
                needed_orcids.append(ent_orcid)

    if needed_orcids:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(max_orcid_workers, len(needed_orcids))) as executor:
            futures = [executor.submit(fetch_orcid_author_profile, oid) for oid in needed_orcids]
            for _ in as_completed(futures):
                pass
        flush_author_caches()


def fetch_semanticscholar_authors_for_doi(doi: str) -> list:
    """
    Fetches authors list from Semantic Scholar for a DOI using local cache.
    """
    if not doi or pd.isna(doi):
        return []
    clean_doi = str(doi).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
    if not clean_doi:
        return []

    cache = load_ss_authors_cache()
    if clean_doi in cache:
        return cache[clean_doi]

    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{clean_doi}?fields=title,authors,authors.name,authors.authorId"
    headers = {'User-Agent': 'mailto:pedro.alexandre@inf.ufrgs.br'}
    try:
        time.sleep(1.0)
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            authors = data.get('authors', [])
            cache[clean_doi] = authors
            save_ss_authors_cache(cache)
            return authors
    except Exception:
        pass
    return []


def fetch_openalex_authorships_batch(dois: list) -> dict:
    """
    Fetches OpenAlex authorships for a list of DOIs in polite batches, using local persistent cache.
    Also pre-fetches OpenAlex author entities (for alternate_names) in polite background batches.
    """
    if not dois:
        return {}
    clean_map = {}
    for d in dois:
        if pd.notna(d) and str(d).strip() and str(d).strip().lower() != 'nan':
            clean_d = str(d).strip().replace("https://doi.org/", "").replace("doi:", "").lower()
            clean_map[clean_d] = str(d).strip()

    if not clean_map:
        return {}

    cache = load_oa_authors_cache()
    needed = [cd for cd in clean_map.keys() if cd not in cache]

    if needed:
        try:
            from core.enrichment import _openalex_get_with_failover, ApiQuotaExceededError
        except Exception:
            _openalex_get_with_failover = None
            ApiQuotaExceededError = RuntimeError

        headers = {'User-Agent': 'mailto:pedro.alexandre@inf.ufrgs.br'}
        batch_size = 50
        author_ids_to_fetch = []
        for i in range(0, len(needed), batch_size):
            batch = needed[i:i+batch_size]
            filter_str = "doi:" + "|".join(batch)
            url = f"https://api.openalex.org/works?filter={filter_str}&per-page={batch_size}"
            try:
                if _openalex_get_with_failover is not None:
                    resp = _openalex_get_with_failover(
                        url,
                        timeout=12,
                        label="OpenAlex authorships batch",
                        min_sleep=0.5,
                    )
                else:
                    time.sleep(0.5)
                    resp = requests.get(url, headers=headers, timeout=12)
                if resp is not None and resp.status_code == 200:
                    data = resp.json()
                    for work in data.get('results', []):
                        work_doi = work.get('doi')
                        if work_doi:
                            w_clean = str(work_doi).replace("https://doi.org/", "").replace("doi:", "").lower()
                            authorships = work.get('authorships', [])
                            cache[w_clean] = {
                                'title': work.get('title', ''),
                                'authorships': authorships
                            }
                            for auth in authorships:
                                aid = auth.get('author', {}).get('id')
                                if aid:
                                    author_ids_to_fetch.append(aid)
            except ApiQuotaExceededError:
                raise
            except Exception:
                pass
        save_oa_authors_cache(cache)

        if author_ids_to_fetch:
            fetch_openalex_author_entities_batch(author_ids_to_fetch)

    res = {}
    for cd, raw_d in clean_map.items():
        if cd in cache:
            res[raw_d] = cache[cd]
            res[cd] = cache[cd]
    return res


def disambiguate_paper_authors(
    raw_author_list: list, 
    oa_authorships: list = None,
    ss_authors: list = None,
    cr_authors: list = None
) -> tuple:
    """
    Selectively matches and resolves initialed authors in a bunched author list
    using a multi-tier resolution hierarchy:
      1. ORCID Public Profile (Direct from researcher)
      2. OpenAlex Primary Display Name
      3. OpenAlex Alternate Names (display_name_alternatives from author entity)
      4. Semantic Scholar AI Author Profiles (AER)
      5. Crossref Authors (given + family)
    
    CRITICAL: Authors that are already full names without initials are preserved
    completely untouched. Only initialed tokens are substituted.
    
    Returns (resolved_authors_list, was_any_enriched).
    """
    if not raw_author_list:
        return [], False

    oa_authorships = oa_authorships or []
    ss_authors = ss_authors or []
    cr_authors = cr_authors or []

    # Load entity cache for OpenAlex alternate names
    oa_entity_cache = load_oa_author_entities_cache()

    # Load manual overrides if any exist for the active project
    try:
        from utils.project_manager import get_manual_author_overrides
        manual_overrides = get_manual_author_overrides()
    except Exception:
        manual_overrides = {}

    # Pre-parse OpenAlex candidates
    oa_candidates = []
    for auth in (oa_authorships or []):
        if not isinstance(auth, dict):
            continue
        auth_obj = auth.get('author') or {}
        if not isinstance(auth_obj, dict):
            auth_obj = {}
        disp_name = clean_author_text(auth_obj.get('display_name') or '')
        aid = str(auth_obj.get('id') or '').replace("https://openalex.org/", "").strip()
        orcid = auth_obj.get('orcid') or auth.get('raw_orcid')
        raw_oa = clean_author_text(auth.get('raw_author_name') or '')

        if disp_name or raw_oa:
            oa_f, oa_l, oa_init = extract_name_parts(disp_name or raw_oa)
            oa_candidates.append({
                'display_name': disp_name,
                'raw_oa': raw_oa,
                'author_id': aid,
                'orcid': orcid,
                'first_name': oa_f,
                'last_name': oa_l,
                'is_initial': oa_init
            })

    # Pre-parse Semantic Scholar candidates
    ss_candidates = []
    for ssa in (ss_authors or []):
        if not isinstance(ssa, dict):
            continue
        name = clean_author_text(ssa.get('name') or '')
        if name:
            sf, sl, sinit = extract_name_parts(name)
            ss_candidates.append({
                'name': name,
                'first_name': sf,
                'last_name': sl,
                'is_initial': sinit
            })

    # Pre-parse Crossref candidates
    cr_candidates = []
    for cra in (cr_authors or []):
        if not isinstance(cra, dict):
            continue
        cg = clean_author_text(cra.get('given') or '')
        cf = clean_author_text(cra.get('family') or '')
        if cf:
            cr_name = f"{cg} {cf}".strip()
            cr_f, cr_l, cr_init = extract_name_parts(cr_name)
            cr_candidates.append({
                'name': cr_name,
                'given': cg,
                'family': cf,
                'first_name': cr_f,
                'last_name': cr_l,
                'is_initial': cr_init
            })

    resolved = []
    used_oa_indices = set()
    any_enriched = False

    for full_a_name in raw_author_list:
        raw_clean = clean_author_text(full_a_name)
        
        # Check Manual Overrides first
        if manual_overrides and (raw_clean in manual_overrides or full_a_name.strip() in manual_overrides):
            override_val = manual_overrides.get(raw_clean) or manual_overrides.get(full_a_name.strip())
            of, ol, oinit = extract_name_parts(override_val)
            resolved.append({
                'full_name': override_val,
                'first_name': of,
                'last_name': ol,
                'is_initial': oinit,
                'was_enriched': True,
                'provenance': 'Manual User Override'
            })
            any_enriched = True
            continue

        raw_f, raw_l, raw_init = extract_name_parts(full_a_name)

        # Rule 1: Already full name without initials -> KEEP AS-IS in Western format!
        if not raw_init and raw_f:
            std_full = standardize_author_name(full_a_name)
            resolved.append({
                'full_name': std_full if std_full else (raw_clean if raw_clean else full_a_name.strip()),
                'first_name': raw_f,
                'last_name': raw_l,
                'is_initial': False,
                'was_enriched': False,
                'provenance': 'Original Full Name'
            })
            continue

        resolved_match = None
        provenance = None
        matched_oa_idx = -1
        norm_raw_last = norm_surname(raw_l)

        # Search in OpenAlex candidates
        for i, cand in enumerate(oa_candidates):
            if i in used_oa_indices:
                continue

            norm_cand_last = norm_surname(cand['last_name'])
            norm_cand_full = norm_surname(cand['display_name'])

            if not norm_raw_last:
                continue

            surname_match = (norm_cand_last == norm_raw_last) or (norm_raw_last in norm_cand_full)
            if not surname_match:
                continue

            # Check initial alignment if present
            first_init_char = raw_f.strip()[0].upper() if raw_f else None
            cand_first_char = cand['first_name'][0].upper() if cand['first_name'] else None

            if first_init_char and cand_first_char and first_init_char != cand_first_char:
                continue

            # Match candidate found! Apply zero-network checks BEFORE slow external API calls:
            cand_orcid = cand.get('orcid')
            orcid_cache = load_orcid_cache()

            def _extract_full_orcid_name(profile: dict) -> str | None:
                if not profile:
                    return None
                g = profile.get('given_name')
                f = profile.get('family_name')
                c = profile.get('credit_name')
                if c and not author_has_initials(c):
                    return clean_author_text(c)
                if g and f and not author_has_initials(g):
                    return clean_author_text(f"{g} {f}".strip())
                return None

            # 1a. Cached ORCID Hit (zero network cost)
            clean_cand_orcid = _clean_orcid_id(cand_orcid)
            if clean_cand_orcid and clean_cand_orcid in orcid_cache:
                orcid_name = _extract_full_orcid_name(orcid_cache.get(clean_cand_orcid))
                if orcid_name:
                    resolved_match = orcid_name
                    provenance = f"ORCID ({cand_orcid})"
                    matched_oa_idx = i
                    break

            # 2. OpenAlex Display Name (already full name -> skip expensive ORCID HTTP call!)
            if not cand['is_initial'] and cand['first_name'] and len(cand['first_name'].rstrip('.')) > 1:
                resolved_match = clean_author_text(cand['display_name'])
                provenance = "OpenAlex Display Name"
                matched_oa_idx = i
                break

            # 2b. Live ORCID fallback ONLY when OpenAlex Display Name still has initials
            if cand_orcid:
                orcid_name = _extract_full_orcid_name(fetch_orcid_author_profile(cand_orcid))
                if orcid_name:
                    resolved_match = orcid_name
                    provenance = f"ORCID ({cand_orcid})"
                    matched_oa_idx = i
                    break

            # 3. OpenAlex Alternate Names (display_name_alternatives)
            cand_aid = cand.get('author_id')
            if cand_aid:
                if cand_aid not in oa_entity_cache:
                    # Batch-fetch all uncached author IDs across this paper's candidates in one call
                    paper_missing_aids = [
                        c.get('author_id') for c in oa_candidates
                        if c.get('author_id') and c.get('author_id') not in oa_entity_cache
                    ]
                    try:
                        oa_entity_cache.update(fetch_openalex_author_entities_batch(paper_missing_aids or [cand_aid]))
                    except Exception:
                        # If OpenAlex quota is exhausted mid-run, fall through gracefully to Semantic Scholar / Crossref
                        pass
                entity_info = oa_entity_cache.get(cand_aid)
                if isinstance(entity_info, dict) and entity_info:
                    # Look through cached/already-fetched alternatives before calling ORCID
                    for alt in (entity_info.get('display_name_alternatives') or []):
                        if not alt:
                            continue
                        alt_clean = clean_author_text(alt)
                        alt_f, alt_l, alt_init = extract_name_parts(alt_clean)
                        if not alt_init and alt_f and len(alt_f) > 1:
                            norm_alt_l = norm_surname(alt_l)
                            norm_alt_full = norm_surname(alt_clean)
                            if (norm_alt_l == norm_raw_last or norm_raw_last in norm_alt_full):
                                if not first_init_char or (alt_f[0].upper() == first_init_char):
                                    resolved_match = alt_clean
                                    provenance = "OpenAlex Alternate Names"
                                    matched_oa_idx = i
                                    break
                    if resolved_match:
                        break

                    # Fall back to ORCID from author entity only if alternatives didn't resolve it
                    ent_orcid = entity_info.get('orcid')
                    if ent_orcid and not cand_orcid:
                        orcid_name = _extract_full_orcid_name(fetch_orcid_author_profile(ent_orcid))
                        if orcid_name:
                            resolved_match = orcid_name
                            provenance = f"ORCID ({ent_orcid})"
                            matched_oa_idx = i
                            break
            if resolved_match:
                break

        # 4. Semantic Scholar AER Fallback
        if not resolved_match and ss_candidates and raw_l and norm_raw_last:
            first_init_char = raw_f.strip()[0].upper() if raw_f else None
            for ssc in ss_candidates:
                if not ssc['is_initial'] and ssc['first_name']:
                    norm_ssc_last = norm_surname(ssc['last_name'])
                    norm_ssc_full = norm_surname(ssc['name'])
                    if (norm_ssc_last == norm_raw_last or norm_raw_last in norm_ssc_full):
                        if not first_init_char or (ssc['first_name'][0].upper() == first_init_char):
                            resolved_match = clean_author_text(ssc['name'])
                            provenance = "Semantic Scholar"
                            break

        # 5. Crossref Fallback
        if not resolved_match and cr_candidates and raw_l and norm_raw_last:
            first_init_char = raw_f.strip()[0].upper() if raw_f else None
            for crc in cr_candidates:
                if not crc['is_initial'] and crc['first_name']:
                    norm_crc_last = norm_surname(crc['last_name'])
                    norm_crc_full = norm_surname(crc['name'])
                    if (norm_crc_last == norm_raw_last or norm_raw_last in norm_crc_full):
                        if not first_init_char or (crc['first_name'][0].upper() == first_init_char):
                            resolved_match = clean_author_text(crc['name'])
                            provenance = "Crossref"
                            break

        if resolved_match:
            if matched_oa_idx >= 0:
                used_oa_indices.add(matched_oa_idx)
            any_enriched = True
            rf, rl, _ = extract_name_parts(resolved_match)
            resolved.append({
                'full_name': resolved_match,
                'first_name': rf,
                'last_name': rl,
                'is_initial': False,
                'was_enriched': True,
                'provenance': provenance
            })
        else:
            # If unresolved initialed author, format in natural Western order: "Initials Surname" (e.g. "K Cosic", "F Denton", "DW O'Neill")
            std_fallback = standardize_author_name(full_a_name)
            fallback_full = std_fallback if std_fallback else (f"{raw_f} {raw_l}".strip() if (raw_init and raw_f and raw_l) else (raw_clean if raw_clean else full_a_name.strip()))
            resolved.append({
                'full_name': fallback_full,
                'first_name': raw_f,
                'last_name': raw_l,
                'is_initial': raw_init,
                'was_enriched': False,
                'provenance': 'None'
            })

    return resolved, any_enriched

