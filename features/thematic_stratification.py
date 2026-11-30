import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
warnings.filterwarnings("ignore", message=".*tf.reset_default_graph.*")
warnings.filterwarnings("ignore", message=".*oneDNN.*")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._headers").setLevel(logging.ERROR)
try:
    from huggingface_hub.utils import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import streamlit as st
import pandas as pd
import copy
import json
import threading
import time
import datetime
from utils.formatters import format_duration, clean_year_value
from sklearn.feature_extraction.text import CountVectorizer
from lib.topic_modeling import (
    preprocess_for_gsdmm, run_bertopic, run_gsdmm,
    parse_boolean_theme_query, evaluate_negative_query_contamination,
    align_topics, assign_unified_topics, extract_cluster_medoids,
    calculate_callon_metrics, calculate_temporal_trends, calculate_cluster_quality_metrics,
    calculate_academic_benchmark_metrics, generate_intrusion_audit_tasks,
    generate_topic_name, generate_batch_topic_names, run_qualitative_llm_audit,
    translate_text_batch_genai,
    sanitize_api_key, validate_key_for_provider,
    get_last_genai_error, clear_last_genai_error, render_genai_error_card,
    check_or_pull_ollama_model
)
import re
import hashlib
import string
import nltk
from nltk.corpus import stopwords
from utils.project_manager import get_global_cache_dir, save_project_file, format_timestamped_filename, get_timestamp_str, open_project_folder, get_active_project_name
from utils.exports import render_project_saved_notice, _save_export_on_click

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRANSLATION_CACHE_FILE = os.path.join(_PROJECT_ROOT, "utils", "cache", "translation_cache.json")
_CACHE_IO_LOCK = threading.Lock()


def load_translation_cache() -> dict:
    """Loads previously translated texts from disk."""
    with _CACHE_IO_LOCK:
        if os.path.exists(TRANSLATION_CACHE_FILE):
            try:
                with open(TRANSLATION_CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        # Filter out any accidental error boilerplate that might have slipped into cache previously
                        return {k: v for k, v in data.items() if v and not is_error_boilerplate(v)}
            except Exception:
                pass
        return {}


def save_translation_cache(cache: dict):
    """Saves translation cache atomically to disk via temporary file + os.replace."""
    with _CACHE_IO_LOCK:
        tmp_file = f"{TRANSLATION_CACHE_FILE}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            os.makedirs(os.path.dirname(TRANSLATION_CACHE_FILE), exist_ok=True)
            # Final sanity check: ensure no error boilerplate is ever saved to disk
            clean_cache = {k: v for k, v in cache.items() if v and not is_error_boilerplate(v)}
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(clean_cache, f, ensure_ascii=False, indent=2)
                f.flush()
            os.replace(tmp_file, TRANSLATION_CACHE_FILE)
        except Exception:
            pass
        finally:
            try:
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)
            except Exception:
                pass

def is_error_boilerplate(text: str) -> bool:
    """Detects HTTP 500 error pages, quota limits, BPE repetition loops, or failure boilerplate."""
    if not text or not isinstance(text, str):
        return False
    if "@@" in text:
        return True
    lower = text.lower()
    if "mainstremainst" in lower:
        return True
    if re.search(r"(.{4,20})\1{5,}", lower):
        return True
    patterns = [
        "error 500", "500. that", "that's an error", "thats an error", "internal server error",
        "server error", "please try again later", "that's all we know", "thats all we know",
        "error1500thats", "errorthere", "laterthats", "429 too many requests", "rate limit exceeded",
        "service unavailable", "bad gateway", "query length limit", "mymemory warning",
        "please select two distinct languages",
    ]
    return any(p in lower for p in patterns)

_EN_STOPS = None
_FOREIGN_STOPS = None
_NON_EN_LANG_TAGS = frozenset({
    "pt", "es", "fr", "por", "spa", "fra", "fre",
    "portuguese", "spanish", "french", "german", "de", "ger", "deu",
    "ita", "italian", "it", "nl", "nld", "dutch", "pl", "pol", "polish",
    "ru", "rus", "russian", "zh", "chi", "zho", "chinese", "ja", "jpn", "japanese",
    "ko", "kor", "korean", "ar", "ara", "arabic", "tr", "tur", "turkish",
    "ca", "cat", "cs", "ces", "ro", "ron", "hu", "hun", "sr", "gl", "hr", "no", "nor",
})
_EN_LANG_TAGS = frozenset({"en", "eng", "english"})
_ROMANCE_MARKERS = (
    'ção', 'ções', ' da ', ' do ', ' das ', ' dos ', ' de ', ' na ', ' no ',
    ' para ', ' com ', ' em ', ' el ', ' la ', ' los ', ' las ', ' und ', ' der ', ' die '
)
_EN_ACADEMIC_TERMS = frozenset({
    "science", "sciences", "research", "study", "studies", "analysis", "health",
    "medicine", "medical", "clinical", "educational", "management", "systems",
    "technology", "engineering", "development", "model", "models", "process",
    "learning", "computer", "biology", "chemistry", "physics", "psychology",
    "economics", "geography", "mathematics", "history", "philosophy", "law", "policy",
    "care", "patient", "patients", "disease", "treatment", "therapy", "cell", "cells",
    "molecular", "review", "public", "environmental", "sustainable", "assessment",
    "method", "methods", "application", "applications", "network", "networks",
    "business", "financial", "market", "industry", "urban", "rural", "agriculture",
    "energy", "water", "food", "child", "children", "women", "nursing", "surgery",
    "infection", "syndrome", "disorder", "protein", "gene", "genetic", "chemical",
    "materials", "optical", "quantum", "software", "algorithm", "machine", "artificial",
    "knowledge", "teaching", "school", "university", "world", "wide", "web", "earth",
    "political", "retrieval", "library", "accounting", "statistics", "administration",
    "hypertension", "coronary", "heart", "ischemic", "myocardial", "infarction",
    "organic", "drug", "screening", "vesicles", "exosomes", "epidemiology",
    "healthcare", "planning", "spatial", "pedagogy", "agrarian", "humanities",
    "computational", "academic", "proceedings", "theory", "practice", "quality",
    "risk", "factors", "outcomes", "performance", "evaluation", "behavior",
    "behaviour", "language", "literature", "ecology", "climate", "change",
    "renewable", "deep", "neural", "classification", "prediction", "detection",
    "optimization", "framework", "earth", "sociology", "archaeology", "architecture",
    "pharmacology", "neuroscience", "genetics", "biochemistry", "immunology",
})
_EN_SUFFIXES = (
    "ing", "ings", "ness", "ship", "ships", "ity", "ities",
    "ology", "ologies", "ics", "ward", "wards", "ize", "ized", "izing",
)


_STOPWORD_LANGS = (
    'portuguese', 'spanish', 'french', 'german', 'italian',
    'dutch', 'hungarian', 'romanian', 'turkish', 'catalan',
    'norwegian', 'swedish', 'danish',
)


def _get_stopword_sets():
    global _EN_STOPS, _FOREIGN_STOPS
    if _EN_STOPS is not None:
        return _EN_STOPS, _FOREIGN_STOPS
    for ensure_download in (False, True):
        try:
            if ensure_download:
                nltk.download('stopwords', quiet=True)
            en = set(stopwords.words('english'))
            foreign = set()
            for lang in _STOPWORD_LANGS:
                try:
                    foreign.update(stopwords.words(lang))
                except Exception:
                    pass
            _EN_STOPS = en
            _FOREIGN_STOPS = foreign - en
            return _EN_STOPS, _FOREIGN_STOPS
        except Exception:
            continue
    _EN_STOPS, _FOREIGN_STOPS = set(), set()
    return _EN_STOPS, _FOREIGN_STOPS


def is_likely_english(text: str, lang_meta: str = "") -> bool:
    """
    Determines if text is already English using metadata and offline NLTK stopword + lexical analysis.
    Returns True if English (no translation needed), False if non-English.
    """
    lang_str = ""
    if lang_meta is not None and pd.notna(lang_meta):
        lang_str = str(lang_meta).strip().lower()
        if lang_str in _EN_LANG_TAGS:
            return True

    if not text or len(str(text).strip()) < 15:
        return lang_str not in _NON_EN_LANG_TAGS

    sample = str(text)[:1200]
    total_alpha = sum(1 for ch in sample if ch.isalpha())
    ascii_alpha = sum(1 for ch in sample if ch.isascii() and ch.isalpha())
    non_ascii_alpha = total_alpha - ascii_alpha
    if total_alpha > 0 and (ascii_alpha / total_alpha) < 0.80:
        return False

    en_stops, foreign_stops = _get_stopword_sets()

    clean = sample.lower()
    raw_tokens = [w.strip(string.punctuation + ";,.:()[]{}\"'") for w in clean.split()]
    words = [w for w in raw_tokens if w.isalpha() and len(w) > 1]
    if not words:
        return lang_str not in _NON_EN_LANG_TAGS

    en_count = sum(1 for w in words if w in en_stops)
    foreign_count = sum(1 for w in words if w in foreign_stops)
    marker_hits = sum(1 for m in _ROMANCE_MARKERS if m in clean)
    en_acad_hits = sum(
        1 for w in words
        if w.isascii() and (
            w in _EN_ACADEMIC_TERMS
            or (len(w) >= 5 and w.endswith(_EN_SUFFIXES))
        )
    )

    lead_segment = sample.split(';')[0]
    lead_words = [
        w.strip(string.punctuation + ",.:()[]{}\"'")
        for w in lead_segment.lower().split()
    ]
    lead_words = [w for w in lead_words if w.isalpha() and len(w) > 1]
    has_prose_abstract = len(lead_words) > 22

    if has_prose_abstract:
        if (
            en_count >= 5
            and en_count >= foreign_count * 2
            and marker_hits <= 2
            and (non_ascii_alpha / max(1, total_alpha)) < 0.03
        ):
            return True
        if lang_str in _NON_EN_LANG_TAGS or en_count < 4 or foreign_count > en_count or non_ascii_alpha >= 5:
            return False
    else:
        # Title + Keywords/Concepts only: treat as English when keywords/concepts are clearly English
        if en_acad_hits >= 2 and foreign_count <= 2 and marker_hits <= 2:
            return True

    if lang_str in _NON_EN_LANG_TAGS:
        if en_count >= 4 and en_count > foreign_count * 3 and marker_hits == 0 and (non_ascii_alpha / max(1, total_alpha)) < 0.03:
            return True
        return False

    if marker_hits >= 2 and en_count < 3:
        return False

    if foreign_count > en_count and foreign_count >= 2:
        return False

    return True


_ISO_LANG_MAP = {
    "es": "es", "spa": "es", "spanish": "es", "castilian": "es",
    "pt": "pt", "pb": "pt", "por": "pt", "portuguese": "pt", "pt-br": "pt", "pt-pt": "pt",
    "fr": "fr", "fre": "fr", "fra": "fr", "french": "fr",
    "de": "de", "ger": "de", "deu": "de", "german": "de",
    "it": "it", "ita": "it", "italian": "it",
    "pl": "pl", "pol": "pl", "polish": "pl",
    "ru": "ru", "rus": "ru", "russian": "ru",
    "uk": "uk", "ukr": "uk", "ukrainian": "uk",
    "ar": "ar", "ara": "ar", "arabic": "ar",
    "id": "id", "ind": "id", "indonesian": "id",
    "tr": "tr", "tur": "tr", "turkish": "tr",
    "ca": "ca", "cat": "ca", "catalan": "ca",
    "hu": "hu", "hun": "hu", "hungarian": "hu",
    "nl": "nl", "dut": "nl", "nld": "nl", "dutch": "nl",
    "cs": "cs", "cze": "cs", "ces": "cs", "czech": "cs",
    "ro": "ro", "rum": "ro", "ron": "ro", "romanian": "ro",
    "sv": "sv", "swe": "sv", "swedish": "sv",
    "da": "da", "dan": "da", "danish": "da",
    "no": "nb", "nor": "nb", "nb": "nb", "nob": "nb", "nn": "nb", "norwegian": "nb",
    "fi": "fi", "fin": "fi", "finnish": "fi",
    "el": "el", "gre": "el", "ell": "el", "greek": "el",
    "zh": "zh", "chi": "zh", "zho": "zh", "zh-cn": "zh", "zh-tw": "zt", "chinese": "zh",
    "ja": "ja", "jpn": "ja", "japanese": "ja",
    "ko": "ko", "kor": "ko", "korean": "ko",
    "fa": "fa", "per": "fa", "fas": "fa", "persian": "fa",
    "hi": "hi", "hin": "hi", "hindi": "hi",
    "he": "he", "heb": "he", "hebrew": "he", "iw": "he",
    "vi": "vi", "vie": "vi", "vietnamese": "vi",
    "th": "th", "tha": "th", "thai": "th",
    "sk": "sk", "slo": "sk", "slk": "sk", "slovak": "sk",
    "sl": "sl", "slv": "sl", "slovenian": "sl",
    "bg": "bg", "bul": "bg", "bulgarian": "bg",
    "et": "et", "est": "et", "estonian": "et",
    "lv": "lv", "lav": "lv", "latvian": "lv",
    "lt": "lt", "lit": "lt", "lithuanian": "lt",
    "sq": "sq", "alb": "sq", "sqi": "sq", "albanian": "sq",
    "az": "az", "aze": "az", "azerbaijani": "az",
    "eu": "eu", "baq": "eu", "eus": "eu", "basque": "eu",
    "bn": "bn", "ben": "bn", "bengali": "bn",
    "gl": "gl", "glg": "gl", "galician": "gl",
    "ms": "ms", "may": "ms", "msa": "ms", "malay": "ms",
    "tl": "tl", "tgl": "tl", "tagalog": "tl",
    "ur": "ur", "urd": "ur", "urdu": "ur",
    "en": "en", "eng": "en", "english": "en",
}

_LANGDETECT_SEEDED = False
LOCAL_OFFLINE_ENGINE_LABEL = "Local Offline (Argos Translate + langdetect)"


class _SafeProgress:
    """Thread/headless-safe wrapper around st.progress so CLI tests and Streamlit UI both stay clean."""

    def __init__(self, initial_text: str):
        self._bar = None
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            if get_script_run_ctx() is not None:
                self._bar = st.progress(0.0, text=initial_text)
        except Exception:
            self._bar = None

    def update(self, pct: float, text: str):
        if self._bar is not None:
            try:
                self._bar.progress(min(1.0, max(0.0, float(pct))), text=text)
            except Exception:
                pass

    def empty(self):
        if self._bar is not None:
            try:
                self._bar.empty()
            except Exception:
                pass


def _split_prose_and_english_keywords_tail(text: str) -> tuple[str, str]:
    """
    Separates a non-English Title + Abstract lead from an already-English semicolon-delimited
    Keywords/Concepts tail so only the non-English prose is sent through neural translation.
    """
    s = str(text or "").strip()
    if ";" not in s:
        return s, ""
    parts = [p.strip() for p in s.split(";") if p.strip()]
    if len(parts) < 4:
        return s, ""
    for start_idx in range(1, len(parts) - 2):
        tail_candidate = "; ".join(parts[start_idx:])
        lead_candidate = "; ".join(parts[:start_idx]).strip()
        if len(lead_candidate) < 15:
            continue
        has_non_ascii_alpha = any(ch.isalpha() and not ch.isascii() for ch in tail_candidate)
        if not has_non_ascii_alpha and is_likely_english(tail_candidate):
            return lead_candidate, tail_candidate
    return s, ""


_PT_STRONG_RE = re.compile(
    r"(?:ção|ções|nh|lh|[ãõ])\b|\b(?:não|são|pelos|pelas|após|através|saúde|educação|avaliação|revisão|produção|informação|aplicação|pesquisa|dados|foram|também)\b",
    re.IGNORECASE,
)
_ES_STRONG_RE = re.compile(
    r"(?:ción|ciones|ñ)\b|\b(?:los|las|del|una|más|también|estudios|investigación|evaluación|educación|información|aplicación|análisis|mediante|desarrollo|resultados|enfermedad|pacientes)\b",
    re.IGNORECASE,
)
_CONFUSED_ROMANCE_CODES = frozenset({"gl", "ca", "tl", "la", "eo", "eu", "ro", "ast", "oc", "an"})
_ABBREV_PROTECT_RE = re.compile(
    r"\b(et al|fig|tab|dr|prof|vol|no|pp|e\.g|i\.e|vs|cf)\.",
    flags=re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÀÇÜÑ0-9"(\[])')
_ARGOS_CT2_CACHE: dict[str, tuple] = {}
_ARGOS_LOCK = threading.Lock()


def _detect_source_lang_code(text: str, lang_meta: str = "") -> str:
    """
    Determines the 2-letter ISO language code using dataset metadata first,
    strong Portuguese/Spanish lexical disambiguation second, and seeded langdetect
    with false-positive guards (e.g. gl/ca/tl/la on short Romance titles) third.
    """
    global _LANGDETECT_SEEDED
    if lang_meta is not None and pd.notna(lang_meta):
        norm = str(lang_meta).strip().lower()
        if norm in _ISO_LANG_MAP:
            return _ISO_LANG_MAP[norm]
        base = norm.split("-")[0].split("_")[0]
        if base in _ISO_LANG_MAP:
            return _ISO_LANG_MAP[base]

    snippet = str(text or "").strip()[:800]
    if not snippet:
        return "es"

    pt_hits = len(_PT_STRONG_RE.findall(snippet))
    es_hits = len(_ES_STRONG_RE.findall(snippet))
    if pt_hits >= 2 and pt_hits > es_hits * 1.5:
        return "pt"
    if es_hits >= 2 and es_hits > pt_hits * 1.5:
        return "es"

    try:
        from langdetect import DetectorFactory, detect as _ld_detect
        if not _LANGDETECT_SEEDED:
            DetectorFactory.seed = 42
            _LANGDETECT_SEEDED = True
        detected = str(_ld_detect(snippet)).strip().lower()
        base = detected.split("-")[0].split("_")[0]
        if detected in _CONFUSED_ROMANCE_CODES or base in _CONFUSED_ROMANCE_CODES:
            return "pt" if pt_hits > es_hits else "es"
        if detected in _ISO_LANG_MAP:
            return _ISO_LANG_MAP[detected]
        if base in _ISO_LANG_MAP:
            return _ISO_LANG_MAP[base]
    except Exception:
        pass
    return "pt" if pt_hits > es_hits else "es"


def _clean_text_for_argos(text: str) -> str:
    """Strips control/null characters and normalizes excessive spacing while preserving sentence punctuation."""
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text or ""))
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def _split_academic_sentences(text: str) -> list[str]:
    """
    Fast rule-based academic sentence splitter replacing heavy Stanza SBD.
    Protects scientific abbreviations and subdivides segments > 420 chars on '; ' or ', '
    so every input fits well within CTranslate2 decoding bounds.
    """
    cleaned = _clean_text_for_argos(text)
    if not cleaned:
        return []

    sentinel = "\x01"
    segments: list[str] = []
    for para in cleaned.splitlines():
        para = para.strip()
        if not para:
            continue
        protected = _ABBREV_PROTECT_RE.sub(lambda m: f"{m.group(1)}{sentinel}", para)
        for sent in _SENT_SPLIT_RE.split(protected):
            restored = sent.replace(sentinel, ".").strip()
            if not restored:
                continue
            if len(restored) <= 420:
                segments.append(restored)
            else:
                # Sub-split long run-on sentences cleanly at clause boundaries
                sub_parts = re.split(r"(?<=[;,])\s+", restored)
                cur = ""
                for part in sub_parts:
                    if cur and (len(cur) + 1 + len(part)) > 420:
                        segments.append(cur.strip())
                        cur = part
                    else:
                        cur = f"{cur} {part}".strip() if cur else part
                if cur.strip():
                    if len(cur) <= 420:
                        segments.append(cur.strip())
                    else:
                        # Hard-wrap exceptionally long unpunctuated spans on word boundaries
                        words = cur.split()
                        buf = ""
                        for w in words:
                            if buf and (len(buf) + 1 + len(w)) > 400:
                                segments.append(buf)
                                buf = w
                            else:
                                buf = f"{buf} {w}".strip() if buf else w
                        if buf:
                            segments.append(buf)
    return segments


def _get_argos_translators(needed_lang_codes: set[str], progress_bar: _SafeProgress = None) -> dict:
    """
    Ensures Argos Translate language models (<src> -> 'en') are installed locally
    and returns cached direct CTranslate2 Translator handles per source language code.
    Forces compute_type='default' because 'auto' triggers a CTranslate2 repetition loop on BPE models (e.g., es -> en).
    """
    os.environ.setdefault("ARGOS_COMPUTE_TYPE", "default")
    import argostranslate.package as argos_pkg
    import argostranslate.settings as argos_settings
    import argostranslate.translate as argos_tr
    import ctranslate2

    with _ARGOS_LOCK:
        compute_updated = False
        if getattr(argos_settings, "compute_type", None) != "default":
            argos_settings.compute_type = "default"
            compute_updated = True

        target_langs = {lc for lc in needed_lang_codes if lc and lc != "en"}
        if not target_langs:
            return {}

        aliases = {"nb": "no", "no": "nb", "zt": "zh", "he": "iw", "pb": "pt", "pt": "pb"}
        installed_pkgs = argos_pkg.get_installed_packages()
        pkg_by_from = {p.from_code: p for p in installed_pkgs if getattr(p, "to_code", None) == "en"}

        def _is_installed(lc: str) -> str | None:
            if lc in pkg_by_from:
                return lc
            alt = aliases.get(lc)
            if alt and alt in pkg_by_from:
                return alt
            return None

        missing_langs = [lc for lc in sorted(target_langs) if _is_installed(lc) is None]
        newly_installed = False
        if missing_langs:
            if progress_bar is not None:
                progress_bar.update(
                    0.0,
                    f"📦 Downloading local Argos Translate models ({', '.join(missing_langs)} → en)...",
                )
            try:
                argos_pkg.update_package_index()
                available = argos_pkg.get_available_packages()
                for idx, lc in enumerate(missing_langs):
                    pkg = next((p for p in available if p.from_code == lc and p.to_code == "en"), None)
                    if pkg is None and lc in aliases:
                        alt = aliases[lc]
                        pkg = next((p for p in available if p.from_code == alt and p.to_code == "en"), None)
                    if pkg is not None:
                        if progress_bar is not None:
                            progress_bar.update(
                                0.0,
                                f"📦 Installing local model ({idx + 1}/{len(missing_langs)}): {pkg.from_code} → en...",
                            )
                        dl_path = pkg.download()
                        argos_pkg.install_from_path(dl_path)
                        newly_installed = True
                if newly_installed:
                    installed_pkgs = argos_pkg.get_installed_packages()
                    pkg_by_from = {p.from_code: p for p in installed_pkgs if getattr(p, "to_code", None) == "en"}
            except Exception:
                pass

        def _repair_argos_bpe_package_configs() -> bool:
            """
            Repairs OPUS-MT BPE packages (e.g., es -> en v1.9) whose config.json specifies '<s>'
            instead of '</s>' even though '<s>' is absent from shared_vocabulary.json, which
            otherwise makes CTranslate2 >= 4.0 decode from <unk> into infinite repetition loops.
            """
            repaired = False
            try:
                for pkg in installed_pkgs:
                    bpe_path = pkg.package_path / "bpe.model"
                    cfg_path = pkg.package_path / "model" / "config.json"
                    if bpe_path.exists() and cfg_path.exists():
                        with open(cfg_path, "r", encoding="utf-8") as cf:
                            cfg = json.load(cf)
                        if cfg.get("decoder_start_token") != "</s>" or cfg.get("bos_token") != "</s>":
                            cfg["decoder_start_token"] = "</s>"
                            cfg["bos_token"] = "</s>"
                            with open(cfg_path, "w", encoding="utf-8") as cf:
                                json.dump(cfg, cf, indent=2)
                            repaired = True
            except Exception:
                pass
            return repaired

        config_repaired = _repair_argos_bpe_package_configs()
        if newly_installed or config_repaired or compute_updated:
            _ARGOS_CT2_CACHE.clear()
            try:
                argos_tr.installed_translates.clear()
                argos_tr.get_installed_languages.cache_clear()
            except Exception:
                pass

        intra_threads = max(2, (os.cpu_count() or 4) // 2)
        translators = {}
        for lc in sorted(target_langs):
            resolved_code = _is_installed(lc)
            if not resolved_code:
                continue
            if resolved_code in _ARGOS_CT2_CACHE:
                translators[lc] = _ARGOS_CT2_CACHE[resolved_code]
                continue
            pkg = pkg_by_from.get(resolved_code)
            if pkg is None:
                continue
            try:
                ct2_tr = ctranslate2.Translator(
                    str(pkg.package_path / "model"),
                    device="cpu",
                    inter_threads=2,
                    intra_threads=intra_threads,
                    compute_type="default",
                )
                fallback_tr = None
                try:
                    fallback_tr = argos_tr.get_translation_from_codes(resolved_code, "en")
                except Exception:
                    fallback_tr = None
                entry = (pkg, ct2_tr, fallback_tr)
                _ARGOS_CT2_CACHE[resolved_code] = entry
                translators[lc] = entry
            except Exception:
                try:
                    fallback_tr = argos_tr.get_translation_from_codes(resolved_code, "en")
                    if fallback_tr is not None:
                        entry = (pkg, None, fallback_tr)
                        _ARGOS_CT2_CACHE[resolved_code] = entry
                        translators[lc] = entry
                except Exception:
                    continue
        return translators


def _decode_ct2_tokens(pkg, hyp_tokens: list[str]) -> str:
    value = pkg.tokenizer.decode(hyp_tokens)
    t_prefix = getattr(pkg, "target_prefix", "") or ""
    if t_prefix and value.startswith(t_prefix):
        value = value[len(t_prefix):]
    return value.strip()


def _translate_single_doc_fallback(lang_entry, text: str) -> str:
    """Safe single-document fallback when a vectorized batch fails."""
    pkg, ct2_tr, fallback_tr = lang_entry
    cleaned = _clean_text_for_argos(text)
    if not cleaned:
        return ""
    if ct2_tr is not None:
        try:
            sents = _split_academic_sentences(cleaned)
            tokenized = []
            valid_idx = []
            out_sents = [""] * len(sents)
            for i, s in enumerate(sents):
                enc = pkg.tokenizer.encode(s)
                if enc:
                    tokenized.append(enc)
                    valid_idx.append(i)
                else:
                    out_sents[i] = s
            if tokenized:
                t_prefix = getattr(pkg, "target_prefix", "") or ""
                target_prefix = [[t_prefix]] * len(tokenized) if t_prefix else None
                res_list = ct2_tr.translate_batch(
                    tokenized,
                    target_prefix=target_prefix,
                    replace_unknowns=True,
                    max_batch_size=32,
                    batch_type="examples",
                    beam_size=1,
                    num_hypotheses=1,
                    length_penalty=0.2,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=4,
                    max_decoding_length=256,
                )
                for idx_pos, hyp in zip(valid_idx, res_list):
                    if hyp and getattr(hyp, "hypotheses", None):
                        out_sents[idx_pos] = _decode_ct2_tokens(pkg, hyp.hypotheses[0])
            joined = " ".join(s for s in out_sents if s).strip()
            if joined:
                return joined
        except Exception:
            pass
    if fallback_tr is not None:
        return str(fallback_tr.translate(cleaned) or "").strip()
    return ""


def _translate_batch_ct2(lang_entry, texts: list[str]) -> list[str]:
    """
    Translates a batch of documents in parallel via vectorized CTranslate2 inference
    without heavy Stanza sentence-boundary overhead.
    """
    if not texts:
        return []
    pkg, ct2_tr, fallback_tr = lang_entry
    if ct2_tr is None:
        return [
            (str(fallback_tr.translate(_clean_text_for_argos(t)) or "").strip() if fallback_tr is not None else "")
            for t in texts
        ]

    doc_sent_lists: list[list[str]] = []
    flat_tokens: list[list[str]] = []
    flat_coords: list[tuple[int, int]] = []

    for doc_i, t in enumerate(texts):
        sents = _split_academic_sentences(t)
        doc_sent_lists.append(list(sents))
        for sent_i, s in enumerate(sents):
            enc = pkg.tokenizer.encode(s)
            if enc:
                flat_tokens.append(enc)
                flat_coords.append((doc_i, sent_i))

    if not flat_tokens:
        return ["" for _ in texts]

    t_prefix = getattr(pkg, "target_prefix", "") or ""
    target_prefix = [[t_prefix]] * len(flat_tokens) if t_prefix else None

    try:
        results = ct2_tr.translate_batch(
            flat_tokens,
            target_prefix=target_prefix,
            replace_unknowns=True,
            max_batch_size=64,
            batch_type="examples",
            beam_size=1,
            num_hypotheses=1,
            length_penalty=0.2,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            max_decoding_length=256,
        )
        for (doc_i, sent_i), hyp in zip(flat_coords, results):
            if hyp and getattr(hyp, "hypotheses", None):
                doc_sent_lists[doc_i][sent_i] = _decode_ct2_tokens(pkg, hyp.hypotheses[0])
        return [" ".join(s for s in sents if s).strip() for sents in doc_sent_lists]
    except Exception:
        # Per-document recovery ensures one malformed document never drops an entire batch
        recovered_docs = []
        for t in texts:
            try:
                recovered_docs.append(_translate_single_doc_fallback(lang_entry, t))
            except Exception:
                recovered_docs.append("")
        return recovered_docs


def _run_argos_local_translation(
    unique_pending: dict,
    lang_meta_by_key: dict,
    cache: dict,
    english_skipped: int,
    cached_count: int,
    progress_bar: _SafeProgress = None,
) -> tuple[dict, set, int]:
    """
    Translates remaining uncached documents 100% locally offline using langdetect +
    vectorized CTranslate2/Argos inference. Saves atomic disk checkpoints every ~25 docs.
    """
    from collections import Counter

    raw_items = []
    for k, raw_text in unique_pending.items():
        prose_lead, tail_block = _split_prose_and_english_keywords_tail(raw_text)
        raw_meta = lang_meta_by_key.get(k, "")
        has_explicit_meta = False
        if raw_meta is not None and pd.notna(raw_meta):
            m_norm = str(raw_meta).strip().lower()
            m_base = m_norm.split("-")[0].split("_")[0]
            has_explicit_meta = (m_norm in _ISO_LANG_MAP) or (m_base in _ISO_LANG_MAP)
        src_lang = _detect_source_lang_code(prose_lead, raw_meta)
        raw_items.append((k, src_lang, prose_lead, tail_block, has_explicit_meta))

    lang_counts = Counter(item[1] for item in raw_items if item[1] and item[1] != "en")
    dominant_iberian = "pt" if lang_counts.get("pt", 0) > lang_counts.get("es", 0) else "es"
    core_romance_germanic = frozenset({"es", "pt", "fr", "de", "it", "en"})

    work_items = []
    for k, src_lang, prose_lead, tail_block, has_explicit_meta in raw_items:
        eff_lang = src_lang
        if (
            eff_lang != "en"
            and eff_lang not in core_romance_germanic
            and not has_explicit_meta
            and lang_counts.get(eff_lang, 0) < 3
        ):
            eff_lang = dominant_iberian
        work_items.append((k, eff_lang, prose_lead, tail_block))

    # Group contiguous items by source language for optimal vectorized batch locality
    work_items.sort(key=lambda x: x[1])
    needed_langs = {item[1] for item in work_items if item[1] and item[1] != "en"}
    translators = _get_argos_translators(needed_langs, progress_bar=progress_bar)
    fallback_tr_entry = translators.get(dominant_iberian) or translators.get("pt") or translators.get("es")

    total_unique = len(work_items)
    resolved_map = {}
    ok_keys = set()
    failed_unique_count = 0
    unsaved_updates = 0
    processed_count = 0
    t_loop_start = time.perf_counter()

    # Partition into contiguous same-language batches of up to 32 documents
    batch_size = 32
    chunks: list[tuple[str, list]] = []
    cur_lang = None
    cur_chunk: list = []
    for item in work_items:
        k, src_lang, prose_lead, tail_block = item
        if src_lang == "en":
            raw_text = unique_pending[k]
            resolved_map[k] = raw_text
            ok_keys.add(k)
            processed_count += 1
            continue
        if cur_lang != src_lang or len(cur_chunk) >= batch_size:
            if cur_chunk:
                chunks.append((cur_lang, cur_chunk))
            cur_lang = src_lang
            cur_chunk = [item]
        else:
            cur_chunk.append(item)
    if cur_chunk:
        chunks.append((cur_lang, cur_chunk))

    translated_docs_done = 0
    try:
        for src_lang, chunk in chunks:
            tr_entry = translators.get(src_lang) or fallback_tr_entry
            if tr_entry is None:
                for k, _, _, _ in chunk:
                    resolved_map[k] = unique_pending[k]
                    failed_unique_count += 1
                    processed_count += 1
                continue

            leads = [prose_lead[:1800] for _, _, prose_lead, _ in chunk]
            trans_leads = _translate_batch_ct2(tr_entry, leads)

            for (k, _, _, tail_block), trans_lead in zip(chunk, trans_leads):
                raw_text = unique_pending[k]
                trans_lead = str(trans_lead or "").strip()
                trans_full = f"{trans_lead}; {tail_block}" if (tail_block and trans_lead) else trans_lead
                if trans_full and not is_error_boilerplate(trans_full):
                    resolved_map[k] = trans_full
                    ok_keys.add(k)
                    cache[k] = trans_full
                    unsaved_updates += 1
                else:
                    resolved_map[k] = raw_text
                    failed_unique_count += 1
                processed_count += 1
                translated_docs_done += 1

            if unsaved_updates >= 25:
                save_translation_cache(cache)
                unsaved_updates = 0

            if progress_bar is not None:
                elapsed = max(0.05, time.perf_counter() - t_loop_start)
                rate = translated_docs_done / elapsed
                rem = max(0, total_unique - processed_count)
                eta_s = rem / rate if rate > 0.05 else 0.0
                progress_bar.update(
                    processed_count / max(1, total_unique),
                    (
                        f"Offline Vectorized Translation ({src_lang} → en)... "
                        f"{processed_count:,}/{total_unique:,} | {rate:.1f} docs/s | "
                        f"ETA {format_duration(eta_s)} "
                        f"(EN skipped: {english_skipped:,}, Cached: {cached_count:,})"
                    ),
                )
    finally:
        if unsaved_updates > 0:
            save_translation_cache(cache)

    return resolved_map, ok_keys, failed_unique_count


def _translate_corpus_documents(
    doc_list: list,
    lang_list: list = None,
    force_all_translation: bool = False,
    translation_mode: str = LOCAL_OFFLINE_ENGINE_LABEL,
    api_key: str = "",
) -> dict:
    """
    Dual-mode translation engine with permanent MD5 disk caching:
      1. Optional Ephemeral API Batch Mode (Gemini, Groq, OpenAI, Anthropic, Ollama):
         translates in JSON batches, checkpoints after every batch, and pauses cleanly
         before topic modeling if an API rate/quota limit or error occurs.
      2. Unlimited Local Offline Mode (argostranslate + langdetect):
         automatically used when selected or when no API key is supplied.
    """
    cache = load_translation_cache()
    total_docs = len(doc_list)
    if lang_list is None:
        lang_list = [None] * total_docs

    translated_docs = [""] * total_docs
    english_skipped = 0
    cached_count = 0
    translated_count = 0
    unique_translated_count = 0
    failed_translation_count = 0

    def get_cache_key(txt: str) -> str:
        return hashlib.md5(txt.strip().encode("utf-8")).hexdigest()

    unique_pending = {}      # key -> raw_text
    lang_meta_by_key = {}    # key -> first seen lang_meta
    pending_indices = []     # (doc_idx, key, raw_text)

    for i, doc in enumerate(doc_list):
        raw_text = str(doc).strip()
        if not raw_text:
            translated_docs[i] = raw_text
            continue

        lang_meta = lang_list[i] if i < len(lang_list) else None
        key = get_cache_key(raw_text)

        if not force_all_translation and is_likely_english(raw_text, lang_meta):
            translated_docs[i] = raw_text
            english_skipped += 1
        elif key in cache and not is_error_boilerplate(cache[key]):
            translated_docs[i] = cache[key]
            cached_count += 1
        else:
            pending_indices.append((i, key, raw_text))
            if key not in unique_pending:
                unique_pending[key] = raw_text
                lang_meta_by_key[key] = lang_meta

    from lib.topic_modeling.genai import _sanitize_api_key
    clean_key, _ = _sanitize_api_key(api_key)
    use_api = (
        translation_mode != LOCAL_OFFLINE_ENGINE_LABEL
        and (bool(clean_key) or translation_mode == "Ollama (Local)")
    )
    effective_mode = translation_mode if use_api else LOCAL_OFFLINE_ENGINE_LABEL

    paused_on_api_limit = False
    error_info = None
    remaining_unique = 0

    if unique_pending:
        total_unique = len(unique_pending)
        progress_text = (
            f"Preparing translation ({effective_mode}) for {total_unique:,} unique documents "
            f"({english_skipped:,} English skipped, {cached_count:,} cached)..."
        )
        progress_bar = _SafeProgress(progress_text)
        resolved_map = {}
        ok_keys = set()

        try:
            if use_api:
                from collections import deque
                from concurrent.futures import ThreadPoolExecutor, as_completed

                # Dynamic character-budget batching: packs up to 15 docs or 10,000 chars per request
                # so short Title+Keyword records batch densely while long abstracts stay safely under output token limits.
                max_docs_per_batch = 15
                max_chars_per_batch = 10000
                batches = []
                cur_splits = {}
                cur_payload = {}
                cur_chars = 0

                for k, raw_val in unique_pending.items():
                    prose_lead, tail_block = _split_prose_and_english_keywords_tail(raw_val)
                    lead_clip = prose_lead[:1800]
                    item_chars = len(lead_clip)
                    if cur_payload and (
                        len(cur_payload) >= max_docs_per_batch
                        or (cur_chars + item_chars) > max_chars_per_batch
                    ):
                        batches.append((cur_splits, cur_payload))
                        cur_splits = {}
                        cur_payload = {}
                        cur_chars = 0
                    cur_splits[k] = (prose_lead, tail_block)
                    cur_payload[k] = lead_clip
                    cur_chars += item_chars

                if cur_payload:
                    batches.append((cur_splits, cur_payload))

                batch_queue = deque(batches)
                concurrency = 1  # Start at 1 to warm up & validate key; auto-scales up to 3 on clean responses
                retries_at_c1 = 0
                completed_batches_docs = 0

                def _exec_api_batch(b_splits, b_payload):
                    try:
                        b_trans, b_err = translate_text_batch_genai(
                            clean_key,
                            effective_mode,
                            b_payload,
                            temperature=0.0,
                        )
                        return b_splits, b_payload, b_trans, b_err
                    except Exception as ex:
                        from lib.topic_modeling.genai import parse_api_error
                        return b_splits, b_payload, {}, parse_api_error(ex)

                while batch_queue:
                    wave_items = []
                    for _ in range(min(concurrency, len(batch_queue))):
                        wave_items.append(batch_queue.popleft())

                    wave_results = []
                    if len(wave_items) == 1:
                        wave_results.append(_exec_api_batch(*wave_items[0]))
                    else:
                        with ThreadPoolExecutor(max_workers=len(wave_items)) as executor:
                            futs = [executor.submit(_exec_api_batch, sp, pl) for sp, pl in wave_items]
                            for fut in as_completed(futs):
                                wave_results.append(fut.result())

                    wave_had_error = None
                    retry_429_batches = []
                    any_saved = False

                    for b_splits, b_payload, b_trans, b_err in wave_results:
                        if b_trans:
                            for k, trans_lead in b_trans.items():
                                _, tail_block = b_splits[k]
                                trans_full = (
                                    f"{trans_lead.strip()}; {tail_block}"
                                    if (tail_block and trans_lead.strip())
                                    else trans_lead.strip()
                                )
                                if trans_full and not is_error_boilerplate(trans_full):
                                    resolved_map[k] = trans_full
                                    ok_keys.add(k)
                                    cache[k] = trans_full
                                    any_saved = True

                        if b_err is not None:
                            if b_err.get("code") == "429":
                                retry_429_batches.append((b_splits, b_payload))
                            if wave_had_error is None:
                                wave_had_error = b_err
                        else:
                            completed_batches_docs += len(b_payload)
                            for k in b_payload:
                                if k not in resolved_map:
                                    resolved_map[k] = unique_pending[k]

                    if any_saved:
                        save_translation_cache(cache)

                    if wave_had_error is not None:
                        is_rate_limit = wave_had_error.get("code") == "429"
                        can_backoff = is_rate_limit and (concurrency > 1 or retries_at_c1 < 1)
                        if can_backoff and retry_429_batches:
                            # Multiplicative decrease: step down to concurrency=1 and wait briefly for free-tier RPM bursts
                            for item in reversed(retry_429_batches):
                                batch_queue.appendleft(item)
                            if concurrency > 1:
                                concurrency = 1
                            else:
                                retries_at_c1 += 1
                            progress_bar.update(
                                len(ok_keys) / max(1, total_unique),
                                (
                                    f"API Rate-Limit Backoff ({effective_mode}) — stepping down to 1 worker "
                                    f"({len(ok_keys):,}/{total_unique:,} saved)..."
                                ),
                            )
                            time.sleep(4.0)
                            continue

                        paused_on_api_limit = True
                        error_info = wave_had_error
                        remaining_unique = max(0, total_unique - len(ok_keys))
                        break

                    # Additive increase: scale up to 3 parallel batch workers when paid/high-tier keys handle traffic cleanly
                    retries_at_c1 = 0
                    if concurrency < 3:
                        concurrency += 1

                    progress_bar.update(
                        min(total_unique, completed_batches_docs) / max(1, total_unique),
                        (
                            f"API Batch Translation ({effective_mode}, {concurrency}x)... "
                            f"{min(total_unique, completed_batches_docs):,}/{total_unique:,} "
                            f"(Saved: {len(ok_keys):,}, English skipped: {english_skipped:,}, Cached: {cached_count:,})"
                        ),
                    )
            else:
                resolved_map, ok_keys, failed_unique = _run_argos_local_translation(
                    unique_pending=unique_pending,
                    lang_meta_by_key=lang_meta_by_key,
                    cache=cache,
                    english_skipped=english_skipped,
                    cached_count=cached_count,
                    progress_bar=progress_bar,
                )
                remaining_unique = failed_unique
        finally:
            progress_bar.empty()

        for i, k, raw_text in pending_indices:
            translated_docs[i] = resolved_map.get(k, raw_text)
            if k in ok_keys:
                translated_count += 1
            else:
                failed_translation_count += 1
        unique_translated_count = len(ok_keys)

    return {
        "translated_docs": translated_docs,
        "translated_count": translated_count,
        "unique_translated_count": unique_translated_count,
        "failed_translation_count": failed_translation_count,
        "remaining_unique": remaining_unique,
        "english_skipped": english_skipped,
        "cached_count": cached_count,
        "paused_on_api_limit": paused_on_api_limit,
        "error_info": error_info,
        "mode_used": effective_mode,
    }


def _render_ephemeral_api_key_input(
    label: str,
    key_prefix: str,
    provider: str,
    help_text: str = "",
    disabled: bool = False,
    placeholder: str = "Paste API key here...",
) -> str:
    """
    Renders a memory-only API key input with an optional plain-text toggle so users can inspect
    submitted keys and immediately catch browser password-manager autofill or prefix mismatches.
    """
    show_plain = st.checkbox(
        "👁️ Show key in plain text (helps avoid browser password autofill)",
        value=False,
        key=f"{key_prefix}_show_plain",
        disabled=disabled,
    )
    raw_val = st.text_input(
        label,
        type="default" if show_plain else "password",
        key=key_prefix,
        disabled=disabled,
        placeholder=placeholder,
        help=help_text,
    )
    if not disabled and raw_val and raw_val.strip():
        clean_k, key_err = sanitize_api_key(raw_val)
        if key_err:
            st.warning(f"⚠️ **{key_err['category']}**: {key_err['message']}")
        else:
            mismatch = validate_key_for_provider(clean_k, provider)
            if mismatch:
                st.warning(f"⚠️ **{mismatch['category']}** — {mismatch['advice']}")
            elif clean_k and provider not in ("Ollama (Local)", "None") and not provider.startswith("Local Offline"):
                preview = f"{clean_k[:5]}...{clean_k[-4:]}" if len(clean_k) >= 12 else f"len={len(clean_k)}"
                st.caption(f"🔑 Active key verified for **{provider}**: `{preview}` ({len(clean_k)} chars, stored in RAM only).")
    return raw_val


def show(df):
    st.markdown("<h2 style='font-size: 24px; font-weight: 700; color: #1E293B;'><i class='bi bi-layers-half' style='color: #697aa2;'></i> Thematic Stratification</h2>", unsafe_allow_html=True)
    st.markdown("""
    A reproducible ensemble methodology integrating **semantic (BERTopic)** and 
    **probabilistic (GSDMM)** topic models through automatic topic alignment, 
    adaptive evaluation, and GenAI-assisted labeling.
    """)

    with st.expander("📐 Mathematical & Methodological Foundation"):
        st.markdown("""
        **Dual-Algorithm Ensemble Approach**
        This module employs a hybrid methodology to maximize topical coherence and diversity, specifically tailored for short or abstract texts.
        
        **1. BERTopic (Semantic Focus)**
        BERTopic [Grootendorst 2022] utilizes pre-trained transformer embeddings to capture deep semantic relationships. The algorithm operates in three main stages:
        *   **Embeddings**: Words are converted into high-dimensional vectors.
        *   **Dimensionality Reduction**: UMAP (Uniform Manifold Approximation and Projection) reduces the vector space while preserving local and global structures.
        *   **Clustering**: HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) clusters the dense regions.
        *   **Representation**: A class-based TF-IDF (c-TF-IDF) extracts the most representative words per cluster:
        $$ W_{t,c} = tf_{t,c} \\times \\log \\left(1 + \\frac{A}{f_t} \\right) $$
        where $tf_{t,c}$ is the frequency of term $t$ in class $c$, $A$ is the average number of words per class, and $f_t$ is the term's frequency across all classes.
        
        **2. GSDMM (Probabilistic Focus)**
        The Gibbs Sampling Dirichlet Multinomial Mixture (GSDMM) [Yin and Wang 2014] is a probabilistic algorithm based on the Bag of Words paradigm, optimized for short texts. It operates under the assumption that one document is generated by exactly one topic. The probability of document $d$ belonging to topic $k$ is:
        $$ P(z=k | d) \\propto \\frac{m_{k, \\neg d} + \\alpha}{D - 1 + K\\alpha} \\times \\frac{\\prod_{w \\in d} (n_{k,w, \\neg d} + \\beta)}{ \\prod_{i=1}^{|d|} (N_{k, \\neg d} + V\\beta + i - 1) } $$
        where $\\alpha$ and $\\beta$ are Dirichlet priors, $m_k$ is the number of documents in topic $k$, $n_{k,w}$ is the frequency of word $w$ in topic $k$, and $V$ is the vocabulary size.
        """)

    if df is None or df.empty:
        st.warning("Please load data in the Core Data Prep hub first.")
        return

    df = df.copy()

    # Tabs definition
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Configuration", 
        "Topic Explorer", 
        "Strategic Map", 
        "Temporal Trends",
        "Quality Evaluation"
    ], on_change="rerun")

    if tab1.open:
        with tab1:
            render_configuration_tab(df)
        
    if tab2.open:
        with tab2:
            render_topic_explorer(df)
        
    if tab3.open:
        with tab3:
            render_strategic_map(df)
        
    if tab4.open:
        with tab4:
            render_temporal_trends(df)
        
    if tab5.open:
        with tab5:
            render_quality(df)

def _restore_session_payload(data: dict, df: pd.DataFrame) -> bool:
    """Applies a serialized Stratification Session JSON dictionary onto session_state."""
    if len(data.get('topic_assignments', [])) != len(df):
        st.error(f"🚨 Dataset length mismatch! Uploaded file has {len(data.get('topic_assignments', []))} rows, but current dataset has {len(df)} rows. You cannot restore this session onto a different dataset.")
        return False

    df = df.copy()
    df['unified_topic'] = data['topic_assignments']
    df['topic_confidence'] = data['topic_confidences']
    df['secondary_topic'] = data['secondary_topics']
    df['is_consensus'] = data.get('is_consensus', [c >= 0.99 for c in data.get('topic_confidences', [])])
    st.session_state.ts_df = df

    def to_int_keys(d):
        return {int(k): v for k, v in d.items()}

    surviving_loaded = set(t for t in data.get('topic_assignments', []) if t != -1)
    loaded_mapping = to_int_keys(data.get('topic_mapping', {}))
    loaded_names = to_int_keys(data.get('topic_names', {}))

    if surviving_loaded:
        st.session_state.topic_mapping = {k: v for k, v in loaded_mapping.items() if k in surviving_loaded}
        st.session_state.topic_names = {k: v for k, v in loaded_names.items() if k in surviving_loaded}
    else:
        st.session_state.topic_mapping = loaded_mapping
        st.session_state.topic_names = loaded_names

    loaded_labeler = str(data.get('ts_labeler_provider') or 'Gemini (Saved Session)')
    st.session_state.ts_labeler_provider = loaded_labeler
    loaded_by_prov = data.get('topic_names_by_provider', {})
    if isinstance(loaded_by_prov, dict) and loaded_by_prov:
        st.session_state.topic_names_by_provider = {
            str(prov): to_int_keys(m) for prov, m in loaded_by_prov.items() if isinstance(m, dict)
        }
    elif st.session_state.topic_names:
        st.session_state.topic_names_by_provider = {
            loaded_labeler: copy.deepcopy(st.session_state.topic_names)
        }

    st.session_state.bert_words = to_int_keys(data.get('bert_words', {}))
    st.session_state.gsdmm_words = to_int_keys(data.get('gsdmm_words', {}))
    if data.get('bert_topics'):
        st.session_state.bert_topics = data['bert_topics']
    if data.get('gsdmm_topics'):
        st.session_state.gsdmm_topics = data['gsdmm_topics']
    if isinstance(data.get('ts_benchmark_summary'), list) and data['ts_benchmark_summary']:
        st.session_state.ts_benchmark_summary = pd.DataFrame(data['ts_benchmark_summary'])
    if 'bert_word_weights' in data:
        st.session_state.bert_word_weights = to_int_keys(data.get('bert_word_weights', {}))
    if 'gsdmm_word_weights' in data:
        st.session_state.gsdmm_word_weights = to_int_keys(data.get('gsdmm_word_weights', {}))
    if 'ts_medoid_indices' in data:
        st.session_state.ts_medoid_indices = to_int_keys(data.get('ts_medoid_indices', {}))
    if 'ts_global_theme_query' in data:
        st.session_state.ts_global_theme_query = data.get('ts_global_theme_query', '')
    return True


def render_configuration_tab(df):
    st.subheader("Ensemble Pipeline Configuration")

    sessions_dir = os.path.join(_PROJECT_ROOT, "Projects", get_active_project_name(), "sessions")
    saved_sess_files = []
    if os.path.exists(sessions_dir):
        saved_sess_files = sorted(
            [f for f in os.listdir(sessions_dir) if f.startswith("stratification_session") and f.endswith(".json")],
            reverse=True,
        )

    with st.expander("📥 Restore Previous Session", expanded=bool(saved_sess_files and 'ts_df' not in st.session_state)):
        if saved_sess_files:
            st.caption("Saved Stratification Sessions found inside this project (`sessions/`):")
            rs_c1, rs_c2 = st.columns([3, 1], vertical_alignment="bottom")
            with rs_c1:
                chosen_sess = st.selectbox(
                    "Project Session JSON:",
                    options=saved_sess_files,
                    key="ts_project_session_select",
                )
            with rs_c2:
                if st.button("Load Saved Project Session", type="primary", width="stretch", key="ts_load_project_sess_btn"):
                    try:
                        with open(os.path.join(sessions_dir, chosen_sess), "r", encoding="utf-8") as sf:
                            data = json.load(sf)
                        if _restore_session_payload(data, df):
                            st.success("Session Restored Successfully!")
                            time.sleep(0.5)
                            st.rerun()
                    except Exception as e:
                        st.error(f"Error restoring session: {e}")
            st.divider()

        st.write("Or upload a previously exported Stratification Session JSON to restore your AI names, keywords, and cluster assignments without re-running the ML pipeline.")
        uploaded_file = st.file_uploader("Upload Stratification Session JSON", type=["json"])

        if uploaded_file is not None:
            if st.button("Restore Session", type="primary"):
                try:
                    data = json.load(uploaded_file)
                    if _restore_session_payload(data, df):
                        st.success("Session Restored Successfully!")
                        time.sleep(0.5)
                        st.rerun()
                except Exception as e:
                    st.error(f"Error restoring session: {e}")
    
    
        
    st.divider()
    
    # Validation: Check for available text columns
    potential_cols = ["Title", "Abstract", "Keywords", "Concepts"]
    extra_candidates = [
        c for c in df.columns 
        if c not in potential_cols and any(k in c.lower() for k in ['abstract', 'keyword', 'summary', 'resumo', 'description'])
    ]
    all_candidate_cols = potential_cols + extra_candidates
    available_cols = [c for c in all_candidate_cols if c in df.columns]
    
    if not available_cols:
        st.error("**No text data found.** The thematic stratification requires text to analyze (e.g. Title, Abstract). Please go back to the **Core Data Prep** hub and run the Data Enrichment pipeline before continuing.")
        return
        
    # Check data density to warn the user if enrichment is needed
    stats = []
    populated_cols = []
    for c in available_cols:
        val_count = int(df[c].apply(
            lambda x: pd.notna(x) and str(x).strip() != '' and str(x).strip().lower() not in ('nan', '<na>', 'none', 'null')
        ).sum())
        pct_present = (val_count / len(df)) * 100 if len(df) > 0 else 0
        stats.append(f"- **{c}**: {pct_present:.1f}% populated ({val_count:,}/{len(df):,} records)")
        if val_count > 0:
            populated_cols.append(c)
        
    st.info("**Available Text Data:**\n" + "\n".join(stats) + "\n\n*Tip: If these numbers are low, topic quality will be degraded. Consider enriching your dataset in the Data Prep tab.*")
    
    if 'focus_topics' in st.session_state and len(st.session_state.focus_topics) > 0:
        st.warning("**Global Focus Mode Active.** You cannot run the Thematic Stratification pipeline while focused on a specific subset of topics. Please clear Focus Mode in the sidebar first.")
        st.button("Run Unified Ensemble", type="primary", disabled=True)
        return

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("#### 📄 Corpus & Preprocessing")
        default_candidates = [c for c in ["Title", "Abstract", "Keywords", "Concepts"] if c in populated_cols]
        if not default_candidates:
            default_candidates = [c for c in ["Title"] if c in available_cols]
        text_cols = st.multiselect(
            "Text Fields to Analyze",
            available_cols,
            default=default_candidates,
            help="Select text columns to concatenate for semantic and lexical topic models."
        )
        
        with st.expander("🧹 Data Cleaning & Filtering", expanded=True):
            filter_domain_stops = st.checkbox(
                "Filter Overrepresented Domain Keywords", 
                value=True, 
                help="Automatically identify and remove search terms that appear in too many documents across the corpus, preventing them from dominating the topics."
            )
            domain_max_df = st.slider(
                "Max Corpus Document Frequency", 
                min_value=0.20, 
                max_value=0.90, 
                value=0.50, 
                step=0.05, 
                format="%d%%",
                help="Terms appearing in more than this percentage of documents will be removed. Default is 50%."
            )
            st.caption("ℹ️ Automated cleaning is active: Section headers (*Background:*, *Methods:*, *Results:*, etc.), corrections, author affiliations, copyright blocks, and error dumps are scrubbed.")

        with st.expander("🧭 Global Corpus Theme / Boolean Query Context (Optional)", expanded=False):
            has_global_theme = st.checkbox(
                "Corpus shares an Overarching Global Theme / Search Query",
                value=bool(st.session_state.get("ts_global_theme_query", "")),
                help="Enable this ONLY when your dataset was collected around a single overarching theme (e.g., an SLR query). Leave disabled for general multi-topic journals."
            )
            global_theme_query = ""
            if has_global_theme:
                global_theme_query = st.text_input(
                    "Global Theme or Boolean Expression (`AND`, `OR`, `NOT`, parentheses `(...)`, `\"exact phrases\"`)",
                    value=st.session_state.get("ts_global_theme_query", ""),
                    placeholder='e.g. "artificial intelligence" AND ("business process management" OR "BPM") NOT "robotics"',
                    help="1) Neutralizes ubiquitous positive anchor terms during clustering so they do not merge 80% of papers into one mega-cluster (Monroe et al., 2008). 2) Penalizes out-of-scope 'NOT' terms. 3) Guides GenAI to label specific sub-specialties within the global theme (Pham et al., 2024)."
                )
                if global_theme_query.strip():
                    preview_parsed = parse_boolean_theme_query(global_theme_query)
                    pos_prev = ", ".join(preview_parsed.get("positive_phrases", [])) or "None"
                    neg_prev = ", ".join(preview_parsed.get("negative_phrases", [])) or "None"
                    st.caption(
                        f"**Parsed Boolean Prior:** 🎯 **Macro-Anchors (Neutralized & Sub-Framed):** `{pos_prev}` | "
                        f"🚫 **Exclusions (`NOT` Penalty):** `{neg_prev}`"
                    )
                
        with st.expander("🌐 Multilingual & Translation Pipeline", expanded=True):
            translation_mode = st.radio(
                "Translation Strategy",
                ["Disabled", "Selective (Non-English Only - Recommended)", "Force All Documents"],
                index=1,
                help="Selective mode automatically identifies non-English documents via metadata ('Language' column) and offline heuristics. English articles require 0 translation calls."
            )
            enable_translation = translation_mode != "Disabled"
            force_all_translation = translation_mode == "Force All Documents"

            translation_provider = LOCAL_OFFLINE_ENGINE_LABEL
            translation_api_key = ""
            if enable_translation:
                with st.expander("💡 Recommended Two-Stage Translation Strategy & LLaMA 3 (Groq Cloud / Local Ollama) Setup", expanded=False):
                    st.markdown(
                        "**Recommended Two-Stage Translation Strategy (Empirical Best Practice):**\n"
                        "1. **Smart English Filter & Permanent Atomic MD5 Cache:** English texts are skipped in milliseconds, and previously translated texts are reused immediately from `utils/cache/translation_cache.json`.\n"
                        "2. **Stage 1 — Local Offline (`Argos Translate + CTranslate2`, Recommended First):** Runs 100% locally in vectorized CPU batches with **zero quotas, zero API cost, and no keys needed** (resolves >99.9% of non-English texts).\n"
                        "3. **Stage 2 — Ephemeral API Key (Optional Residual Pass):** If a small residual document lacks an offline language pack, or you prefer cloud JSON batches, supply an ephemeral key (kept in RAM only; **never persisted to disk**). "
                        "If an API quota or key error occurs mid-run, completed batches remain safely saved in cache and the pipeline pauses before clustering, recommending fallback in order: **(1)** `argostranslate + CTranslate2`, **(2)** `Groq (LLaMA 3)`, and **(3)** other supported providers.\n\n"
                        "---\n"
                        "**Running LLaMA 3 (`Groq` vs. Local `Ollama`):**\n"
                        "- **Groq (`LLaMA 3.3 70B`) requires NO download and NO GPU:** it runs in the cloud with a 100% free API key (`gsk_...`) from [GroqCloud Console](https://console.groq.com/keys) (~30 seconds to create).\n"
                        "- **Want LLaMA 3 offline on your own PC?** Install [Ollama](https://ollama.com/download) and click the button below to pull `llama3` (~4.7 GB) locally."
                    )
                    ol_c1, ol_c2 = st.columns([1.2, 2])
                    with ol_c1:
                        if st.button("⬇️ Check / Download Local LLaMA 3 (Ollama)", key="btn_pull_ollama_trans"):
                            with st.spinner("Checking local Ollama & pulling `llama3` if installed..."):
                                st.session_state["ts_ollama_status_msg"] = check_or_pull_ollama_model("llama3", pull=True)
                    with ol_c2:
                        if st.session_state.get("ts_ollama_status_msg"):
                            ol_res = st.session_state["ts_ollama_status_msg"]
                            if ol_res.get("ok"):
                                st.success(ol_res.get("message", "Ollama `llama3` ready."))
                            else:
                                st.info(ol_res.get("message", ""))
                tr_c1, tr_c2 = st.columns([1, 2])
                with tr_c1:
                    translation_provider = st.selectbox(
                        "Translation Engine / Provider",
                        [
                            LOCAL_OFFLINE_ENGINE_LABEL,
                            "Groq (LLaMA 3)",
                            "Gemini",
                            "OpenAI",
                            "Anthropic (Claude)",
                            "Ollama (Local)",
                        ],
                        index=0,
                        key="ts_trans_provider",
                        help="Select Local Offline (Argos Translate + CTranslate2) first for unlimited local neural translation, or choose an LLM API provider.",
                    )
                with tr_c2:
                    key_disabled = translation_provider in (
                        LOCAL_OFFLINE_ENGINE_LABEL,
                        "Ollama (Local)",
                    )
                    translation_api_key = _render_ephemeral_api_key_input(
                        "Ephemeral API Key (Optional — never saved in app; leave empty for Local Offline)",
                        key_prefix="ts_trans_api_key",
                        provider=translation_provider,
                        disabled=key_disabled,
                        help_text="Never persisted to disk or logs. Leave blank to translate 100% locally with argostranslate + CTranslate2.",
                    )
                with st.expander("🤗 Optional Hugging Face Hub Token (`HF_TOKEN`) & Free API Keys", expanded=False):
                    hf_show_plain = st.checkbox(
                        "👁️ Show HF_TOKEN in plain text",
                        value=False,
                        key="ts_hf_token_show_plain",
                    )
                    hf_token_input = st.text_input(
                        "Optional Hugging Face Token (`HF_TOKEN` — leave blank for default keyless operation)",
                        type="default" if hf_show_plain else "password",
                        key="ts_hf_token",
                        placeholder="hf_... (optional)",
                        help="Optional: Enables authenticated Hugging Face Hub downloads for higher rate limits when downloading Sentence-BERT weights. Left empty by default during tests.",
                    )
                    if hf_token_input and hf_token_input.strip():
                        clean_hf = hf_token_input.strip().strip("\"'")
                        os.environ["HF_TOKEN"] = clean_hf
                        os.environ["HUGGING_FACE_HUB_TOKEN"] = clean_hf
                        os.environ.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
                        try:
                            import huggingface_hub.constants as _hf_const
                            _hf_const.HF_HUB_DISABLE_IMPLICIT_TOKEN = False
                        except Exception:
                            pass
                        st.caption(f"🤗 `HF_TOKEN` active in memory (`{clean_hf[:4]}...{clean_hf[-3:] if len(clean_hf) > 7 else ''}`, {len(clean_hf)} chars).")
                    else:
                        os.environ.pop("HF_TOKEN", None)
                        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
                        st.caption("ℹ️ Running without `HF_TOKEN` (default keyless mode; hub auth warnings suppressed).")
                    st.markdown(
                        "---\n"
                        "**Fallback & Free API Key Options:**\n"
                        "- **1st Choice (No Key Needed):** Keep **`Local Offline (Argos Translate + langdetect)`** (`CTranslate2`) selected for unlimited local translation.\n"
                        "- **2nd Choice (Groq LLaMA 3 — Free & Fast):** Visit [GroqCloud Keys](https://console.groq.com/keys) -> *Create API Key* (`gsk_...`).\n"
                        "- **3rd Choice (Other Providers):** [Google AI Studio Gemini](https://aistudio.google.com/) (`AQ....` / `AIza...`), [OpenAI](https://platform.openai.com/api-keys) (`sk-...`), [Anthropic](https://console.anthropic.com/) (`sk-ant-...`), or local `Ollama`."
                    )

            reuse_session_prep = st.checkbox(
                "Reuse cached preprocessing & translations from this session when corpus settings are unchanged",
                value=True,
                help="Skips re-running Phase 1 text cleaning and translation if the dataset, selected text columns, and cleaning settings have not changed during this session."
            )
            
    with col2:
        st.markdown("#### ⚙️ Topic Alignment & Ensemble Strategy")
        
        with st.expander("🎯 Strategy & Parameters", expanded=True):
            n_corpus = len(df)
            default_macro = 6
            max_macro = 12
            if n_corpus > 10000:
                default_macro = 12
                max_macro = 24
            elif n_corpus > 5000:
                default_macro = 10
                max_macro = 20
            elif n_corpus > 2000:
                default_macro = 8
                max_macro = 16

            strategy_options = [
                f"Consensus-Driven Macro Pillars ({default_macro - 1}–{default_macro + 2} Topics - Recommended)",
                "Auto-Discovery (High Granularity)",
                "Custom Target Topics"
            ]
            
            strategy = st.radio(
                "How should the ensemble determine the number of topics?",
                strategy_options,
                help=f"Consensus-Driven Macro Pillars uses hierarchical semantic reduction to merge micro-clusters into substantial, high-confidence research pillars (default: {default_macro} topics). Auto-Discovery allows HDBSCAN to discover many micro-clusters."
            )
            target_k = default_macro
            if strategy.startswith("Consensus-Driven Macro Pillars"):
                target_k = st.slider(
                    "Target Number of Consolidated Pillars", 
                    min_value=3, 
                    max_value=max_macro, 
                    value=default_macro, 
                    help="Consolidates the corpus into robust, cohesive macro-topics where BERTopic embeddings and GSDMM lexical keywords can be maximized for consensus."
                )
            elif strategy == "Custom Target Topics":
                target_k = st.slider("Target Number of Topics", min_value=2, max_value=30, value=6)
            else:
                target_k = None # Auto
                
            if n_corpus < 500:
                default_min_docs = max(2, int(0.025 * n_corpus))
            elif n_corpus < 2000:
                default_min_docs = max(12, int(0.015 * n_corpus))
            elif n_corpus < 5000:
                default_min_docs = max(30, int(0.01 * n_corpus))
            else:
                default_min_docs = max(50, int(0.005 * n_corpus))
                
            max_allowed_min = max(20, int(0.10 * n_corpus))
            min_cluster_docs = st.number_input(
                "Minimum Cluster Size (Documents)",
                min_value=2,
                max_value=max_allowed_min,
                value=default_min_docs,
                help=f"Topics/clusters with fewer documents than this threshold will be absorbed or pruned. Automatically scales with corpus size. Default is {default_min_docs} for {n_corpus} documents."
            )
            
            min_confidence = st.slider(
                "Minimum Topic Confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.05,
                help="Documents with an alignment confidence below this threshold will be marked as outliers (-1). Consensus=1.0, Leader Solo=0.82, Boundary=0.65. Default 0.50 retains all categorized documents while filtering pure outliers."
            )

        with st.expander("🧩 Phase 3: Mega-Cluster Breakdown", expanded=True):
            breakdown_mega_clusters = st.checkbox(
                "Enable Phase 3 Sub-Categorization", 
                value=True, 
                help="Automatically identify massive topics (>40% of corpus) and hierarchically sub-categorize them by temporarily freezing ubiquitous search terms."
            )
            mega_threshold = st.slider(
                "Mega-Cluster Trigger Threshold",
                min_value=0.25,
                max_value=0.60,
                value=0.40,
                step=0.05,
                format="%d%%",
                help="Topics containing more than this percentage of the total corpus will be partitioned into distinct sub-topics."
            )
            freeze_threshold = st.slider(
                "Ubiquitous Term Freeze Threshold",
                min_value=0.40,
                max_value=0.80,
                value=0.60,
                step=0.05,
                format="%d%%",
                help="Terms appearing in more than this percentage of the mega-cluster's documents will be temporarily frozen/scrubbed during sub-clustering."
            )

        with st.expander("🔬 Advanced Algorithmic & Reproducibility Settings (Optional)", expanded=False):
            st.caption("Literature-calibrated defaults are pre-configured for scientific `Title + Abstract + Keywords`. Unlock these controls for fine-grained experimentation.")
            adv_c1, adv_c2 = st.columns(2)
            with adv_c1:
                random_seed = st.number_input(
                    "Random Seed (Reproducibility)",
                    min_value=0,
                    max_value=999999,
                    value=42,
                    step=1,
                    help="Fixed seed for UMAP manifold projection and GSDMM collapsed Gibbs sampling (Default: 42)."
                )
                hdbscan_sel_label = st.selectbox(
                    "HDBSCAN Selection Method",
                    ["eom (Excess of Mass + Cap)", "leaf (Fine-Grained Homogeneous)"],
                    index=0,
                    help="'eom' with max_cluster_size cap captures macro-themes; 'leaf' extracts smaller, more uniform leaf clusters from the HDBSCAN tree (McInnes et al., 2017)."
                )
                hdbscan_selection_method = "leaf" if hdbscan_sel_label.startswith("leaf") else "eom"
                max_cluster_size_ratio = st.slider(
                    "HDBSCAN Max Cluster Cap",
                    min_value=0.15,
                    max_value=0.70,
                    value=0.35,
                    step=0.05,
                    format="%d%%",
                    help="Prevents HDBSCAN from collapsing the central density region into a single giant cluster exceeding this share of the corpus."
                )
                alignment_sim_threshold = st.slider(
                    "Min Alignment Similarity (θ_align)",
                    min_value=0.15,
                    max_value=0.75,
                    value=0.30,
                    step=0.05,
                    help="Minimum hybrid Document + Weighted-Lexical Overlap/Inclusion similarity required to merge a GSDMM cluster into a BERTopic leader. Overlap-based topic matching follows Greene et al. (2014) and Cobo et al. (2011); the 0.30 cut-off is a conservative engineering default (the literature gives no universal value) and should be examined with a sensitivity analysis."
                )
            with adv_c2:
                gsdmm_alpha = st.number_input(
                    "GSDMM Alpha (α - Popularity Prior)",
                    min_value=0.01,
                    max_value=1.00,
                    value=0.10,
                    step=0.05,
                    format="%.2f",
                    help="Dirichlet prior controlling cluster popularity (Yin & Wang, 2014; reference setting α=0.10). Lower values favour fewer, larger clusters."
                )
                gsdmm_beta = st.number_input(
                    "GSDMM Beta (β - Lexical Smoothing)",
                    min_value=0.01,
                    max_value=1.00,
                    value=0.10,
                    step=0.05,
                    format="%.2f",
                    help="Dirichlet prior for word smoothing (Yin & Wang, 2014; reference setting β=0.10). Lower values yield sharper, more distinctive clusters; higher values merge more. No validated optimum exists for Title + Abstract + Keywords, so tune with the Academic Benchmark if needed."
                )
                gsdmm_iters = st.slider(
                    "GSDMM Gibbs Iterations",
                    min_value=20,
                    max_value=100,
                    value=50,
                    step=5,
                    help="Number of collapsed Gibbs sampling sweeps (Default: 50)."
                )
                top_n_keywords = st.slider(
                    "Weighted Keywords per Model",
                    min_value=15,
                    max_value=40,
                    value=25,
                    step=5,
                    help="Number of top weighted keywords extracted from BERTopic (c-TF-IDF) and GSDMM (posterior relevance) for GenAI labeling and auditing."
                )

    st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
    abort_notice = st.session_state.pop("ts_trans_abort_notice", None)
    if abort_notice:
        st.info(abort_notice)

    run_clicked = st.button("🚀 Run Unified Ensemble Pipeline", type="primary", width="stretch")
    force_local_resume = bool(st.session_state.pop("ts_force_local_resume", False))
    force_api_resume = bool(st.session_state.pop("ts_force_api_resume", False))
    if run_clicked:
        st.session_state.pop("ts_translation_paused", None)
    paused_state = st.session_state.get("ts_translation_paused")

    if paused_state and not run_clicked and not force_local_resume and not force_api_resume:
        err_cat = (paused_state.get("error_info") or {}).get("category", "API Quota / Rate Limit Reached")
        st.warning(
            f"⏸️ **Translation Paused — {err_cat} ({paused_state.get('mode_used', 'API')})**\n\n"
            f"- **Completed & Saved to Permanent Cache:** `{paused_state.get('translated_count', 0):,}` new document(s) + "
            f"`{paused_state.get('cached_count', 0):,}` previously cached (`{paused_state.get('english_skipped', 0):,}` English skipped)\n"
            f"- **Remaining Uncached Non-English Documents:** `{paused_state.get('remaining_unique', 0):,}` unique text(s)\n\n"
            "Your topic modeling pipeline was paused **before clustering** so your topic clusters are not distorted by untranslated documents. "
            "Choose how to proceed:"
        )
        if paused_state.get("error_info"):
            render_genai_error_card(paused_state["error_info"])

        p_col1, p_col2, p_col3 = st.columns(3, gap="medium")
        with p_col1:
            if st.button(
                "🔄 1st: Continue with Local Offline (Argos Translate + CTranslate2)",
                type="primary",
                width="stretch",
                key="ts_btn_resume_local_trans",
            ):
                st.session_state["ts_force_local_resume"] = True
                st.session_state.pop("ts_translation_paused", None)
                st.session_state.pop("_ts_prep_sig", None)
                st.rerun()
        with p_col2:
            if st.button(
                "⚡ 2nd / 3rd: Retry with Groq or Other API Key",
                type="secondary",
                width="stretch",
                key="ts_btn_resume_api_trans",
            ):
                st.session_state["ts_force_api_resume"] = True
                st.session_state.pop("ts_translation_paused", None)
                st.session_state.pop("_ts_prep_sig", None)
                st.rerun()
        with p_col3:
            if st.button(
                "🛑 Abort Process",
                type="secondary",
                width="stretch",
                key="ts_btn_abort_paused_trans",
            ):
                st.session_state.pop("ts_translation_paused", None)
                st.session_state["ts_trans_abort_notice"] = (
                    f"🛑 Process aborted by user. All {paused_state.get('translated_count', 0):,} translation(s) "
                    "completed before the API limit remain safely saved in your local cache (`utils/cache/translation_cache.json`)."
                )
                st.rerun()

    if run_clicked or force_local_resume or force_api_resume:
        if not text_cols:
            st.error("Please select at least one text column.")
            return

        effective_enable_translation = enable_translation or force_local_resume or force_api_resume
        active_translation_provider = LOCAL_OFFLINE_ENGINE_LABEL if force_local_resume else translation_provider
        active_translation_api_key = "" if force_local_resume else translation_api_key

        if force_local_resume:
            st.info(f"🔄 Resuming remaining uncached documents with **{LOCAL_OFFLINE_ENGINE_LABEL}**...")
        elif force_api_resume:
            st.info(f"⚡ Resuming remaining uncached documents with **{active_translation_provider}**...")

        start_time = time.time()
        start_timestamp = datetime.datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')

        # Timing & Metrics Tracking
        t_trans_start = time.time()
        translated_count = 0
        unique_translated_count = 0
        failed_translation_count = 0
        english_skipped = 0
        cached_count = 0
        trans_duration = 0.0
        formatted_trans_duration = "0s (Disabled)"
        trans_engine_used = "Disabled" if not effective_enable_translation else active_translation_provider

        active_global_theme_str = global_theme_query.strip() if (has_global_theme and global_theme_query) else ""
        _current_prep_sig = (
            get_active_project_name(),
            len(df),
            tuple(text_cols),
            translation_mode,
            active_translation_provider if effective_enable_translation else "Disabled",
            bool(filter_domain_stops),
            float(domain_max_df),
            active_global_theme_str,
        )

        _has_valid_session_prep = (
            reuse_session_prep
            and not force_local_resume
            and st.session_state.get("_ts_prep_sig") == _current_prep_sig
            and isinstance(st.session_state.get("ts_docs"), list)
            and len(st.session_state.ts_docs) == len(df)
            and isinstance(st.session_state.get("ts_tokenized_docs"), list)
            and len(st.session_state.ts_tokenized_docs) == len(df)
        )

        if _has_valid_session_prep:
            sanitized_docs = st.session_state.ts_docs
            _prep_meta = st.session_state.get("_ts_prep_meta", {})
            st.session_state.ts_global_theme_query = active_global_theme_str
            parsed_theme = _prep_meta.get("parsed_theme", {})
            st.session_state.ts_parsed_theme = parsed_theme
            neg_contamination = _prep_meta.get("neg_contamination")
            extra_theme_stops = _prep_meta.get("extra_theme_stops", [])
            filtered_domain_stops = _prep_meta.get("filtered_domain_stops", [])
            translated_count = _prep_meta.get("translated_count", 0)
            unique_translated_count = _prep_meta.get("unique_translated_count", 0)
            failed_translation_count = _prep_meta.get("failed_translation_count", 0)
            english_skipped = _prep_meta.get("english_skipped", 0)
            cached_count = _prep_meta.get("cached_count", 0)
            trans_engine_used = _prep_meta.get("trans_engine_used", trans_engine_used)
            formatted_trans_duration = "0s (Session Cache Hit)"
            st.info("⚡ Reused preprocessed and translated corpus from current session cache.")
        else:
            with st.spinner("Preprocessing texts..."):
                # Concatenate selected columns
                docs = df[text_cols].fillna("").agg(" ".join, axis=1)

                if effective_enable_translation:
                    doc_list = docs.tolist()
                    lang_list = df['Language'].tolist() if 'Language' in df.columns else [None] * len(doc_list)
                    trans_res = _translate_corpus_documents(
                        doc_list,
                        lang_list,
                        force_all_translation=force_all_translation,
                        translation_mode=active_translation_provider,
                        api_key=active_translation_api_key,
                    )
                    translated_docs = trans_res["translated_docs"]
                    translated_count = trans_res["translated_count"]
                    unique_translated_count = trans_res["unique_translated_count"]
                    failed_translation_count = trans_res["failed_translation_count"]
                    english_skipped = trans_res["english_skipped"]
                    cached_count = trans_res["cached_count"]
                    trans_engine_used = trans_res.get("mode_used", active_translation_provider)

                    if trans_res.get("paused_on_api_limit"):
                        st.session_state["ts_translation_paused"] = {
                            "translated_count": translated_count,
                            "unique_translated_count": unique_translated_count,
                            "cached_count": cached_count,
                            "english_skipped": english_skipped,
                            "remaining_unique": trans_res.get("remaining_unique", failed_translation_count),
                            "error_info": trans_res.get("error_info"),
                            "mode_used": trans_engine_used,
                        }
                        st.session_state.pop("_ts_prep_sig", None)
                        st.rerun()

                    if failed_translation_count > 0:
                        st.warning(
                            f"⚠️ Completed translations ({trans_engine_used}): **{translated_count:,}** new + **{cached_count:,}** cached "
                            f"(**{english_skipped:,}** English skipped); **{failed_translation_count:,}** document(s) had no available offline pack and were kept in their original language."
                        )
                    elif translated_count > 0 or cached_count > 0:
                        st.toast(
                            f"Translation complete ({trans_engine_used}): {translated_count:,} translated, {cached_count:,} from cache, {english_skipped:,} skipped as English.",
                            icon="🌐"
                        )

                    docs = pd.Series(translated_docs)
                    t_trans_end = time.time()
                    trans_duration = t_trans_end - t_trans_start
                    formatted_trans_duration = format_duration(trans_duration)
                    if "execution_logs" not in st.session_state:
                        st.session_state.execution_logs = []
                    st.session_state.execution_logs.append(
                        f"[Thematic Stratification Translation] Strategy='{translation_mode}' | Engine='{trans_engine_used}' | "
                        f"Duration={formatted_trans_duration} | English skipped={english_skipped:,} | "
                        f"Cached={cached_count:,} | Translated={translated_count:,} ({unique_translated_count:,} unique) | "
                        f"Fallback/Unchanged={failed_translation_count:,}"
                    )
                else:
                    t_trans_end = time.time()
                    trans_duration = t_trans_end - t_trans_start
                    formatted_trans_duration = "0s (Disabled)"

                # Final Sanitize: scrub any existing web error boilerplate from text before sending to BERTopic/GSDMM
                def clean_document_text(text: str) -> str:
                    if not text or pd.isna(text):
                        return ""
                    s = str(text)

                    # Strip useless boilerplate
                    lower_s = s.strip().lower()
                    useless_phrases = [
                        "null", "dear editor", "the authors have nothing to report",
                        "no new data were created or analysed", "status: published", "graphical abstract"
                    ]
                    if lower_s in useless_phrases:
                        return ""

                    # Copyright blocks
                    s = re.sub(r'©\s*copyright\s+\d{4}.*?(?:\.|\Z)', '', s, flags=re.IGNORECASE)

                    # Correction notices
                    s = re.sub(r'A Correction on:.*?doi:\s*10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+', '', s, flags=re.IGNORECASE)
                    s = re.sub(r'A Correction on:.*?(?:\n|\Z)', '', s, flags=re.IGNORECASE)
                    s = re.sub(r'\[This corrects the article.*?\]\.?', '', s, flags=re.IGNORECASE)
                    s = re.sub(r'The original version of this article has been updated\.?', '', s, flags=re.IGNORECASE)

                    # Author blocks
                    s = re.sub(r'^.*?\(corresponding author\).*?(?:\n|\Z)', '', s, flags=re.IGNORECASE | re.MULTILINE)
                    s = re.sub(r'^[^;]*(?:MD|MSc|PhD|Dr\.)[^;]*;\s*', '', s, flags=re.IGNORECASE)

                    # Standard section headers
                    headers = [
                        r'abstract', r'background', r'objectives?', r'aims?', r'purpose',
                        r'methods?', r'results?', r'conclusions?', r'introduction'
                    ]
                    for h in headers:
                        s = re.sub(rf'\b{h}\s*[:\-]\s*', '', s, flags=re.IGNORECASE)
                        s = re.sub(rf'^{h}[\s\n\.]+', '', s, flags=re.IGNORECASE | re.MULTILINE)

                    # If the entire text or majority is just an HTTP 500 error page dump
                    if is_error_boilerplate(s):
                        # Strip out error boilerplate
                        s = re.sub(r'500\s*\.?\s*(?:That\'?s\s*an\s*error\.?)?', '', s, flags=re.IGNORECASE)
                        s = re.sub(r'There\s*was\s*an\s*error\.?', '', s, flags=re.IGNORECASE)
                        s = re.sub(r'Please\s*try\s*again\s*later\.?', '', s, flags=re.IGNORECASE)
                        s = re.sub(r'That\'?s\s*all\s*we\s*know\.?', '', s, flags=re.IGNORECASE)
                        s = re.sub(r'(?:internal\s*)?server\s*error\s*500', '', s, flags=re.IGNORECASE)
                        s = re.sub(r'error1500thats|errorthere|laterthats', '', s, flags=re.IGNORECASE)
                    return s.strip()

                sanitized_docs = [clean_document_text(d) for d in docs.tolist()]

                # Optional Global Corpus Theme / Boolean Query parsing & neutralization (Monroe et al., 2008)
                st.session_state.ts_global_theme_query = active_global_theme_str
                parsed_theme = parse_boolean_theme_query(active_global_theme_str) if active_global_theme_str else {}
                st.session_state.ts_parsed_theme = parsed_theme
                neg_contamination = evaluate_negative_query_contamination(sanitized_docs, parsed_theme) if parsed_theme else None
                extra_theme_stops = parsed_theme.get("neutralization_terms", []) if parsed_theme else []

                if active_global_theme_str and extra_theme_stops:
                    escaped_pos = [re.escape(p) for p in parsed_theme.get("positive_phrases", []) if len(p.split()) > 1]
                    if escaped_pos:
                        phrase_pat = re.compile(r'\b(' + '|'.join(escaped_pos) + r')\b', re.IGNORECASE)
                        sanitized_docs = [phrase_pat.sub('', d) for d in sanitized_docs]
                    st.info(
                        f"🧭 **Global Theme Prior Active:** Neutralized `{len(extra_theme_stops)}` macro-anchor terms "
                        f"({', '.join(extra_theme_stops[:8])}) to prevent mega-cluster collapse and enable sub-domain differentiation."
                    )

                filtered_domain_stops = []
                if filter_domain_stops and len(sanitized_docs) > 0:
                    try:
                        cv = CountVectorizer(stop_words='english', max_df=domain_max_df, min_df=1)
                        cv.fit(sanitized_docs)
                        domain_stopwords = cv.stop_words_
                        if domain_stopwords:
                            filtered_domain_stops = sorted(list(domain_stopwords))
                            escaped_stops = [re.escape(w) for w in filtered_domain_stops]
                            pattern = re.compile(r'\b(' + '|'.join(escaped_stops) + r')\b', re.IGNORECASE)
                            sanitized_docs = [pattern.sub('', d) for d in sanitized_docs]
                            st.info(f"🧹 Filtered {len(filtered_domain_stops)} overrepresented domain keywords (e.g. {', '.join(filtered_domain_stops[:10])}).")
                    except Exception:
                        pass

                # Standard docs for BERTopic
                st.session_state.ts_docs = sanitized_docs
                # Tokenized docs for GSDMM (with max_tf_per_doc=2 and global theme stopword neutralization)
                st.session_state.ts_tokenized_docs = preprocess_for_gsdmm(
                    st.session_state.ts_docs,
                    max_tf_per_doc=2,
                    extra_stopwords=extra_theme_stops
                )
                st.session_state._ts_prep_sig = _current_prep_sig
                st.session_state._ts_prep_meta = {
                    "parsed_theme": parsed_theme,
                    "neg_contamination": neg_contamination,
                    "extra_theme_stops": extra_theme_stops,
                    "filtered_domain_stops": filtered_domain_stops,
                    "translated_count": translated_count,
                    "unique_translated_count": unique_translated_count,
                    "failed_translation_count": failed_translation_count,
                    "english_skipped": english_skipped,
                    "cached_count": cached_count,
                    "trans_engine_used": trans_engine_used,
                }
            
        # --- PHASE 2: BERTopic + GSDMM TOPIC MODELING & PASS 2 REFINEMENT ---
        t_ml_start = time.time()

        with st.spinner(f"Running BERTopic (Semantic Embedding Clustering - Translation took {formatted_trans_duration})..."):
            b_target = target_k if target_k is not None else "auto"
            bert_model, bert_topics, bert_probs, bert_words, bert_embeddings, bert_word_weights = run_bertopic(
                st.session_state.ts_docs,
                min_topic_size=int(min_cluster_docs),
                nr_topics=b_target,
                random_state=int(random_seed),
                cluster_selection_method=hdbscan_selection_method,
                max_cluster_size_ratio=float(max_cluster_size_ratio),
                top_n_words=int(top_n_keywords),
                extra_stopwords=extra_theme_stops,
                return_weights=True
            )
            st.session_state.bert_words = bert_words
            st.session_state.bert_word_weights = bert_word_weights
            st.session_state.bert_topics = bert_topics
            
            # Sync GSDMM to BERTopic's macro topic count
            actual_k = len(bert_words)
            gsdmm_k = max(2, actual_k)
            
        with st.spinner(f"Running GSDMM (Lexical Co-occurrence Lens, k={gsdmm_k}, α={gsdmm_alpha:.2f}, β={gsdmm_beta:.2f})..."):
            gsdmm_model, gsdmm_topics, gsdmm_probs, gsdmm_words, gsdmm_word_weights = run_gsdmm(
                st.session_state.ts_tokenized_docs,
                k=gsdmm_k,
                alpha=float(gsdmm_alpha),
                beta=float(gsdmm_beta),
                iter=int(gsdmm_iters),
                random_state=int(random_seed),
                top_n_words=int(top_n_keywords),
                return_weights=True
            )
            st.session_state.gsdmm_words = gsdmm_words
            st.session_state.gsdmm_word_weights = gsdmm_word_weights
            st.session_state.gsdmm_topics = gsdmm_topics
            
        with st.spinner("Aligning Topics & Consensus Centroid Refinement..."):
            b_to_u, g_to_u, mapping = align_topics(
                bert_topics,
                gsdmm_topics,
                bert_words,
                gsdmm_words,
                similarity_threshold=float(alignment_sim_threshold),
                min_topic_size=int(min_cluster_docs),
                bert_word_weights=bert_word_weights,
                gsdmm_word_weights=gsdmm_word_weights
            )
            
            u_topics, confidences, secondary, is_consensus = assign_unified_topics(
                bert_topics, gsdmm_topics, b_to_u, g_to_u,
                unified_mapping=mapping,
                doc_embeddings=bert_embeddings,
                min_confidence=float(min_confidence),
                min_topic_size=int(min_cluster_docs),
                negative_contamination=neg_contamination
            )
            
            # --- SYNCHRONIZE TOPIC MAPPING WITH SURVIVING TOPICS ---
            surviving_u_ids = sorted(list(set(t for t in u_topics if t != -1)))
            remap = {old_id: new_id for new_id, old_id in enumerate(surviving_u_ids)}
            
            u_topics = [remap.get(t, -1) if t != -1 else -1 for t in u_topics]
            secondary = [remap.get(s, None) if s is not None and s in remap else None for s in secondary]
            
            clean_mapping = {}
            for old_id in surviving_u_ids:
                new_id = remap[old_id]
                clean_mapping[new_id] = mapping[old_id]
                
            st.session_state.topic_mapping = clean_mapping
            st.session_state.topic_names = {}  # Reset previous topic names for fresh run
            st.session_state.pop("ts_llm_audit_results", None)
            
            pre_p3_topics_count = len(clean_mapping)
            phase3_executed = False
            phase3_logs = []
            formatted_p3_duration = "0s (Disabled)"

            if breakdown_mega_clusters:
                t_p3_start = time.time()
                from collections import Counter
                topic_counts = Counter(u_topics)
                total_valid_docs = sum(1 for t in u_topics if t != -1)
                mega_clusters = [t for t, count in topic_counts.items() if t != -1 and count > (mega_threshold * total_valid_docs) and count >= min_cluster_docs * 2]
                
                if mega_clusters:
                    phase3_executed = True
                    non_mega_sizes = [count for t, count in topic_counts.items() if t != -1 and t not in mega_clusters]
                    import numpy as np
                    median_non_mega = float(np.median(non_mega_sizes)) if non_mega_sizes else max(25.0, total_valid_docs / max(3, target_k or 6))

                    with st.spinner(f"Phase 3: Sub-categorizing {len(mega_clusters)} Mega-Clusters..."):
                        next_topic_id = max(clean_mapping.keys()) + 1 if clean_mapping else 0
                        
                        for mega_id in mega_clusters:
                            mega_indices = [i for i, t in enumerate(u_topics) if t == mega_id]
                            mega_docs = [sanitized_docs[i] for i in mega_indices]
                            mega_doc_count = len(mega_docs)
                            mega_share_pct = (mega_doc_count / total_valid_docs * 100) if total_valid_docs > 0 else 0
                            
                            try:
                                cv_mega = CountVectorizer(stop_words='english', max_df=1.0, min_df=freeze_threshold)
                                cv_mega.fit(mega_docs)
                                frozen_terms = sorted(list(cv_mega.vocabulary_.keys()))
                            except Exception:
                                frozen_terms = []
                                
                            sub_sanitized_docs = list(mega_docs)
                            if frozen_terms:
                                escaped_stops = [re.escape(w) for w in frozen_terms]
                                pattern = re.compile(r'\b(' + '|'.join(escaped_stops) + r')\b', re.IGNORECASE)
                                sub_sanitized_docs = [pattern.sub('', d) for d in sub_sanitized_docs]
                                
                            # Proportional target K based on median size of non-mega clusters
                            sub_target_k = max(2, min(8, int(round(len(mega_docs) / max(15.0, median_non_mega)))))
                            sub_min_docs = max(2, int(min_cluster_docs * 0.5))
                            sub_tokenized = preprocess_for_gsdmm(sub_sanitized_docs, max_tf_per_doc=2, extra_stopwords=extra_theme_stops)
                            
                            try:
                                b_model, b_tops, b_probs, b_words, b_embeds, b_w_weights = run_bertopic(
                                    sub_sanitized_docs,
                                    min_topic_size=sub_min_docs,
                                    nr_topics=sub_target_k,
                                    random_state=int(random_seed),
                                    cluster_selection_method=hdbscan_selection_method,
                                    max_cluster_size_ratio=0.45,
                                    top_n_words=int(top_n_keywords),
                                    extra_stopwords=extra_theme_stops,
                                    return_weights=True
                                )
                                sub_gsdmm_k = max(2, len(b_words))
                                g_model, g_tops, g_probs, g_words, g_w_weights = run_gsdmm(
                                    sub_tokenized,
                                    k=sub_gsdmm_k,
                                    alpha=float(gsdmm_alpha),
                                    beta=float(gsdmm_beta),
                                    iter=int(gsdmm_iters),
                                    random_state=int(random_seed),
                                    top_n_words=int(top_n_keywords),
                                    return_weights=True
                                )
                                
                                b_to_u_sub, g_to_u_sub, map_sub = align_topics(
                                    b_tops, g_tops, b_words, g_words,
                                    similarity_threshold=float(alignment_sim_threshold),
                                    min_topic_size=sub_min_docs,
                                    bert_word_weights=b_w_weights,
                                    gsdmm_word_weights=g_w_weights
                                )
                                
                                sub_u, sub_conf, sub_sec, sub_cons = assign_unified_topics(
                                    b_tops, g_tops, b_to_u_sub, g_to_u_sub, unified_mapping=map_sub,
                                    doc_embeddings=b_embeds, min_confidence=float(min_confidence), min_topic_size=sub_min_docs
                                )
                                
                                surviving_sub = sorted(list(set(t for t in sub_u if t != -1)))
                                sub_remap = {old: next_topic_id + i for i, old in enumerate(surviving_sub)}
                                next_topic_id += len(surviving_sub)
                                
                                for i, old_u in enumerate(sub_u):
                                    global_idx = mega_indices[i]
                                    if old_u == -1:
                                        u_topics[global_idx] = -1
                                        confidences[global_idx] = 0.0
                                        secondary[global_idx] = None
                                        is_consensus[global_idx] = False
                                    else:
                                        new_u = sub_remap[old_u]
                                        u_topics[global_idx] = new_u
                                        confidences[global_idx] = sub_conf[i]
                                        sec_old = sub_sec[i]
                                        secondary[global_idx] = sub_remap.get(sec_old, None) if sec_old is not None else None
                                        is_consensus[global_idx] = sub_cons[i]
                                        
                                b_id_offset = max(st.session_state.bert_words.keys()) + 1 if st.session_state.bert_words else 0
                                g_id_offset = max(st.session_state.gsdmm_words.keys()) + 1 if st.session_state.gsdmm_words else 0
                                
                                frozen_wt = [(ft, 0.95) for ft in frozen_terms[:2]]
                                for old_b, words in b_words.items():
                                    st.session_state.bert_words[old_b + b_id_offset] = (frozen_terms[:2] + words)[:int(top_n_keywords)]
                                    st.session_state.bert_word_weights[old_b + b_id_offset] = (frozen_wt + b_w_weights.get(old_b, []))[:int(top_n_keywords)]
                                for old_g, words in g_words.items():
                                    st.session_state.gsdmm_words[old_g + g_id_offset] = (frozen_terms[:2] + words)[:int(top_n_keywords)]
                                    st.session_state.gsdmm_word_weights[old_g + g_id_offset] = (frozen_wt + g_w_weights.get(old_g, []))[:int(top_n_keywords)]
                                    
                                for old_sub, m in map_sub.items():
                                    if old_sub not in sub_remap:
                                        continue
                                    new_u = sub_remap[old_sub]
                                    new_m = {}
                                    if m.get('bertopic_id') is not None:
                                        new_m['bertopic_id'] = m['bertopic_id'] + b_id_offset
                                    if m.get('gsdmm_ids') is not None:
                                        new_m['gsdmm_ids'] = [g + g_id_offset for g in m['gsdmm_ids']]
                                    if m.get('gsdmm_id') is not None:
                                        new_m['gsdmm_id'] = m['gsdmm_id'] + g_id_offset
                                    new_m['similarities'] = m.get('similarities', [])
                                    clean_mapping[new_u] = new_m
                                    
                                del clean_mapping[mega_id]
                                phase3_logs.append({
                                    'mega_id': mega_id,
                                    'doc_count': mega_doc_count,
                                    'share_pct': mega_share_pct,
                                    'sub_topics_count': len(surviving_sub),
                                    'frozen_terms': frozen_terms,
                                    'status': 'SUCCESS'
                                })
                                st.toast(f"Split Mega-Cluster into {len(surviving_sub)} sub-topics. Frozen terms: {', '.join(frozen_terms[:5])}", icon="🧩")
                            except Exception as e:
                                phase3_logs.append({
                                    'mega_id': mega_id,
                                    'doc_count': mega_doc_count,
                                    'share_pct': mega_share_pct,
                                    'sub_topics_count': 0,
                                    'frozen_terms': frozen_terms,
                                    'status': f'FAILED ({str(e)})'
                                })
                                
                        # Final re-compaction of IDs
                        final_surviving = sorted(list(set(t for t in u_topics if t != -1)))
                        final_remap = {old: new for new, old in enumerate(final_surviving)}
                        u_topics = [final_remap.get(t, -1) if t != -1 else -1 for t in u_topics]
                        secondary = [final_remap.get(s, None) if s is not None and s in final_remap else None for s in secondary]
                        
                        final_mapping = {}
                        for old_id in final_surviving:
                            final_mapping[final_remap[old_id]] = clean_mapping[old_id]
                        clean_mapping = final_mapping
                        st.session_state.topic_mapping = clean_mapping
                t_p3_end = time.time()
                p3_duration = t_p3_end - t_p3_start if phase3_executed else 0.0
                formatted_p3_duration = format_duration(p3_duration) if phase3_executed else "0s (No Mega-Clusters)"
            else:
                formatted_p3_duration = "0s (Disabled)"
            
            # Extract representative Consensus Core Medoid indices per cluster for GenAI & Qualitative Audit
            medoid_indices = extract_cluster_medoids(u_topics, is_consensus, bert_embeddings, top_n=5)
            st.session_state.ts_medoid_indices = medoid_indices

            # Save results back to session state dataframe
            df = df.copy()
            df['unified_topic'] = u_topics
            df['topic_confidence'] = confidences
            df['secondary_topic'] = secondary
            df['is_consensus'] = is_consensus
            st.session_state.ts_df = df
            
        # Timing Calculations
        t_ml_end = time.time()
        ml_duration = t_ml_end - t_ml_start
        formatted_ml_duration = format_duration(ml_duration)

        end_time = time.time()
        end_timestamp = datetime.datetime.fromtimestamp(end_time).strftime('%Y-%m-%d %H:%M:%S')
        total_duration = end_time - start_time
        formatted_total_duration = format_duration(total_duration)
        
        outliers = u_topics.count(-1)
        total_docs = len(u_topics)
        total_consensus_docs = sum(1 for flag in is_consensus if flag)
        overall_consensus_pct = (total_consensus_docs / total_docs * 100.0) if total_docs > 0 else 0.0
        mean_conf_all = (sum(confidences) / len(confidences)) if confidences else 0.0

        from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer

        log_lines = build_audit_header(
            module_title="Hybrid Thematic Stratification (BERTopic + GSDMM Ensemble)",
            module_code="MOD-04-THEMATIC-STRATIFICATION",
            duration_sec=total_duration,
            input_rows=total_docs,
            output_rows=total_docs - outliers,
            extra_meta={
                "Execution Window": f"{start_timestamp} -> {end_timestamp}",
                "Phase 1 (Prep & Translation)": (
                    f"{formatted_trans_duration} | Mode: {translation_mode} ({trans_engine_used}) | "
                    f"{translated_count:,} translated ({unique_translated_count:,} unique), "
                    f"{cached_count:,} cached, {english_skipped:,} English, {failed_translation_count:,} fallback"
                ),
                "Phase 2 (Dual Modeling)": f"{formatted_ml_duration} (Initial topics: {pre_p3_topics_count})",
                "Phase 3 (Mega-Cluster Split)": f"{formatted_p3_duration} ({len(phase3_logs)} mega-cluster(s) split)" if breakdown_mega_clusters else "Disabled",
                "Global Theme Prior": active_global_theme_str if active_global_theme_str else "Disabled (Multi-Theme Corpus)",
                "Final Unified Topics (K)": f"{len(clean_mapping)} active topics | Outliers (-1): {outliers} ({outliers/max(1, total_docs)*100:.1f}%)",
                "Global Consensus Agreement": f"{total_consensus_docs:,} / {total_docs:,} docs ({overall_consensus_pct:.1f}%) | Mean Confidence: {mean_conf_all:.3f}",
            },
        )

        log_lines.extend(
            build_parameter_ledger(
                {
                    "Text Fields Analyzed": str(text_cols),
                    "Embedding Backbone": "BERTopic sentence-transformer (all-MiniLM-L6-v2; Reimers & Gurevych, 2019)",
                    "UMAP Manifold Projection": f"n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state={random_seed}",
                    "HDBSCAN Density Clustering": f"min_cluster_size={min_cluster_docs}, method='{hdbscan_selection_method}', max_cluster_cap={int(max_cluster_size_ratio*100)}%, c-TF-IDF BM25+reduce_frequent",
                    "GSDMM Dirichlet Multinomial": f"K={gsdmm_k}, alpha={gsdmm_alpha:.2f}, beta={gsdmm_beta:.2f}, n_iters={gsdmm_iters}, seed={random_seed}, Log-Sum-Exp stabilized, TF cap=2 (Yin & Wang, 2014)",
                    "Alignment & Merge Threshold": f"{strategy} | Min Alignment Sim theta_align={alignment_sim_threshold:.2f} (engineering default; overlap matching per Greene et al., 2014) | Min Confidence: {min_confidence:.2f}",
                    "Global Boolean Theme Prior": active_global_theme_str if active_global_theme_str else "None",
                    "Domain Stopword Filter": f">{int(domain_max_df*100)}% corpus DF ({len(filtered_domain_stops)} ubiquitous terms removed)",
                    "Phase 3 Mega-Cluster Trigger": f">{int(mega_threshold*100)}% corpus share & Freeze >{int(freeze_threshold*100)}% cluster DF ({'Enabled' if breakdown_mega_clusters else 'Disabled'})",
                }
            )
        )

        # Block III: Quantitative & Statistical KPI Summary
        log_lines.extend([
            "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
            "  3.1. Bipartite Alignment Mapping (BERTopic <-> GSDMM, threshold theta_align >= " + f"{alignment_sim_threshold:.2f}):",
        ])
        for u_id, m in clean_mapping.items():
            b_id = m.get('bertopic_id')
            g_ids = m.get('gsdmm_ids', [])
            if not g_ids and m.get('gsdmm_id') is not None:
                g_ids = [m['gsdmm_id']]
            sims = m.get('similarities', [])
            rej = m.get('rejected_gsdmm_candidates', [])
            b_str = f"[{b_id}]" if b_id is not None else "[None]"
            g_str = "[" + ", ".join([str(g) for g in g_ids]) + "]" if g_ids else "[Solo-Leader]"
            sim_str = "[" + ", ".join([f"{s:.2f}" for s in sims]) + "]" if sims else "[N/A]"
            rej_str = f" | Rejected low-sim GSDMM: {[r['gsdmm_id'] for r in rej]}" if rej else ""
            log_lines.append(f"    - Unified Topic {u_id:02d}: BERTopic {b_str:<8} <-> GSDMM {g_str:<14} (Hybrid Overlap/Inclusion Sim: {sim_str}){rej_str}")

        if phase3_logs:
            log_lines.append("")
            log_lines.append("  3.1b. Phase 3 Mega-Cluster Deconstruction Log:")
            for pl in phase3_logs:
                log_lines.append(
                    f"    - Mega-Cluster {pl['mega_id']} ({pl['doc_count']:,} docs, {pl['share_pct']:.1f}% share) -> Split into {pl['sub_topics_count']} sub-topics [{pl['status']}] | Frozen: {', '.join(pl.get('frozen_terms', [])[:10])}"
                )

        log_lines.extend([
            "",
            "  3.2. Per-Cluster Statistical & Dual-Model Confidence Audit:",
            f"  {'Cluster':<9} | {'Docs (Share)':>14} | {'Mean Conf':>9} | {'Consensus (N, %)':>18} | {'Boundary':>8} | Top Weighted Keywords (BERTopic / GSDMM)",
            "  " + "-" * 112,
        ])

        clusters = sorted([t for t in set(u_topics) if t != -1])
        for c_id in clusters:
            c_indices = [i for i, t in enumerate(u_topics) if t == c_id]
            c_confs = [confidences[i] for i in c_indices]
            c_count = len(c_indices)
            c_share = (c_count / total_docs * 100) if total_docs > 0 else 0
            c_mean_conf = (sum(c_confs) / c_count) if c_count > 0 else 0
            c_consensus = sum(1 for i in c_indices if is_consensus[i])
            c_conflict = c_count - c_consensus
            c_agree_pct = (c_consensus / c_count * 100) if c_count > 0 else 0

            m_info = clean_mapping.get(c_id, {})
            b_list = st.session_state.bert_words.get(m_info.get('bertopic_id'), []) if m_info.get('bertopic_id') is not None else []
            g_list = []
            for g_k in m_info.get('gsdmm_ids', []):
                g_list.extend(st.session_state.gsdmm_words.get(g_k, []))

            b_kws = ", ".join(b_list[:5]) if b_list else "None"
            g_kws = ", ".join(list(dict.fromkeys(g_list))[:5]) if g_list else "None"
            docs_str = f"{c_count:,} ({c_share:4.1f}%)"
            cons_str = f"{c_consensus:,} ({c_agree_pct:3.0f}%)"
            log_lines.append(
                f"  Topic {c_id:02d}  | {docs_str:>14} | {c_mean_conf:>9.3f} | {cons_str:>18} | {c_conflict:>8,} | B:[{b_kws}] / G:[{g_kws}]"
            )

        # 3.3 Callon's Strategic Matrix (Callon et al., 1991; Cobo et al., 2011)
        try:
            callon_audit_df = calculate_callon_metrics(
                df,
                topic_col='unified_topic',
                topic_mapping=clean_mapping,
                bert_words=st.session_state.bert_words,
                gsdmm_words=st.session_state.gsdmm_words
            )
            if not callon_audit_df.empty:
                med_c = float(callon_audit_df["centrality"].median())
                med_d = float(callon_audit_df["density"].median())
                log_lines.extend([
                    "",
                    f"  3.3. Callon's Strategic Matrix (Equivalence Index e_ij; Median Centrality={med_c:.4f}, Median Density={med_d:.4f}):",
                    f"  {'Topic ID':<10} | {'Size':>8} | {'Centrality (C_k)':>16} | {'Density (D_k)':>14} | {'Strategic Quadrant (Callon et al., 1991)':<32}",
                    "  " + "-" * 90,
                ])
                for _, cr in callon_audit_df.sort_values("topic").iterrows():
                    t_num = int(cr["topic"])
                    c_val = float(cr["centrality"])
                    d_val = float(cr["density"])
                    sz_val = int(cr["n_docs"])
                    if c_val >= med_c and d_val >= med_d:
                        quad = "Q1: Motor Theme (High C, High D)"
                    elif c_val >= med_c and d_val < med_d:
                        quad = "Q4: Basic / Transversal (High C, Low D)"
                    elif c_val < med_c and d_val >= med_d:
                        quad = "Q2: Niche / Specialized (Low C, High D)"
                    else:
                        quad = "Q3: Emerging or Declining (Low C, Low D)"
                    log_lines.append(
                        f"  Topic {t_num:02d}   | {sz_val:>8,} | {c_val:>16.4f} | {d_val:>14.4f} | {quad:<32}"
                    )
        except Exception as _e_cal:
            log_lines.append(f"  [Callon Matrix Notice: {str(_e_cal)}]")

        # 3.4 Multi-Model Academic Benchmark (BERTopic vs. GSDMM vs. Unified Ensemble)
        try:
            bench_summary_df, bench_per_topic_df = calculate_academic_benchmark_metrics(
                st.session_state.ts_tokenized_docs,
                st.session_state.bert_topics,
                st.session_state.gsdmm_topics,
                u_topics,
                st.session_state.bert_words,
                st.session_state.gsdmm_words,
                clean_mapping
            )
            st.session_state.ts_benchmark_summary = bench_summary_df
            st.session_state.ts_benchmark_per_topic = bench_per_topic_df
            if not bench_summary_df.empty:
                log_lines.extend([
                    "",
                    "  3.4. Multi-Model Quantitative Academic Benchmark (Röder et al., 2015; Dieng et al., 2020; Webber et al., 2010):",
                    f"  {'Model Architecture':<38} | {'K':>3} | {'Cov %':>6} | {'NPMI':>8} | {'C_UMass':>8} | {'Div (PUW)':>9} | {'1-RBO':>7} | {'H_norm':>7} | {'MaxSh%':>6}",
                    "  " + "-" * 108,
                ])
                for _, br in bench_summary_df.iterrows():
                    log_lines.append(
                        f"  {str(br['Model Architecture']):<38} | {int(br['Active Topics (K)']):>3} | "
                        f"{float(br['Corpus Coverage (%)']):>5.1f}% | {float(br['Coherence (NPMI)']):>8.4f} | "
                        f"{float(br['Coherence (C_UMass)']):>8.4f} | {float(br['Topic Diversity (PUW)']):>9.4f} | "
                        f"{float(br['Inverted RBO (1-RBO)']):>7.4f} | {float(br['Size Balance (H_norm)']):>7.4f} | "
                        f"{float(br['Max Cluster Share (%)']):>5.1f}%"
                    )
        except Exception as _e_bench:
            log_lines.append(f"  [Academic Benchmark Notice: {str(_e_bench)}]")

        log_lines.append("-" * 88)

        # Block IV: Stratified Sample of Consensus Core vs. Boundary Documents per Cluster
        log_lines.append("[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]")
        log_lines.append("  Representative Consensus Core (BERTopic n GSDMM) vs. Boundary Papers per Cluster:")
        for c_id in clusters[:15]:
            c_df = df[df['unified_topic'] == c_id]
            if c_df.empty:
                continue
            cons_sub = c_df[c_df['is_consensus'] == True].sort_values(by='topic_confidence', ascending=False).head(2)
            bound_sub = c_df[c_df['is_consensus'] == False].sort_values(by='topic_confidence', ascending=True).head(2)
            log_lines.append(f"  * Topic {c_id:02d} ({len(c_df):,} docs):")
            for _, r_c in cons_sub.iterrows():
                log_lines.append(f"      [CONSENSUS | conf={r_c.get('topic_confidence', 1.0):.2f}] \"{str(r_c.get('Title', 'Untitled'))[:72]}\"")
            for _, r_b in bound_sub.iterrows():
                log_lines.append(f"      [BOUNDARY  | conf={r_b.get('topic_confidence', 0.0):.2f} | alt=Topic {r_b.get('secondary_topic')}] \"{str(r_b.get('Title', 'Untitled'))[:65]}\"")

        log_lines.extend(build_audit_footer("MOD-04-THEMATIC-STRATIFICATION"))
        
        report_text = "\n".join(log_lines)
        log_filename_base = f"thematic_stratification_{get_timestamp_str()}.log"
        log_filename = save_project_file("logs", log_filename_base, report_text)
            
        st.session_state.ts_last_log = report_text
        st.session_state.ts_last_log_file = log_filename
            
        p3_notice = f" | 🧩 **Phase 3:** `{formatted_p3_duration}`" if phase3_executed else ""
        st.success(
            f"✨ **Ensemble Pipeline Completed in {formatted_total_duration}!** "
            f"(🌐 **Translation & Scrub:** `{formatted_trans_duration}` | 🤖 **Ensemble:** `{formatted_ml_duration}`{p3_notice}). "
            f"Audit log saved to `{log_filename}`."
        )

def get_topic_name(topic_id):
    if topic_id == -1 or str(topic_id) == '-1':
        return "Outliers (-1)"
    try:
        t_id = int(topic_id)
    except (ValueError, TypeError):
        t_id = topic_id
    if 'topic_names' in st.session_state:
        val = st.session_state.topic_names.get(t_id, st.session_state.topic_names.get(str(t_id)))
        if isinstance(val, dict):
            name = val.get('name')
            if name and not name.lower().startswith("error") and "error naming topic" not in name.lower():
                return name
            return f"Topic {topic_id}"
        elif isinstance(val, str) and val.strip() and not val.lower().startswith("error") and "error naming topic" not in val.lower():
            return val.strip()
    return f"Topic {topic_id}"

def _build_rich_topic_payload(u_id: int) -> dict:
    """
    Constructs a rich, weight-preserving taxonomic payload for a unified topic u_id,
    combining ranked BERTopic (word, c_tfidf_weight) pairs, ranked GSDMM (word, relevance_weight) pairs,
    and Top-5 Consensus Core Medoid paper titles.
    """
    mapping_entry = st.session_state.get('topic_mapping', {}).get(u_id, {})
    b_id = mapping_entry.get('bertopic_id')
    g_ids = mapping_entry.get('gsdmm_ids', [])
    if not g_ids and mapping_entry.get('gsdmm_id') is not None:
        g_ids = [mapping_entry['gsdmm_id']]

    b_weights_map = st.session_state.get('bert_word_weights', {})
    g_weights_map = st.session_state.get('gsdmm_word_weights', {})
    b_words_map = st.session_state.get('bert_words', {})
    g_words_map = st.session_state.get('gsdmm_words', {})

    if b_id is not None and b_id in b_weights_map and b_weights_map[b_id]:
        bert_weighted = list(b_weights_map[b_id])[:25]
    elif b_id is not None and b_id in b_words_map:
        bert_weighted = [(w, round(1.0 / (1.0 + 0.12 * i), 2)) for i, w in enumerate(b_words_map[b_id][:25])]
    else:
        bert_weighted = []

    gsdmm_weighted_raw = []
    for gid in g_ids:
        if gid in g_weights_map and g_weights_map[gid]:
            gsdmm_weighted_raw.extend(g_weights_map[gid])
        elif gid in g_words_map:
            gsdmm_weighted_raw.extend([(w, round(1.0 / (1.0 + 0.12 * i), 2)) for i, w in enumerate(g_words_map[gid][:25])])

    # Deduplicate GSDMM words while preserving highest weight and descending order
    g_best = {}
    for item in gsdmm_weighted_raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            w, wt = str(item[0]), float(item[1])
        else:
            w, wt = str(item), 0.5
        if w not in g_best or wt > g_best[w]:
            g_best[w] = wt
    gsdmm_weighted = sorted(g_best.items(), key=lambda x: x[1], reverse=True)[:25]

    # Extract Top-5 Consensus Core Medoid Titles
    medoid_titles = []
    ts_df = st.session_state.get('ts_df')
    medoid_map = st.session_state.get('ts_medoid_indices', {})
    doc_count = 0
    consensus_pct = 0.0

    if ts_df is not None and not ts_df.empty and 'unified_topic' in ts_df.columns:
        c_df = ts_df[ts_df['unified_topic'] == u_id]
        doc_count = len(c_df)
        if doc_count > 0:
            if 'is_consensus' in c_df.columns:
                c_cnt = int(c_df['is_consensus'].fillna(False).astype(bool).sum())
            else:
                c_cnt = int((c_df.get('topic_confidence', pd.Series()) >= 0.99).sum())
            consensus_pct = round((c_cnt / float(doc_count)) * 100.0, 1)

        if u_id in medoid_map and medoid_map[u_id]:
            for idx in medoid_map[u_id][:5]:
                if 0 <= idx < len(ts_df):
                    t_str = str(ts_df.iloc[idx].get('Title', '')).strip()
                    if t_str and t_str.lower() != 'nan' and t_str not in medoid_titles:
                        medoid_titles.append(t_str)
        if not medoid_titles and not c_df.empty and 'Title' in c_df.columns:
            cons_sub = c_df[c_df.get('is_consensus', False) == True] if 'is_consensus' in c_df.columns else c_df
            src = cons_sub if not cons_sub.empty else c_df
            medoid_titles = [
                str(t).strip()
                for t in src.sort_values(by='topic_confidence', ascending=False)['Title'].dropna().head(5).tolist()
                if str(t).strip()
            ]

    ordered_words = [w for w, _ in bert_weighted] + [w for w, _ in gsdmm_weighted if w not in {bw for bw, _ in bert_weighted}]
    return {
        "bert_weighted": bert_weighted,
        "gsdmm_weighted": gsdmm_weighted,
        "words": ordered_words,
        "medoid_titles": medoid_titles,
        "doc_count": doc_count,
        "consensus_pct": consensus_pct
    }


def render_topic_explorer(df):
    st.subheader("Topic Explorer & GenAI Naming")
    
    if 'ts_df' not in st.session_state or 'topic_mapping' not in st.session_state:
        st.info("Please run the ensemble pipeline in the Configuration tab first.")
        return
        
    # General Vision Table
    st.subheader("General Vision")
    doc_topics_set = set(st.session_state.ts_df['unified_topic'].unique()) if 'ts_df' in st.session_state else set()
    unified_ids = [u_id for u_id in st.session_state.topic_mapping.keys() if u_id in doc_topics_set and u_id != -1]
    if not unified_ids:
        unified_ids = [u_id for u_id in st.session_state.topic_mapping.keys() if u_id != -1]
    
    if 'topic_names' not in st.session_state:
        st.session_state.topic_names = {}
    if 'topic_names_by_provider' not in st.session_state or not isinstance(st.session_state.topic_names_by_provider, dict):
        st.session_state.topic_names_by_provider = {}
    if st.session_state.topic_names and not st.session_state.topic_names_by_provider:
        default_lbl_prov = st.session_state.get("ts_labeler_provider") or "Gemini (Saved Session)"
        st.session_state.ts_labeler_provider = default_lbl_prov
        st.session_state.topic_names_by_provider[default_lbl_prov] = copy.deepcopy(st.session_state.topic_names)

    def _get_active_label_name(label_dict, tid):
        ai_d = label_dict.get(tid, label_dict.get(str(tid), {}))
        if isinstance(ai_d, dict):
            return ai_d.get("name", f"Topic {tid}")
        return str(ai_d) if ai_d else f"Topic {tid}"

    saved_label_sets = st.session_state.topic_names_by_provider
    if saved_label_sets:
        sw_c1, sw_c2 = st.columns([2, 1.5])
        with sw_c1:
            provider_keys = list(saved_label_sets.keys())
            cur_prov = st.session_state.get("ts_labeler_provider")
            if cur_prov not in provider_keys:
                cur_prov = provider_keys[0]
            chosen_label_set = st.selectbox(
                "🔄 Active Topic Label Set (Switch Providers Non-Destructively)",
                provider_keys,
                index=provider_keys.index(cur_prov),
                key="ts_active_label_set_explorer",
                help="Previously generated labels (e.g., from Gemini or Groq) remain preserved when you generate labels with a second provider."
            )
            if chosen_label_set != st.session_state.get("ts_labeler_provider"):
                st.session_state.ts_labeler_provider = chosen_label_set
                st.session_state.topic_names = copy.deepcopy(saved_label_sets[chosen_label_set])
                st.rerun()
        with sw_c2:
            st.caption(
                f"Currently displaying labels generated by **`{st.session_state.get('ts_labeler_provider', 'Active Set')}`**. "
                f"({len(saved_label_sets)} saved provider label set(s))."
            )
        if len(saved_label_sets) >= 2:
            with st.expander("📊 Side-by-Side Comparison of Topic Labels Across LLM Providers", expanded=False):
                comp_rows = []
                for u_id in unified_ids:
                    row_cmp = {"Topic ID": f"Topic {u_id}"}
                    for p_key, p_map in saved_label_sets.items():
                        row_cmp[p_key] = _get_active_label_name(p_map, u_id)
                    comp_rows.append(row_cmp)
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        
    table_data = []
    for u_id in unified_ids:
        rich_info = _build_rich_topic_payload(u_id)
        b_wt_list = rich_info.get("bert_weighted", [])
        g_wt_list = rich_info.get("gsdmm_weighted", [])
        
        b_words = ", ".join([f"{w} ({wt:.2f})" for w, wt in b_wt_list[:10]]) if b_wt_list else "N/A"
        g_words = ", ".join([f"{w} ({wt:.2f})" for w, wt in g_wt_list[:10]]) if g_wt_list else "N/A"
        
        topic_docs_all = st.session_state.ts_df[st.session_state.ts_df['unified_topic'] == u_id] if 'ts_df' in st.session_state else pd.DataFrame()
        doc_count = len(topic_docs_all)
        if doc_count > 0:
            if 'is_consensus' in topic_docs_all.columns:
                consensus_count = int(topic_docs_all['is_consensus'].fillna(False).astype(bool).sum())
            elif 'topic_confidence' in topic_docs_all.columns:
                consensus_count = int((topic_docs_all['topic_confidence'] >= 0.99).sum())
            else:
                consensus_count = 0
            agreement_pct = round((consensus_count / doc_count) * 100)
            agreement_detail = f"{agreement_pct}% ({consensus_count}/{doc_count} Core)"
        else:
            agreement_detail = "N/A"
        
        ai_data = st.session_state.topic_names.get(u_id, {})
        if isinstance(ai_data, dict):
            raw_ai = ai_data.get('name', 'Pending Generation')
            if raw_ai.lower().startswith("error") or "error_info" in ai_data:
                code = ai_data.get('error_info', {}).get('code', 'Error')
                ai_name = f"⚠️ Failed ({code})"
            else:
                ai_name = raw_ai
        elif isinstance(ai_data, str) and ai_data.strip():
            if ai_data.strip().lower().startswith("error"):
                ai_name = "⚠️ Failed"
            else:
                ai_name = ai_data.strip()
        else:
            ai_name = "Pending Generation"
        
        table_data.append({
            "Topic": f"Topic {u_id}",
            "Documents": doc_count,
            "Model Agreement": agreement_detail,
            "AI Name": ai_name,
            "BERTopic Weighted Keywords (c-TF-IDF)": b_words,
            "GSDMM Weighted Keywords (Posterior)": g_words
        })
        
    st.dataframe(pd.DataFrame(table_data), width="stretch")
    st.divider()

    # GenAI Config
    st.caption("GenAI Naming Engine (Weighted Keywords + Medoid Paper Titles + Global Theme Context)")
    
    with st.expander("🔑 How to get a FREE API Key in 60 seconds & Use LLaMA 3 (Groq Cloud vs. Local Ollama)"):
        st.markdown("""
        **Option A: Google Gemini (Free Cloud Tier)**
        1. Go to [Google AI Studio](https://aistudio.google.com/).
        2. Sign in with your standard Google/Gmail account.
        3. Click the blue **"Get API key"** button on the left menu and create a key (`AQ....` / `AIza...`).
        4. Paste it in the box below!
        
        **Option B: Groq — Blazing Fast `LLaMA 3.3 70B` (100% Free Cloud API — NO Download Needed)**
        1. Go to [GroqCloud Keys](https://console.groq.com/keys) and sign in (Google/GitHub).
        2. Click **"Create API Key"** (`gsk_...`) — **zero download, zero GPU required**.
        3. Select `"Groq (LLaMA 3)"` below and paste your key! Your previous Gemini names remain saved in the **Active Topic Label Set** switcher above.

        **Option C: Local Offline `LLaMA 3` via Ollama (Optional ~4.7 GB Download)**
        - Install [Ollama](https://ollama.com/download) if you prefer running `llama3` 100% locally on your own hardware, or click below to check/pull `llama3`:
        """)
        if st.button("⬇️ Check / Download Local LLaMA 3 (Ollama)", key="btn_pull_ollama_explorer"):
            with st.spinner("Checking local Ollama & pulling `llama3` if installed..."):
                ol_exp_res = check_or_pull_ollama_model("llama3", pull=True)
                if ol_exp_res.get("ok"):
                    st.success(ol_exp_res.get("message", "Ollama `llama3` ready."))
                else:
                    st.info(ol_exp_res.get("message", ""))
        
    g_col1, g_col2, g_col3 = st.columns([1, 2, 1])
    with g_col1:
        provider = st.selectbox("Provider", ["Gemini", "Groq (LLaMA 3)", "Anthropic (Claude)", "OpenAI", "Ollama (Local)", "None"])
    with g_col2:
        api_key = _render_ephemeral_api_key_input(
            "API Key (Stored in RAM only)",
            key_prefix="ts_explorer_api_key",
            provider=provider,
            disabled=provider in ("None", "Ollama (Local)"),
            help_text="Stored only in session memory. Toggle 'Show key in plain text' if your browser autofills saved passwords.",
        )
        if provider == "Ollama (Local)":
            st.caption("Make sure Ollama is running on your machine.")
        active_global_q = st.session_state.get("ts_global_theme_query", "")
        if active_global_q:
            st.caption(f"🧭 **Global Theme Framing Active:** `{active_global_q}`")
    with g_col3:
        if st.button("Generate Names for ALL Topics", width="stretch", type="primary"):
            if provider != "None" and (api_key or provider == "Ollama (Local)"):
                with st.spinner("Batch generating all topic labels using weighted keywords & medoid titles..."):
                    clear_last_genai_error()
                    batch_payload = {
                        u_id: _build_rich_topic_payload(u_id)
                        for u_id in unified_ids
                    }
                    
                    t_genai0 = time.time()
                    batch_results = generate_batch_topic_names(
                        api_key,
                        provider,
                        batch_payload,
                        global_theme_query=st.session_state.get("ts_global_theme_query", "")
                    )
                    genai_dur = time.time() - t_genai0
                    last_err = get_last_genai_error()
                    failed_count = sum(
                        1 for v in batch_results.values()
                        if isinstance(v, dict) and (v.get("name", "").lower().startswith("error") or "error_info" in v)
                    )
                    if failed_count > 0:
                        st.session_state.strat_genai_error = last_err or {
                            "code": "ERR",
                            "category": "Batch Naming Incomplete",
                            "message": f"{failed_count} topics could not be named.",
                            "advice": "Check your API key and provider quota."
                        }
                    else:
                        st.session_state.pop('strat_genai_error', None)
                        
                    # Preserve existing active labels before switching to newly generated provider snapshot
                    if st.session_state.topic_names and 'topic_names_by_provider' in st.session_state:
                        prev_p = st.session_state.get("ts_labeler_provider") or "Gemini (Saved Session)"
                        if prev_p not in st.session_state.topic_names_by_provider:
                            st.session_state.topic_names_by_provider[prev_p] = copy.deepcopy(st.session_state.topic_names)

                    new_provider_map = {}
                    for u_id, res in batch_results.items():
                        new_provider_map[int(u_id)] = res

                    if failed_count < len(batch_payload):
                        st.session_state.topic_names = new_provider_map
                        st.session_state.ts_labeler_provider = provider
                        if 'topic_names_by_provider' not in st.session_state or not isinstance(st.session_state.topic_names_by_provider, dict):
                            st.session_state.topic_names_by_provider = {}
                        st.session_state.topic_names_by_provider[provider] = copy.deepcopy(new_provider_map)
                    elif not st.session_state.topic_names:
                        st.session_state.topic_names = new_provider_map

                    # Write PUAC GenAI Labeling Audit Log
                    from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer, save_audit_log
                    genai_lines = build_audit_header(
                        module_title="Generative AI Zero-Shot Semantic Topic Labeling",
                        module_code="MOD-04B-GENAI-LABELING",
                        duration_sec=genai_dur,
                        input_rows=len(batch_payload),
                        output_rows=len(batch_payload) - failed_count,
                        extra_meta={
                            "LLM Provider": provider,
                            "Failed Topics": failed_count,
                            "Global Theme Framing": st.session_state.get("ts_global_theme_query") or "None"
                        },
                    )
                    genai_lines.extend(
                        build_parameter_ledger(
                            {
                                "LLM Provider": provider,
                                "Sampling Temperature": "T = 0.0 (Greedy decoding; Pham et al., 2024; Khandelwal, 2025)",
                                "Prompt Evidence Grounding": "Top-25 Weighted BERTopic (c-TF-IDF) + Top-25 Weighted GSDMM (Relevance) + Top-5 Consensus Medoid Titles",
                                "Global Theme Anchor": st.session_state.get("ts_global_theme_query") or "Disabled",
                                "Batch Execution Mode": f"Single-pass JSON batch ({len(batch_payload)} topics)",
                            }
                        )
                    )
                    genai_lines.append("[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]")
                    genai_lines.append(f"  {'Topic ID':<10} | {'Generated Academic Label':<42} | Top Weighted Input Keywords")
                    genai_lines.append("  " + "-" * 100)
                    for u_id in sorted(batch_payload.keys()):
                        res_obj = st.session_state.topic_names.get(int(u_id), {})
                        lbl = res_obj.get("name", "N/A") if isinstance(res_obj, dict) else str(res_obj)
                        p_words = batch_payload[u_id].get("words", []) if isinstance(batch_payload[u_id], dict) else list(batch_payload[u_id])
                        kws_prev = ", ".join(p_words[:6])
                        genai_lines.append(f"  Topic {int(u_id):02d}   | {lbl[:42]:<42} | {kws_prev}")
                    genai_lines.append("-" * 88)
                    genai_lines.append("[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]")
                    for u_id in sorted(batch_payload.keys()):
                        res_obj = st.session_state.topic_names.get(int(u_id), {})
                        lbl = res_obj.get("name", "N/A") if isinstance(res_obj, dict) else str(res_obj)
                        desc = res_obj.get("description", "") if isinstance(res_obj, dict) else ""
                        genai_lines.append(f"  * Topic {int(u_id):02d} — \"{lbl}\": {desc}")
                    genai_lines.extend(build_audit_footer("MOD-04B-GENAI-LABELING"))
                    save_audit_log("genai_topic_naming", genai_lines)
                        
                st.rerun()
            else:
                st.warning("Please provide an API key and select a provider.")

    if st.session_state.get('strat_genai_error'):
        render_genai_error_card(st.session_state['strat_genai_error'])
        
    # --- GLOBAL FOCUS MODE ACTIVATION ---
    st.subheader("🎯 Global Focus Mode")
    st.write("Isolate the entire application (Main Dashboard, Co-citation Networks, etc.) to analyze only specific topics.")
    
    focus_options = {u_id: get_topic_name(u_id) for u_id in unified_ids}
    
    selected_focus = st.multiselect(
        "Select Topic(s) to Focus:",
        options=unified_ids,
        format_func=lambda x: focus_options[x],
        default=st.session_state.get('focus_topics', [])
    )
    
    if st.button("Activate Focus Mode", type="primary"):
        st.session_state.focus_topics = selected_focus
        st.rerun()
        
    st.divider()
    
    # Topic Selector
    st.subheader("Explore Topic Keywords & Relevance Weights")
    doc_topics_set = set(st.session_state.ts_df['unified_topic'].unique()) if 'ts_df' in st.session_state else set()
    unified_ids = [u_id for u_id in st.session_state.topic_mapping.keys() if u_id in doc_topics_set and u_id != -1]
    if not unified_ids:
        unified_ids = [u_id for u_id in st.session_state.topic_mapping.keys() if u_id != -1]
        
    if not unified_ids:
        st.info("No active topics with assigned documents found.")
        return
        
    selected_topic = st.selectbox(
        "Select Topic to Explore", 
        unified_ids, 
        format_func=lambda x: f"Topic {x} — {get_topic_name(x)}" if get_topic_name(x) != f"Topic {x}" else f"Topic {x}"
    )
    
    selected_rich = _build_rich_topic_payload(selected_topic)
    
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.write("**BERTopic Keywords (Normalized c-TF-IDF Relevance Weights):**")
        if selected_rich["bert_weighted"]:
            st.write(", ".join([f"`{w}` ({wt:.2f})" for w, wt in selected_rich["bert_weighted"]]))
        else:
            st.write("N/A")
            
    with t_col2:
        st.write("**GSDMM Keywords (Normalized Posterior Relevance Weights):**")
        if selected_rich["gsdmm_weighted"]:
            st.write(", ".join([f"`{w}` ({wt:.2f})" for w, wt in selected_rich["gsdmm_weighted"]]))
        else:
            st.write("N/A")
            
    with g_col3:
        if st.button("Generate Name (Single)", width="stretch"):
            if provider != "None" and (api_key or provider == "Ollama (Local)"):
                with st.spinner("Generating with weighted keywords & medoid titles..."):
                    clear_last_genai_error()
                    num_t = len(unified_ids) if unified_ids else 1
                    result = generate_topic_name(
                        api_key,
                        provider,
                        selected_rich,
                        total_topics=num_t,
                        global_theme_query=st.session_state.get("ts_global_theme_query", "")
                    )
                    last_err = get_last_genai_error()
                    if result.get("name", "").lower().startswith("error") or "error_info" in result:
                        st.session_state.strat_single_error = last_err or result.get("error_info")
                    else:
                        st.session_state.pop('strat_single_error', None)
                    st.session_state.topic_names[selected_topic] = result
                st.rerun()
            else:
                st.warning("Please provide an API key and select a provider.")

    if selected_topic in st.session_state.topic_names:
        ai_data = st.session_state.topic_names[selected_topic]
        name = ai_data.get('name', '') if isinstance(ai_data, dict) else str(ai_data)
        if name.lower().startswith("error") or (isinstance(ai_data, dict) and "error_info" in ai_data):
            err_info = (ai_data.get("error_info") if isinstance(ai_data, dict) else None) or st.session_state.get("strat_single_error")
            if err_info:
                render_genai_error_card(err_info)
            else:
                desc = ai_data.get('description', '') if isinstance(ai_data, dict) else ''
                st.error(f"**Topic Naming Failed:** {name}\n\n{desc}")
        else:
            desc = ai_data.get('description', '') if isinstance(ai_data, dict) else ''
            st.success(f"**Generated Name:** {name}")
            st.write(f"**Description:** {desc}")
        
    # Dual-Perspective Document Audit
    st.subheader("📄 Dual-Perspective Document Audit: Consensus Core vs. Boundary Articles")
    st.caption("Compare documents where both BERTopic & GSDMM 100% agreed (Consensus Core) against boundary articles where models offered differing perspectives.")
    
    topic_docs = st.session_state.ts_df[st.session_state.ts_df['unified_topic'] == selected_topic]
    
    if not topic_docs.empty:
        if 'is_consensus' in topic_docs.columns:
            consensus_mask = topic_docs['is_consensus'].fillna(False).astype(bool)
        elif 'topic_confidence' in topic_docs.columns:
            consensus_mask = topic_docs['topic_confidence'] >= 0.99
        else:
            consensus_mask = pd.Series([False] * len(topic_docs), index=topic_docs.index)
            
        consensus_docs = topic_docs[consensus_mask]
        boundary_docs = topic_docs[~consensus_mask]
        
        # Display summary pill badges
        pct_agree = round((len(consensus_docs) / len(topic_docs)) * 100) if len(topic_docs) else 0
        st.markdown(
            f"**Model Agreement for Topic {selected_topic}:** `{pct_agree}%` "
            f"• **Consensus Core:** `{len(consensus_docs)} documents` "
            f"• **Boundary / Refined:** `{len(boundary_docs)} documents`"
        )
        
        rep_col1, rep_col2 = st.columns(2, gap="large")
        
        with rep_col1:
            st.markdown(f"##### 🎯 Consensus Core Documents (Top 5)")
            st.caption("Both BERTopic (contextual semantics) and GSDMM (lexical co-occurrence) placed these articles in this exact theme.")
            if not consensus_docs.empty:
                for _, r in consensus_docs.sort_values(by='topic_confidence', ascending=False).head(5).iterrows():
                    r_title = r.get('Title', 'Untitled Document')
                    r_conf = r.get('topic_confidence', 1.0)
                    r_year = clean_year_value(r.get('Publication Year', r.get('Year', ''))) or 'N/A'
                    r_doi = r.get('DOI', '')
                    r_abstract = str(r.get('Abstract', 'No abstract available.'))
                    if len(r_abstract) > 280:
                        r_abstract = r_abstract[:280] + "..."
                    
                    doi_link = f" • [DOI](https://doi.org/{r_doi})" if r_doi and str(r_doi).lower() != 'nan' else ""
                    
                    with st.container(border=True):
                        st.markdown(f"**{r_title}** ({r_year}){doi_link}")
                        st.caption(f"**Confidence:** `{r_conf:.2f}` | **Consensus:** `100% (BERTopic ∩ GSDMM)`")
                        st.markdown(f"<span style='color: #475569; font-size: 13px;'>{r_abstract}</span>", unsafe_allow_html=True)
            else:
                st.info("No consensus documents in this specific topic; all documents were assigned via leader semantic centroid inference.")
                
        with rep_col2:
            st.markdown(f"##### ⚖️ Boundary & Refined Articles (Top 5)")
            st.caption("Articles resolved via Pass 2 Centroid Inference. Displays the primary leader topic alongside the alternative secondary perspective.")
            if not boundary_docs.empty:
                for _, r in boundary_docs.sort_values(by='topic_confidence', ascending=True).head(5).iterrows():
                    r_title = r.get('Title', 'Untitled Document')
                    r_conf = r.get('topic_confidence', 0.0)
                    r_year = clean_year_value(r.get('Publication Year', r.get('Year', ''))) or 'N/A'
                    r_doi = r.get('DOI', '')
                    r_abstract = str(r.get('Abstract', 'No abstract available.'))
                    if len(r_abstract) > 280:
                        r_abstract = r_abstract[:280] + "..."
                    
                    doi_link = f" • [DOI](https://doi.org/{r_doi})" if r_doi and str(r_doi).lower() != 'nan' else ""
                    sec_t = r.get('secondary_topic', None)
                    sec_str = f"Topic {sec_t} ({get_topic_name(sec_t)})" if sec_t is not None and str(sec_t) != 'nan' else "None"
                    
                    with st.container(border=True):
                        st.markdown(f"**{r_title}** ({r_year}){doi_link}")
                        st.caption(f"**Confidence:** `{r_conf:.2f}` | **Alternative Perspective:** `{sec_str}`")
                        st.markdown(f"<span style='color: #475569; font-size: 13px;'>{r_abstract}</span>", unsafe_allow_html=True)
            else:
                st.success("🌟 All documents in this topic achieved pure consensus between both models!")
    else:
        st.info("No documents are currently assigned to this topic under the active confidence and cluster size filters.")

def render_strategic_map(df):
    st.subheader("Strategic Map (Callon Diagram)")
    
    with st.expander("📐 Mathematical & Methodological Foundation"):
        st.markdown("""
        **Callon's Strategic Map**
        The Strategic Map visualizes the structural evolution of a research field by plotting themes based on two mathematical dimensions: Centrality and Density.
        
        *   **Centrality (External Relevance - X Axis)**: Measures the degree of interaction a network (topic) has with other networks. It represents the importance of a theme in the overall development of the field. Let $E_{ij}$ be the equivalence index between term $i$ and term $j$ (where $i$ belongs to topic $k$, and $j$ belongs to other topics):
        $$ C_k = 10 \\times \\sum_{i \\in k, j \\notin k} E_{ij} $$
        *   **Density (Internal Cohesion - Y Axis)**: Measures the internal strength of the network, quantifying how strongly the terms within a specific topic are linked to each other. It represents the theme's capacity to develop and sustain itself.
        $$ D_k = 100 \\times \\frac{\\sum_{i,j \\in k} E_{ij}}{N_k} $$
        
        **Quadrants Interpretation**:
        *   **Motor Themes (Top-Right)**: High Centrality, High Density. Well-developed and essential to the structure of the research field.
        *   **Specialized/Isolated Themes (Top-Left)**: Low Centrality, High Density. Highly developed internally but isolated from the broader field.
        *   **Emerging/Declining Themes (Bottom-Left)**: Low Centrality, Low Density. Weakly developed or marginalized themes.
        *   **Basic/Transversal Themes (Bottom-Right)**: High Centrality, Low Density. Important for the general field but not internally well-developed.
        """)
        
    if 'ts_df' not in st.session_state:
        st.info("Please run the ensemble pipeline first.")
        return
        
    metrics = calculate_callon_metrics(
        st.session_state.ts_df,
        topic_mapping=st.session_state.get('topic_mapping'),
        bert_words=st.session_state.get('bert_words'),
        gsdmm_words=st.session_state.get('gsdmm_words')
    )
    if not metrics.empty:
        # Map to AI Names
        metrics['Topic Name'] = metrics['topic'].apply(get_topic_name)
        
        st.write("The Strategic Map visualizes topics based on their **Centrality** (external relevance) and **Density** (internal cohesion).")
        
        # Calculate medians for quadrants
        med_centrality = metrics['centrality'].median()
        med_density = metrics['density'].median()
        
        def get_quadrant(row):
            if row['centrality'] >= med_centrality and row['density'] >= med_density:
                return "Motor Themes"
            elif row['centrality'] < med_centrality and row['density'] >= med_density:
                return "Specialized/Isolated Themes"
            elif row['centrality'] < med_centrality and row['density'] < med_density:
                return "Emerging/Declining Themes"
            else:
                return "Basic/Transversal Themes"
                
        metrics['Quadrant'] = metrics.apply(get_quadrant, axis=1)
        
        import plotly.express as px
        
        fig = px.scatter(
            metrics,
            x='centrality',
            y='density',
            color='Topic Name',
            size='n_docs',
            hover_name='Topic Name',
            hover_data=['Quadrant'],
            title="Callon's Strategic Map"
        )
        
        # Auto-scale axes precisely to the data limits with 10% padding (avoids forcing 0)
        c_min, c_max = metrics['centrality'].min(), metrics['centrality'].max()
        d_min, d_max = metrics['density'].min(), metrics['density'].max()
        
        c_pad = (c_max - c_min) * 0.1 if c_max != c_min else 0.1
        d_pad = (d_max - d_min) * 0.1 if d_max != d_min else 0.1
        
        fig.update_xaxes(range=[c_min - c_pad, c_max + c_pad])
        fig.update_yaxes(range=[d_min - d_pad, d_max + d_pad])
        
        # Draw Quadrant lines
        fig.add_hline(y=med_density, line_dash="dash", line_color="gray", opacity=0.7)
        fig.add_vline(x=med_centrality, line_dash="dash", line_color="gray", opacity=0.7)
        
        # Quadrant Annotations
        fig.add_annotation(x=c_max, y=d_max, text="Motor", showarrow=False, font=dict(color="gray", size=14), xanchor="right", yanchor="top")
        fig.add_annotation(x=c_min, y=d_max, text="Specialized", showarrow=False, font=dict(color="gray", size=14), xanchor="left", yanchor="top")
        fig.add_annotation(x=c_min, y=d_min, text="Emerging/Declining", showarrow=False, font=dict(color="gray", size=14), xanchor="left", yanchor="bottom")
        fig.add_annotation(x=c_max, y=d_min, text="Basic/Transversal", showarrow=False, font=dict(color="gray", size=14), xanchor="right", yanchor="bottom")
        
        st.plotly_chart(fig, width="stretch")
        
        # Display the categorized table
        st.dataframe(metrics[['Topic Name', 'Quadrant', 'n_docs', 'centrality', 'density']], width="stretch")

def render_temporal_trends(df):
    st.subheader("Temporal Trends & Regression")
    if 'ts_df' not in st.session_state:
        st.info("Please run the ensemble pipeline first.")
        return
        
    ts_df = st.session_state.ts_df
    
    # Identify year column
    year_col = None
    for col in ['Year', 'year', 'Publication Year']:
        if col in ts_df.columns:
            year_col = col
            break
            
    if year_col is None:
        st.warning("No Year column found in dataset. Cannot calculate temporal trends.")
        return
        
    st.write(f"Analyzing trends over time using column: `{year_col}`")
    
    # Plotting prevalence over time
    topics = [t for t in ts_df['unified_topic'].unique() if t != -1]
    
    # Ensure year is formatted as a 4-digit integer
    ts_df[year_col] = ts_df[year_col].astype(str).str.extract(r'((?:18|19|20)\d{2})')[0]
    ts_df[year_col] = pd.to_numeric(ts_df[year_col], errors="coerce")
    
    yearly_counts = ts_df.groupby([year_col, 'unified_topic']).size().unstack(fill_value=0)
    
    # Rename columns to AI names
    yearly_counts.columns = [get_topic_name(c) for c in yearly_counts.columns]
    
    st.line_chart(yearly_counts, width="stretch")
        
    trends = calculate_temporal_trends(ts_df, year_col=year_col)
    if not trends.empty:
        trends['Topic Name'] = trends['topic'].apply(get_topic_name)
        st.dataframe(trends[['Topic Name', 'growth_coefficient', 'trend_status']], width="stretch")

def render_quality(df):
    st.subheader("Ensemble Quality Metrics")
    
    with st.expander("🔬 How BERTopic & GSDMM Discover Topics (Algorithmic Deep Dive)"):
        st.markdown("""
        ### 1. BERTopic (Semantic Density Clustering)
        * **Step 1 - Transformer Embeddings:** Documents (Title, Abstract, Keywords) are embedded into high-dimensional semantic vector spaces using Sentence-Transformers (`all-MiniLM-L6-v2`). Semantically related documents lie close to each other even if they share zero identical words.
        * **Step 2 - Manifold Dimensionality Reduction (UMAP):** Reduces high-dimensional embeddings down to low-dimensional manifolds while strictly preserving local neighborhoods and semantic clusters.
        * **Step 3 - Density-Based Clustering (HDBSCAN):** Groups dense regions into topic clusters. Documents in sparse, unclustered regions are labeled as **outliers (-1)** rather than forced into unnatural topics.
        * **Step 4 - Class-based TF-IDF (c-TF-IDF):** Treats all documents in cluster $c$ as a single long text and extracts the top distinguishing keywords:
        $$ W_{t,c} = tf_{t,c} \\times \\log \\left(1 + \\frac{A}{f_t} \\right) $$

        ---

        ### 2. GSDMM (Probabilistic Short-Text Dirichlet Mixture Model)
        * **The Movie-Group Metaphor:** Envisions $D$ students (documents) choosing among $K$ tables (topics). A student joins a table based on two probabilities:
          1. **Popularity (Rich-get-richer):** Tables with more students attract new students ($\alpha$ parameter).
          2. **Word Affinity:** Tables whose existing students share words with the new student's document attract that student ($\beta$ parameter).
        * **Collapsed Gibbs Sampling:** Iterates through documents, re-assigning each document to the table with maximum posterior probability until convergence.
        * **Why GSDMM?** Unlike classical LDA (which assumes each document is a blend of multiple topics), GSDMM assumes **one document $\\approx$ one primary topic**, making it mathematically optimal for short academic abstracts and conference titles.

        ---

        ### 3. Topic Alignment & Ensemble Consensus Scoring
        * **Consensus (Confidence = 1.00):** Both BERTopic (semantic) and GSDMM (word co-occurrence) independently assign the document to the same unified topic cluster. Highest reliability.
        * **Single-Model Valid (Confidence = 0.80):** One model clustered the document while the other flagged it as an outlier or novel sub-cluster. High confidence.
        * **Cross-Model Conflict (Confidence = 0.50):** The two models placed the document into different unified clusters. BERTopic serves as primary assignment, while GSDMM is captured as `secondary_topic` for audit.
        * **Complete Outlier (Confidence = 0.00):** Neither model found sufficient topical density (assigned to Topic -1).
        """)
        
    if 'ts_df' not in st.session_state:
        st.info("Please run the ensemble pipeline first.")
        return
        
    ts_df = st.session_state.ts_df
    
    total_docs = len(ts_df)
    outliers = ts_df[ts_df['unified_topic'] == -1].shape[0]
    avg_conf = ts_df['topic_confidence'].mean()
    
    # 1. Macro KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Average Confidence", f"{avg_conf:.2f}")
    with col2:
        st.metric("Total Documents", f"{total_docs:,}")
    with col3:
        st.metric("Outliers (-1)", f"{outliers:,}", f"{(outliers/total_docs*100):.1f}%", delta_color="inverse")
    with col4:
        n_clusters = len([t for t in ts_df['unified_topic'].unique() if t != -1])
        st.metric("Active Clusters", f"{n_clusters}")

    st.divider()

    # 2. Per-Cluster Statistical & Confidence Audit Table
    st.subheader("🔍 Per-Cluster Quality & Confidence Audit")
    st.caption("Detailed statistical evaluation of assignment reliability, consensus between BERTopic and GSDMM, and lexical overlap.")

    t_map = st.session_state.get('topic_mapping', {})
    b_words = st.session_state.get('bert_words', {})
    g_words = st.session_state.get('gsdmm_words', {})
    
    cluster_metrics_df = calculate_cluster_quality_metrics(ts_df, t_map, b_words, g_words)
    
    if not cluster_metrics_df.empty:
        # Add human-friendly AI Topic Name
        cluster_metrics_df['Topic Name'] = cluster_metrics_df['topic'].apply(get_topic_name)
        
        # Format table for high-readability audit
        display_audit_df = cluster_metrics_df[[
            'topic', 'Topic Name', 'doc_count', 'corpus_share_pct', 
            'mean_confidence', 'min_confidence', 'max_confidence',
            'consensus_rate_pct', 'keyword_overlap_jaccard',
            'bertopic_keywords', 'gsdmm_keywords'
        ]].copy()
        
        display_audit_df.columns = [
            'Cluster ID', 'Topic Name', 'Docs', 'Corpus %', 
            'Mean Conf', 'Min Conf', 'Max Conf', 
            'Consensus %', 'Keyword Jaccard',
            'BERTopic Top Keywords', 'GSDMM Top Keywords'
        ]
        
        # Color styling for confidence
        st.dataframe(
            display_audit_df.style.format({
                'Corpus %': '{:.1f}%',
                'Mean Conf': '{:.2f}',
                'Min Conf': '{:.2f}',
                'Max Conf': '{:.2f}',
                'Consensus %': '{:.1f}%',
                'Keyword Jaccard': '{:.2f}'
            }),
            width="stretch",
            hide_index=True
        )

        # Visual confidence bar chart
        import plotly.express as px
        fig_conf = px.bar(
            cluster_metrics_df,
            x='Topic Name',
            y='mean_confidence',
            color='mean_confidence',
            color_continuous_scale='RdYlGn',
            text='mean_confidence',
            labels={'mean_confidence': 'Mean Confidence', 'Topic Name': 'Topic Cluster'},
            title="Cluster Assignment Reliability (Mean Confidence per Cluster)"
        )
        fig_conf.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        fig_conf.update_layout(yaxis=dict(range=[0, 1.1]), height=380, margin=dict(t=40, b=40, l=20, r=20))
        st.plotly_chart(fig_conf, width="stretch")

    st.divider()

    # 2.5 Academic Benchmark & Qualitative Audit Suite (Quantitative + Qualitative)
    st.subheader("🎓 Academic Benchmark & Qualitative Audit Suite")
    st.caption(
        "Rigorous quantitative model comparison (Röder et al., 2015; Dieng et al., 2020; Webber et al., 2010) "
        "and qualitative human/LLM-as-a-Judge auditing (Chang et al., 2009; Stammbach et al., 2023)."
    )

    bench_tab1, bench_tab2, bench_tab3 = st.tabs([
        "📊 Quantitative Benchmark (BERTopic vs. GSDMM vs. Ensemble)",
        "🕵️ Word & Document Intrusion Audit (Chang et al., 2009)",
        "🤖 LLM-as-a-Judge Qualitative Rubric (Stammbach et al., 2023)"
    ], on_change="rerun")

    if bench_tab1.open:
        with bench_tab1:
            st.markdown(
                "Compares the **Unified Ensemble** directly against isolated **BERTopic** and isolated **GSDMM** across "
                "**Semantic Coherence ($C_{\\text{NPMI}}$, $C_{\\text{UMass}}$)**, **Lexical Diversity ($\\text{PUW}$, $1-\\text{RBO}$)**, "
                "and **Cluster Size Balance ($H_{\\text{norm}} \\in [0, 1]$)**."
            )
            tok_docs_for_bench = st.session_state.get("ts_tokenized_docs")
            if not tok_docs_for_bench:
                # Reconstruct tokenized docs on demand if session was restored from JSON
                text_c = [c for c in ["Title", "Abstract", "Keywords", "Concepts"] if c in ts_df.columns]
                raw_concat = ts_df[text_c].fillna("").agg(" ".join, axis=1).tolist() if text_c else []
                tok_docs_for_bench = preprocess_for_gsdmm(raw_concat, max_tf_per_doc=2)
                st.session_state.ts_tokenized_docs = tok_docs_for_bench

            b_tops_bench = st.session_state.get("bert_topics") or ts_df["unified_topic"].tolist()
            g_tops_bench = st.session_state.get("gsdmm_topics") or ts_df["unified_topic"].tolist()
            u_tops_bench = ts_df["unified_topic"].tolist()

            bench_summary_df = st.session_state.get("ts_benchmark_summary")
            bench_per_topic_df = st.session_state.get("ts_benchmark_per_topic")
            if bench_summary_df is None or bench_summary_df.empty:
                bench_summary_df, bench_per_topic_df = calculate_academic_benchmark_metrics(
                    tok_docs_for_bench, b_tops_bench, g_tops_bench, u_tops_bench, b_words, g_words, t_map
                )
                st.session_state.ts_benchmark_summary = bench_summary_df
                st.session_state.ts_benchmark_per_topic = bench_per_topic_df

            if bench_summary_df is not None and not bench_summary_df.empty:
                st.dataframe(
                    bench_summary_df.style.format({
                        "Corpus Coverage (%)": "{:.1f}%",
                        "Coherence (NPMI)": "{:.4f}",
                        "Coherence (C_UMass)": "{:.4f}",
                        "Topic Diversity (PUW)": "{:.4f}",
                        "Inverted RBO (1-RBO)": "{:.4f}",
                        "Size Balance (H_norm)": "{:.4f}",
                        "Max Cluster Share (%)": "{:.1f}%",
                        "Composite Quality (TQI)": "{:.4f}"
                    }),
                    width="stretch",
                    hide_index=True
                )

                with st.expander("📐 View LaTeX Table Code for Manuscript Inclusion", expanded=False):
                    latex_lines = [
                        "\\begin{table}[htbp]",
                        "\\centering",
                        "\\caption{Quantitative Comparative Benchmark: Isolated Models vs. Unified Consensus Ensemble}",
                        "\\label{tab:academic_topic_benchmark}",
                        "\\begin{tabular}{lcccccccc}",
                        "\\hline",
                        "\\textbf{Model Architecture} & \\textbf{$K$} & \\textbf{Cov.\\%} & \\textbf{$C_{\\text{NPMI}}$} & \\textbf{$C_{\\text{UMass}}$} & \\textbf{Div. (PUW)} & \\textbf{$1-\\text{RBO}$} & \\textbf{$H_{\\text{norm}}$} & \\textbf{TQI} \\\\",
                        "\\hline"
                    ]
                    for _, r_b in bench_summary_df.iterrows():
                        latex_lines.append(
                            f"{r_b['Model Architecture']} & {int(r_b['Active Topics (K)'])} & "
                            f"{float(r_b['Corpus Coverage (%)']):.1f}\\% & {float(r_b['Coherence (NPMI)']):.4f} & "
                            f"{float(r_b['Coherence (C_UMass)']):.4f} & {float(r_b['Topic Diversity (PUW)']):.4f} & "
                            f"{float(r_b['Inverted RBO (1-RBO)']):.4f} & {float(r_b['Size Balance (H_norm)']):.4f} & "
                            f"\\textbf{{{float(r_b['Composite Quality (TQI)']):.4f}}} \\\\"
                        )
                    latex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
                    st.code("\n".join(latex_lines), language="latex")

    if bench_tab2.open:
        with bench_tab2:
            st.markdown(
                "**Blinded Word & Document Intrusion Protocol (Chang et al., 2009, NeurIPS):** "
                "For each topic, 5 high-weight native keywords are mixed with 1 synthetic **Intruder Keyword** drawn from the most lexically distant cluster. "
                "Select the word that does NOT belong to compute empirical **Model Precision ($\\text{MP}$)**."
            )
            intrusion_tasks = generate_intrusion_audit_tasks(
                ts_df,
                t_map,
                b_words,
                g_words,
                bert_word_weights=st.session_state.get("bert_word_weights"),
                gsdmm_word_weights=st.session_state.get("gsdmm_word_weights"),
                medoid_indices=st.session_state.get("ts_medoid_indices"),
                random_state=42
            )
            if intrusion_tasks:
                reveal_gt = st.checkbox("Reveal Ground-Truth Intruders & Complete Audit Matrix", value=False, key="chk_reveal_intruders")
                user_guesses = {}
                correct_hits = 0
                for u_id, task in intrusion_tasks.items():
                    t_label = get_topic_name(u_id)
                    cands = task["intrusion_candidates"]
                    guess = st.radio(
                        f"**Topic {u_id} ({t_label})** — Identify the intruder word among:",
                        options=cands,
                        horizontal=True,
                        key=f"intruder_radio_{u_id}"
                    )
                    user_guesses[u_id] = guess
                    if str(guess).lower() == str(task["expected_intruder"]).lower():
                        correct_hits += 1

                mp_score = (correct_hits / float(len(intrusion_tasks)) * 100.0) if intrusion_tasks else 0.0
                st.info(
                    f"🎯 **Interactive Human Audit Score — Model Precision (MP):** `{mp_score:.1f}%` "
                    f"(`{correct_hits}/{len(intrusion_tasks)}` intruders accurately identified)."
                )

                if reveal_gt:
                    gt_rows = []
                    for u_id, task in intrusion_tasks.items():
                        u_guess = user_guesses.get(u_id, "")
                        exp_w = task["expected_intruder"]
                        gt_rows.append({
                            "Cluster ID": f"Topic {u_id}",
                            "Topic Name": get_topic_name(u_id),
                            "5 Native High-Weight Words": ", ".join(task["native_words"]),
                            "Planted Intruder Word": exp_w,
                            "Source Intruder Cluster": f"Topic {task['source_intruder_topic']}",
                            "Your Selection": u_guess,
                            "Audit Match": "✅ Pass" if str(u_guess).lower() == str(exp_w).lower() else "❌ Miss"
                        })
                    st.dataframe(pd.DataFrame(gt_rows), width="stretch", hide_index=True)

    if bench_tab3.open:
        with bench_tab3:
            st.markdown(
                "**Automated LLM-as-a-Judge 4-Dimension Qualitative Rubric (Stammbach et al., 2023, EMNLP):** "
                "Evaluates every topic on a 1–5 Likert scale for **Intra-Topic Cohesion**, **Label Fidelity**, "
                "**Taxonomic Distinctiveness**, and **Boundary Purity**, while simultaneously executing a blinded **Word Intrusion Test**."
            )

            # Determine active / selectable labeler snapshot to prevent circularity
            if st.session_state.get('topic_names') and not st.session_state.get('topic_names_by_provider'):
                def_lp = st.session_state.get("ts_labeler_provider") or "Gemini (Saved Session)"
                st.session_state.ts_labeler_provider = def_lp
                st.session_state.topic_names_by_provider = {def_lp: copy.deepcopy(st.session_state.topic_names)}

            audit_label_sets = st.session_state.get("topic_names_by_provider", {})
            active_labeler = st.session_state.get("ts_labeler_provider") or "Gemini (Saved Session)"
            if audit_label_sets:
                lp_keys = list(audit_label_sets.keys())
                if active_labeler not in lp_keys:
                    active_labeler = lp_keys[0]
                if len(lp_keys) >= 2:
                    chosen_audit_lbl = st.selectbox(
                        "Topic Label Set to Audit (Switch Without Re-Running Clustering)",
                        lp_keys,
                        index=lp_keys.index(active_labeler),
                        key="qa_audit_label_set_select"
                    )
                    if chosen_audit_lbl != st.session_state.get("ts_labeler_provider"):
                        st.session_state.ts_labeler_provider = chosen_audit_lbl
                        st.session_state.topic_names = copy.deepcopy(audit_label_sets[chosen_audit_lbl])
                        st.rerun()
                    active_labeler = chosen_audit_lbl

            def _provider_family(pname: str) -> str:
                s = str(pname or "").lower()
                for fam in ("gemini", "groq", "llama", "openai", "anthropic", "claude", "ollama"):
                    if fam in s:
                        return "groq_llama" if fam in ("groq", "llama") else ("anthropic" if fam in ("anthropic", "claude") else fam)
                return s.strip()

            qa_c1, qa_c2, qa_c3 = st.columns([1.2, 2, 1.2])
            with qa_c1:
                qa_provider = st.selectbox(
                    "Audit Judge Provider",
                    ["Gemini", "Groq (LLaMA 3)", "Anthropic (Claude)", "OpenAI", "Ollama (Local)"],
                    key="qa_judge_provider"
                )
            with qa_c2:
                qa_api_key = _render_ephemeral_api_key_input(
                    "API Key for Qualitative Audit",
                    key_prefix="qa_judge_api_key",
                    provider=qa_provider,
                    disabled=(qa_provider == "Ollama (Local)"),
                    placeholder="Enter API key (e.g. sk-... / AQ.... / AIza... / gsk_...)",
                    help_text="Kept in RAM only. Toggle 'Show key in plain text' to verify your browser password manager did not autofill a saved password.",
                )
            with qa_c3:
                st.write("")
                st.write("")
                run_qa_btn = st.button("Run Qualitative LLM Audit", type="primary", width="stretch", key="btn_run_qa_llm")

            if st.session_state.get("topic_names"):
                lbl_fam = _provider_family(active_labeler)
                jdg_fam = _provider_family(qa_provider)
                if lbl_fam and jdg_fam and lbl_fam != jdg_fam:
                    st.success(
                        f"✅ **Cross-Provider Blind Audit Active:** Topic labels generated by **`{active_labeler}`** "
                        f"will be audited by **`{qa_provider}`** (zero intra-family circularity)."
                    )
                else:
                    st.info(
                        f"ℹ️ **Same-Provider Audit Configuration:** Active labels (`{active_labeler}`) and selected judge (`{qa_provider}`) "
                        f"belong to the same model family. For a circularity-free evaluation, switch **Audit Judge Provider** to `Groq (LLaMA 3)` "
                        f"(free key at [console.groq.com/keys](https://console.groq.com/keys), no download needed) or generate labels with `Groq (LLaMA 3)` in **Topic Explorer** and judge with `Gemini`."
                    )

            if run_qa_btn:
                if not qa_api_key and qa_provider != "Ollama (Local)":
                    st.warning("Please enter a valid API key to run the LLM-as-a-Judge qualitative audit.")
                else:
                    intrusion_tasks_for_llm = generate_intrusion_audit_tasks(
                        ts_df,
                        t_map,
                        b_words,
                        g_words,
                        bert_word_weights=st.session_state.get("bert_word_weights"),
                        gsdmm_word_weights=st.session_state.get("gsdmm_word_weights"),
                        medoid_indices=st.session_state.get("ts_medoid_indices"),
                        random_state=42
                    )
                    audit_payload = {}
                    for u_id, task in intrusion_tasks_for_llm.items():
                        audit_payload[u_id] = {
                            "topic_name": get_topic_name(u_id),
                            "bert_weighted": task["bert_weighted"],
                            "gsdmm_weighted": task["gsdmm_weighted"],
                            "medoid_titles": task["medoid_titles"],
                            "boundary_titles": task["boundary_titles"],
                            "intrusion_candidates": task["intrusion_candidates"],
                            "expected_intruder": task["expected_intruder"]
                        }
                    t_qa0 = time.time()
                    with st.spinner(f"Executing 4-Dimension Qualitative Audit across {len(audit_payload)} topics ({active_labeler} → {qa_provider})..."):
                        qa_res = run_qualitative_llm_audit(
                            api_key=qa_api_key,
                            provider=qa_provider,
                            audit_payload=audit_payload,
                            global_theme_query=st.session_state.get("ts_global_theme_query", "")
                        )
                        qa_dur = time.time() - t_qa0
                        if qa_res:
                            st.session_state.ts_llm_audit_results = qa_res
                            st.session_state.ts_llm_audit_meta = {
                                "labeler_provider": active_labeler,
                                "judge_provider": qa_provider,
                                "cross_provider": (_provider_family(active_labeler) != _provider_family(qa_provider)),
                                "duration_sec": qa_dur,
                                "audited_labels": {u_id: p["topic_name"] for u_id, p in audit_payload.items()},
                            }
                            # Save PUAC LLM-as-a-Judge Audit Log
                            try:
                                from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer, save_audit_log
                                qa_lines = build_audit_header(
                                    module_title="LLM-as-a-Judge Qualitative Rubric & Word Intrusion Audit",
                                    module_code="MOD-04C-LLM-JUDGE-AUDIT",
                                    duration_sec=qa_dur,
                                    input_rows=len(audit_payload),
                                    output_rows=len(qa_res),
                                    extra_meta={
                                        "Labeler Provider": active_labeler,
                                        "Judge Provider": qa_provider,
                                        "Cross-Provider Blind Mode": str(_provider_family(active_labeler) != _provider_family(qa_provider)),
                                    },
                                )
                                qa_lines.extend(
                                    build_parameter_ledger(
                                        {
                                            "Labeler Provider": active_labeler,
                                            "Audit Judge Provider": qa_provider,
                                            "Rubric Dimensions": "Intra-Topic Cohesion, Label Fidelity, Taxonomic Distinctiveness, Boundary Purity (1-5 Likert)",
                                            "Word Intrusion Seed": "random_state = 42 (5 native high-weight + 1 orthogonal intruder)",
                                        }
                                    )
                                )
                                qa_lines.append("[3. PER-TOPIC QUALITATIVE & WORD INTRUSION RESULTS]")
                                for uid_log in sorted(qa_res.keys()):
                                    rq = qa_res[uid_log]
                                    qa_lines.append(
                                        f"  Topic {int(uid_log):02d} ({get_topic_name(uid_log)}): "
                                        f"Coh={rq.get('cohesion_score', 0):.1f}, Fid={rq.get('fidelity_score', 0):.1f}, "
                                        f"Dist={rq.get('distinctiveness_score', 0):.1f}, Bnd={rq.get('boundary_purity_score', 0):.1f} | "
                                        f"Mean={rq.get('mean_rubric_score', 0):.2f} | "
                                        f"Intruder={rq.get('detected_intruder')} vs Exp={rq.get('expected_intruder')} "
                                        f"({'PASS' if rq.get('intrusion_passed') else 'MISS'})"
                                    )
                                qa_lines.extend(build_audit_footer("MOD-04C-LLM-JUDGE-AUDIT"))
                                save_audit_log("llm_judge_audit", qa_lines)
                            except Exception:
                                pass
                            st.toast("Qualitative LLM Audit completed!", icon="🎓")
                        else:
                            err = get_last_genai_error()
                            if err:
                                render_genai_error_card(err)

            qa_stored = st.session_state.get("ts_llm_audit_results")
            qa_meta = st.session_state.get("ts_llm_audit_meta", {})
            rec_labeler = qa_meta.get("labeler_provider", active_labeler)
            rec_judge = qa_meta.get("judge_provider", qa_provider)
            audited_labels_map = qa_meta.get("audited_labels", {})
            if isinstance(qa_stored, dict) and qa_stored and "error" not in qa_stored:
                qa_rows = []
                for u_id in sorted(qa_stored.keys()):
                    r_q = qa_stored[u_id]
                    qa_rows.append({
                        "Topic ID": f"Topic {u_id}",
                        "Topic Label": audited_labels_map.get(u_id, audited_labels_map.get(str(u_id), get_topic_name(u_id))),
                        "Labeler Provider": rec_labeler,
                        "Judge Provider": rec_judge,
                        "Cohesion (1-5)": r_q.get("cohesion_score", 0.0),
                        "Label Fidelity (1-5)": r_q.get("fidelity_score", 0.0),
                        "Distinctiveness (1-5)": r_q.get("distinctiveness_score", 0.0),
                        "Boundary Purity (1-5)": r_q.get("boundary_purity_score", 0.0),
                        "Mean Rubric": r_q.get("mean_rubric_score", 0.0),
                        "Detected Intruder": r_q.get("detected_intruder", "N/A"),
                        "Expected Intruder": r_q.get("expected_intruder", "N/A"),
                        "Intrusion Test": "✅ Pass" if r_q.get("intrusion_passed") else "❌ Miss",
                        "Peer-Review Audit Rationale (English)": r_q.get("audit_rationale", "")
                    })
                qa_df = pd.DataFrame(qa_rows)
                mean_overall = float(qa_df["Mean Rubric"].mean()) if not qa_df.empty else 0.0
                pass_rate = float(sum(1 for r in qa_rows if r["Intrusion Test"] == "✅ Pass") / max(1, len(qa_rows)) * 100.0)
                st.success(
                    f"**Audit Pair:** `{rec_labeler}` → `{rec_judge}` | "
                    f"**Overall Qualitative Rubric Score:** `{mean_overall:.2f} / 5.00` | "
                    f"**Automated Word Intrusion Accuracy:** `{pass_rate:.1f}%`"
                )
                st.dataframe(qa_df, width="stretch", hide_index=True)

                qa_csv_bytes = qa_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 Download Qualitative Audit Report (CSV)",
                    data=qa_csv_bytes,
                    file_name=format_timestamped_filename("qualitative_topic_audit_report.csv"),
                    mime="text/csv",
                    key="dl_qa_audit_csv"
                )

    st.divider()

    # 3. View and Download Auditable Execution Log
    st.subheader("📋 Auditable Execution Log")
    st.caption("Complete timestamped ledger of preprocessing parameters, model convergence, topic alignment pairs, and per-cluster distributions.")
    
    last_log = st.session_state.get('ts_last_log', '')
    log_file_path = st.session_state.get('ts_last_log_file', '')
    
    if last_log:
        with st.expander("📄 View Full Audit Log Text", expanded=False):
            st.code(last_log, language="text")
            
        c_dl1, c_dl2 = st.columns([1.5, 2])
        with c_dl1:
            st.download_button(
                label="📥 Download Audit Log (.log)",
                data=last_log.encode('utf-8'),
                file_name=os.path.basename(log_file_path) if log_file_path else "thematic_stratification_audit.log",
                mime="text/plain",
                type="secondary",
                width="stretch"
            )
    else:
        st.info("Audit log will appear here once the ensemble stratification pipeline has been executed.")
    st.write("### Data Export & Session State")
    render_project_saved_notice("exports", "Stratified datasets and session checkpoints are automatically saved to your active project workspace.")
    
    csv = ts_df.to_csv(index=False).encode('utf-8-sig')
    fn_strat_csv = format_timestamped_filename('bibliometric_stratified_results.csv')
    
    session_data = {
        'topic_assignments': ts_df['unified_topic'].tolist() if 'unified_topic' in ts_df.columns else [],
        'topic_confidences': ts_df['topic_confidence'].tolist() if 'topic_confidence' in ts_df.columns else [],
        'secondary_topics': ts_df['secondary_topic'].tolist() if 'secondary_topic' in ts_df.columns else [],
        'is_consensus': ts_df['is_consensus'].tolist() if 'is_consensus' in ts_df.columns else [],
        'topic_names': st.session_state.get('topic_names', {}),
        'topic_names_by_provider': st.session_state.get('topic_names_by_provider', {}),
        'ts_labeler_provider': st.session_state.get('ts_labeler_provider', ''),
        'topic_mapping': st.session_state.get('topic_mapping', {}),
        'bert_words': st.session_state.get('bert_words', {}),
        'gsdmm_words': st.session_state.get('gsdmm_words', {}),
        'bert_topics': st.session_state.get('bert_topics', []),
        'gsdmm_topics': st.session_state.get('gsdmm_topics', []),
        'ts_benchmark_summary': (
            st.session_state.ts_benchmark_summary.to_dict(orient='records')
            if isinstance(st.session_state.get('ts_benchmark_summary'), pd.DataFrame)
            and not st.session_state.ts_benchmark_summary.empty
            else []
        ),
        'bert_word_weights': st.session_state.get('bert_word_weights', {}),
        'gsdmm_word_weights': st.session_state.get('gsdmm_word_weights', {}),
        'ts_medoid_indices': st.session_state.get('ts_medoid_indices', {}),
        'ts_global_theme_query': st.session_state.get('ts_global_theme_query', '')
    }
    
    # Handle NaN in JSON by replacing with None
    import math
    def clean_floats(obj):
        if isinstance(obj, float):
            if math.isnan(obj): return None
            return obj
        elif isinstance(obj, dict):
            return {k: clean_floats(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [clean_floats(v) for v in obj]
        return obj
        
    json_bytes = json.dumps(clean_floats(session_data)).encode('utf-8')
    fn_strat_sess = format_timestamped_filename('stratification_session.json')

    st_c1, st_c2, st_c3 = st.columns(3, gap="small")
    with st_c1:
        st.download_button(
            label="Download Final Dataset (CSV)",
            data=csv,
            file_name=fn_strat_csv,
            mime='text/csv',
            width="stretch",
            on_click=_save_export_on_click,
            args=("exports", "bibliometric_stratified_results.csv", csv, "wb"),
            help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
        )
    with st_c2:
        st.download_button(
            label="Download Session State (.json)",
            data=json_bytes,
            file_name=fn_strat_sess,
            mime='application/json',
            width="stretch",
            on_click=_save_export_on_click,
            args=("sessions", "stratification_session.json", json_bytes, "wb"),
            help=f"Saves directly to Projects/{get_active_project_name()}/sessions/ and downloads"
        )
    with st_c3:
        if st.button("Open Project Folder", icon=":material/folder_open:", width="stretch", key="btn_open_strat_folder"):
            open_project_folder("exports")
