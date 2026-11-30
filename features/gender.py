import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import time
import datetime
import re
import requests
from collections import defaultdict, Counter
import io
import base64
from utils.formatters import format_duration
from utils.project_manager import get_global_cache_dir, save_project_file, format_timestamped_filename, get_active_project_name, get_timestamp_str, open_project_folder, save_master_dataset
from utils.exports import render_project_saved_notice, _save_export_on_click, _download_button

from urllib.parse import quote

import unicodedata
# Try importing unidecode
try:
    from unidecode import unidecode
    HAS_UNIDECODE = True
except ImportError:
    HAS_UNIDECODE = False

# Try importing wordcloud
try:
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

import functools
CACHE_DIR = os.path.join("utils", "cache")
CACHE_FILE = os.path.join(CACHE_DIR, "gender_cache.json")
CACHE_INIT_FILE = os.path.join(CACHE_DIR, "gender_cache_init.json")
OA_AUTHORS_CACHE_FILE = os.path.join(CACHE_DIR, "openalex_authors_cache.json")
OA_AUTHOR_ENTITIES_CACHE_FILE = os.path.join(CACHE_DIR, "openalex_author_entities_cache.json")
ORCID_CACHE_FILE = os.path.join(CACHE_DIR, "orcid_authors_cache.json")
SS_AUTHORS_CACHE_FILE = os.path.join(CACHE_DIR, "semanticscholar_authors_cache.json")
# Grounded in Minuzzo et al. (2026) and Santamaria & Mihaljevic (2018, PeerJ CS):
# names with posterior probability < 0.75 are conservatively classified as 'Unknown'
# to prevent cultural/anthroponymic bias in demographic bibliometrics.
DEFAULT_CONFIDENCE_THRESHOLD = 0.75

# In-memory singletons to avoid repeated disk reads
_GENDER_CACHE = None
_OA_AUTHORS_CACHE = None
_OA_AUTHOR_ENTITIES_CACHE = None
_ORCID_CACHE = None
_SS_AUTHORS_CACHE = None

# Country data mapping (maps aliases to ISO-2 for NamSor geo-localization)
# Short 2-letter codes that collide with common words/prepositions (de, in, it, no, es, at, is, be, to) are removed from substring matching
COUNTRY_DATA = {
    'brazil': {'locale': 'brazil', 'iso2': 'BR', 'name': 'Brazil'},
    'brasil': {'locale': 'brazil', 'iso2': 'BR', 'name': 'Brazil'},
    'united states': {'locale': 'usa', 'iso2': 'US', 'name': 'United States'},
    'usa': {'locale': 'usa', 'iso2': 'US', 'name': 'United States'},
    'united kingdom': {'locale': 'great_britain', 'iso2': 'GB', 'name': 'United Kingdom'},
    'uk': {'locale': 'great_britain', 'iso2': 'GB', 'name': 'United Kingdom'},
    'england': {'locale': 'great_britain', 'iso2': 'GB', 'name': 'United Kingdom'},
    'germany': {'locale': 'germany', 'iso2': 'DE', 'name': 'Germany'},
    'deutschland': {'locale': 'germany', 'iso2': 'DE', 'name': 'Germany'},
    'spain': {'locale': 'spain', 'iso2': 'ES', 'name': 'Spain'},
    'españa': {'locale': 'spain', 'iso2': 'ES', 'name': 'Spain'},
    'espana': {'locale': 'spain', 'iso2': 'ES', 'name': 'Spain'},
    'italy': {'locale': 'italy', 'iso2': 'IT', 'name': 'Italy'},
    'italia': {'locale': 'italy', 'iso2': 'IT', 'name': 'Italy'},
    'france': {'locale': 'france', 'iso2': 'FR', 'name': 'France'},
    'portugal': {'locale': 'portugal', 'iso2': 'PT', 'name': 'Portugal'},
    'china': {'locale': 'china', 'iso2': 'CN', 'name': 'China'},
    'india': {'locale': 'india', 'iso2': 'IN', 'name': 'India'},
    'japan': {'locale': 'japan', 'iso2': 'JP', 'name': 'Japan'},
    'south korea': {'locale': 'korea', 'iso2': 'KR', 'name': 'South Korea'},
    'korea': {'locale': 'korea', 'iso2': 'KR', 'name': 'South Korea'},
    'australia': {'locale': 'great_britain', 'iso2': 'AU', 'name': 'Australia'},
    'canada': {'locale': 'usa', 'iso2': 'CA', 'name': 'Canada'},
    'netherlands': {'locale': 'the_netherlands', 'iso2': 'NL', 'name': 'Netherlands'},
    'holland': {'locale': 'the_netherlands', 'iso2': 'NL', 'name': 'Netherlands'},
    'switzerland': {'locale': 'swiss', 'iso2': 'CH', 'name': 'Switzerland'},
    'sweden': {'locale': 'sweden', 'iso2': 'SE', 'name': 'Sweden'},
    'norway': {'locale': 'norway', 'iso2': 'NO', 'name': 'Norway'},
    'denmark': {'locale': 'denmark', 'iso2': 'DK', 'name': 'Denmark'},
    'finland': {'locale': 'finland', 'iso2': 'FI', 'name': 'Finland'},
    'poland': {'locale': 'poland', 'iso2': 'PL', 'name': 'Poland'},
    'austria': {'locale': 'austria', 'iso2': 'AT', 'name': 'Austria'},
    'belgium': {'locale': 'belgium', 'iso2': 'BE', 'name': 'Belgium'},
    'ireland': {'locale': 'ireland', 'iso2': 'IE', 'name': 'Ireland'},
    'russia': {'locale': 'russia', 'iso2': 'RU', 'name': 'Russia'},
    'mexico': {'locale': 'spain', 'iso2': 'MX', 'name': 'Mexico'},
    'argentina': {'locale': 'spain', 'iso2': 'AR', 'name': 'Argentina'},
    'chile': {'locale': 'spain', 'iso2': 'CL', 'name': 'Chile'},
    'colombia': {'locale': 'spain', 'iso2': 'CO', 'name': 'Colombia'},
    'tunisia': {'locale': 'france', 'iso2': 'TN', 'name': 'Tunisia'},
    'israel': {'locale': 'israel', 'iso2': 'IL', 'name': 'Israel'}
}

# Explicit ISO country codes mapping for when a code appears as an exact value or bounded code
EXACT_ISO_DATA = {
    'br': {'locale': 'brazil', 'iso2': 'BR', 'name': 'Brazil'},
    'bra': {'locale': 'brazil', 'iso2': 'BR', 'name': 'Brazil'},
    'us': {'locale': 'usa', 'iso2': 'US', 'name': 'United States'},
    'usa': {'locale': 'usa', 'iso2': 'US', 'name': 'United States'},
    'gb': {'locale': 'great_britain', 'iso2': 'GB', 'name': 'United Kingdom'},
    'gbr': {'locale': 'great_britain', 'iso2': 'GB', 'name': 'United Kingdom'},
    'de': {'locale': 'germany', 'iso2': 'DE', 'name': 'Germany'},
    'deu': {'locale': 'germany', 'iso2': 'DE', 'name': 'Germany'},
    'es': {'locale': 'spain', 'iso2': 'ES', 'name': 'Spain'},
    'esp': {'locale': 'spain', 'iso2': 'ES', 'name': 'Spain'},
    'fr': {'locale': 'france', 'iso2': 'FR', 'name': 'France'},
    'fra': {'locale': 'france', 'iso2': 'FR', 'name': 'France'},
    'it': {'locale': 'italy', 'iso2': 'IT', 'name': 'Italy'},
    'ita': {'locale': 'italy', 'iso2': 'IT', 'name': 'Italy'},
    'pt': {'locale': 'portugal', 'iso2': 'PT', 'name': 'Portugal'},
    'prt': {'locale': 'portugal', 'iso2': 'PT', 'name': 'Portugal'},
    'ca': {'locale': 'usa', 'iso2': 'CA', 'name': 'Canada'},
    'can': {'locale': 'usa', 'iso2': 'CA', 'name': 'Canada'},
    'au': {'locale': 'great_britain', 'iso2': 'AU', 'name': 'Australia'},
    'aus': {'locale': 'great_britain', 'iso2': 'AU', 'name': 'Australia'},
    'cn': {'locale': 'china', 'iso2': 'CN', 'name': 'China'},
    'chn': {'locale': 'china', 'iso2': 'CN', 'name': 'China'},
    'in': {'locale': 'india', 'iso2': 'IN', 'name': 'India'},
    'ind': {'locale': 'india', 'iso2': 'IN', 'name': 'India'},
    'jp': {'locale': 'japan', 'iso2': 'JP', 'name': 'Japan'},
    'jpn': {'locale': 'japan', 'iso2': 'JP', 'name': 'Japan'},
    'kr': {'locale': 'korea', 'iso2': 'KR', 'name': 'South Korea'},
    'kor': {'locale': 'korea', 'iso2': 'KR', 'name': 'South Korea'},
    'mx': {'locale': 'spain', 'iso2': 'MX', 'name': 'Mexico'},
    'ar': {'locale': 'spain', 'iso2': 'AR', 'name': 'Argentina'},
    'cl': {'locale': 'spain', 'iso2': 'CL', 'name': 'Chile'},
    'co': {'locale': 'spain', 'iso2': 'CO', 'name': 'Colombia'}
}

# -----------------------------------------------------------------------------
# Persistent Cache Management (Guarantees NamSor Quota Preservation)
# -----------------------------------------------------------------------------
def load_gender_cache() -> dict:
    global _GENDER_CACHE
    if _GENDER_CACHE is not None:
        return _GENDER_CACHE

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = {}
    
    # 1. Load primary active cache if exists
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                cache = json.load(f)
        except Exception:
            cache = {}
    elif os.path.exists(os.path.join("logs", "gender_cache.json")):
        try:
            with open(os.path.join("logs", "gender_cache.json"), 'r', encoding='utf-8') as f:
                cache = json.load(f)
            save_gender_cache(cache)
        except Exception:
            cache = {}

    # 2. Seed from gender_cache_init.json (curated baseline lexicon) if present
    if os.path.exists(CACHE_INIT_FILE):
        try:
            with open(CACHE_INIT_FILE, 'r', encoding='utf-8') as f:
                init_cache = json.load(f)
                needs_save = False
                for k, v in init_cache.items():
                    if k not in cache:
                        cache[k] = v
                        needs_save = True
                if needs_save:
                    save_gender_cache(cache)
        except Exception:
            pass

    _GENDER_CACHE = cache
    return cache

def save_gender_cache(cache: dict):
    global _GENDER_CACHE
    _GENDER_CACHE = cache
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _build_gender_puac_statistical_blocks(authors_df: pd.DataFrame, articles_df: pd.DataFrame, final_thresh: float) -> list:
    """Build PUAC statistical blocks: Team Structure Distribution, Scissors z-test / Chi2, and Stratified Sample."""
    import math
    ext_lines = [
        f"• Theoretical Justification of Threshold: P(g) >= {final_thresh:.2f} (Minuzzo et al., 2026; Sebo, 2021; Santamaria & Mihaljevic, 2018)",
        "",
        "• 6.1. Article-Level Authorship Team Structure Distribution:",
    ]
    if not articles_df.empty and 'composition' in articles_df.columns:
        comp_vc = articles_df['composition'].value_counts()
        tot_art = len(articles_df)
        classified_art = int((~articles_df['composition'].isin(['Unknown / Unclassified', 'No Authors'])).sum())
        for cat_name, cat_cnt in comp_vc.items():
            pct_all = (cat_cnt / max(1, tot_art)) * 100.0
            pct_cls = (cat_cnt / max(1, classified_art)) * 100.0 if cat_name not in ['Unknown / Unclassified', 'No Authors'] else 0.0
            cls_note = f" ({pct_cls:5.1f}% of classified teams)" if cat_name not in ['Unknown / Unclassified', 'No Authors'] else ""
            ext_lines.append(f"    - {cat_name:<30}: {cat_cnt:>6,} articles ({pct_all:5.1f}% of corpus){cls_note}")
    else:
        ext_lines.append("    (No team composition records available)")

    ext_lines.append("")
    ext_lines.append("• 6.2. Scissors Effect Two-Proportion z-Test & Pearson Chi-Square (Multi-Author Cohort):")
    if not articles_df.empty and 'is_multi_author' in articles_df.columns:
        multi_df = articles_df[articles_df['is_multi_author'] == True]
        f1_known = multi_df[multi_df['first_author_gender'].isin(['female', 'male'])]
        f2_known = multi_df[multi_df['last_author_gender'].isin(['female', 'male'])]
        n1 = len(f1_known)
        n2 = len(f2_known)
        x1 = int((f1_known['first_author_gender'] == 'female').sum()) if n1 > 0 else 0
        x2 = int((f2_known['last_author_gender'] == 'female').sum()) if n2 > 0 else 0
        p1 = (x1 / n1) if n1 > 0 else 0.0
        p2 = (x2 / n2) if n2 > 0 else 0.0
        gap_pp = (p1 - p2) * 100.0
        if n1 > 0 and n2 > 0 and (x1 + x2) > 0 and (x1 + x2) < (n1 + n2):
            p_pool = (x1 + x2) / (n1 + n2)
            se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
            z_stat = (p1 - p2) / se if se > 0 else 0.0
            chi2_stat = z_stat ** 2
            p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
        else:
            z_stat, chi2_stat, p_val = 0.0, 0.0, 1.0
        sig_label = "STATISTICALLY SIGNIFICANT (p < 0.05)" if p_val < 0.05 else "NOT STATISTICALLY SIGNIFICANT (p >= 0.05)"
        ext_lines.extend([
            f"    - Multi-Author Papers Evaluated        : {len(multi_df):,} papers",
            f"    - Female First Author (Mentee/Lead)    : {x1:,} / {n1:,} known first authors ({p1*100:.2f}%)",
            f"    - Female Last Author (Senior PI/Chair) : {x2:,} / {n2:,} known last authors ({p2*100:.2f}%)",
            f"    - Scissors Effect Gap (First% - Last%) : {gap_pp:+.2f} percentage points",
            f"    - Two-Proportion z-Statistic           : z = {z_stat:+.4f}",
            f"    - Pearson Chi-Square (1 df)            : Chi^2 = {chi2_stat:.4f}",
            f"    - Two-Tailed p-Value                   : p = {p_val:.6f} -> {sig_label}",
        ])
    else:
        ext_lines.append("    (Insufficient multi-author records for hypothesis testing)")

    ext_lines.append("")
    ext_lines.append("• 6.3. Stratified Sample of Classified Author Mentions (Showing up to 30 mentions):")
    if not authors_df.empty:
        for idx_a, (_, r_a) in enumerate(authors_df.head(30).iterrows(), start=1):
            ext_lines.append(
                f"    [{idx_a:02d}] {str(r_a.get('full_name', ''))[:28]:<28} | ISO2: {str(r_a.get('country_iso2', 'N/A')):<4} | Role: {str(r_a.get('position', '')):<6} | Gender: {str(r_a.get('gender', '')):<8} | P(g)={float(r_a.get('probability', 0.0)):.2f} | Engine: {r_a.get('engine', '')}"
            )
    return ext_lines


def generate_gender_audit_log(results_dict: dict, strategy_name: str, final_thresh: float, **kwargs) -> str:
    """Generates a detailed, standardized PUAC audit log for gender inference execution."""
    from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer

    authors_df = results_dict.get('authors_df', pd.DataFrame())
    articles_df = results_dict.get('articles_df', pd.DataFrame())
    duration = results_dict.get('duration', 0.0)
    cache_hits = results_dict.get('cache_hits', 0)
    namsor_calls = results_dict.get('namsor_calls', 0)
    quota_saved = results_dict.get('quota_saved_pct', 100.0)
    is_partial = results_dict.get('is_partial', False)
    
    total_authors = len(authors_df)
    total_articles = len(articles_df)

    if not authors_df.empty and 'gender' in authors_df.columns:
        gender_counts = authors_df['gender'].value_counts().to_dict()
        female_count = gender_counts.get('female', 0)
        male_count = gender_counts.get('male', 0)
        unknown_count = gender_counts.get('unknown', 0)
        reliable_count = int(authors_df['reliable'].sum()) if 'reliable' in authors_df.columns else 0
        engine_counts = authors_df['engine'].value_counts().to_dict() if 'engine' in authors_df.columns else {}
    else:
        female_count = male_count = unknown_count = reliable_count = 0
        engine_counts = {}

    first_f = int(articles_df['first_author_female'].sum()) if not articles_df.empty and 'first_author_female' in articles_df.columns else 0
    first_m = int(articles_df['first_author_male'].sum()) if not articles_df.empty and 'first_author_male' in articles_df.columns else 0
    last_f = int(articles_df['last_author_female'].sum()) if not articles_df.empty and 'last_author_female' in articles_df.columns else 0
    last_m = int(articles_df['last_author_male'].sum()) if not articles_df.empty and 'last_author_male' in articles_df.columns else 0

    log_lines = build_audit_header(
        module_title="Author Gender Demographics and Diversity Audit",
        module_code="MOD-08-GENDER-DEMOGRAPHICS",
        duration_sec=duration,
        input_rows=total_articles,
        output_rows=total_articles,
        extra_meta={
            "Execution Status": "PARTIAL CHECKPOINT (Interrupted)" if is_partial else "COMPLETE SUCCESS",
            "Author Mentions Processed": f"{total_authors:,}",
            "Reliable Classifications": f"{reliable_count:,} ({((reliable_count/total_authors)*100 if total_authors else 0):.1f}%)",
            "Inference Strategy": strategy_name,
        },
    )

    log_lines.extend(
        build_parameter_ledger({
            "Gender Probability Threshold P(g)": f">={final_thresh:.2f} (Minuzzo et al., 2026; Sebo, 2021; Santamaria & Mihaljevic, 2018)",
            "Strategy Name": strategy_name,
            "Classification Engines": "Gender-Guesser / NamSor / Persistent JSON Cache",
            "Cache Optimization": f"{cache_hits:,} hits ({quota_saved:.1f}% quota saved)",
        })
    )

    log_lines.extend([
        "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
        "  3.1. Author-Level Demographic Breakdown & Cache Utilization:",
        f"    - Female Authors       : {female_count:>8,} ({((female_count/total_authors)*100 if total_authors else 0):5.1f}%)",
        f"    - Male Authors         : {male_count:>8,} ({((male_count/total_authors)*100 if total_authors else 0):5.1f}%)",
        f"    - Unknown/Unsure       : {unknown_count:>8,} ({((unknown_count/total_authors)*100 if total_authors else 0):5.1f}%)",
        f"    - Persistent Cache Hits: {cache_hits:>8,} ({((cache_hits/total_authors)*100 if total_authors else 0):5.1f}%)",
        f"    - External API Calls   : {namsor_calls:>8,} ({((namsor_calls/total_authors)*100 if total_authors else 0):5.1f}%)",
    ])
    for eng, cnt in engine_counts.items():
        log_lines.append(f"      * Engine '{eng}': {cnt:,} mentions ({((cnt/total_authors)*100 if total_authors else 0):.1f}%)")

    log_lines.extend([
        "",
        "  3.2. Team Structure Breakdown (Articles):",
    ])
    if not articles_df.empty and 'composition' in articles_df.columns:
        comp_vc = articles_df['composition'].value_counts()
        tot_art = len(articles_df)
        classified_art = int((~articles_df['composition'].isin(['Unknown / Unclassified', 'No Authors'])).sum())
        for cat_name, cat_cnt in comp_vc.items():
            pct_all = (cat_cnt / max(1, tot_art)) * 100.0
            pct_cls = (cat_cnt / max(1, classified_art)) * 100.0 if cat_name not in ['Unknown / Unclassified', 'No Authors'] else 0.0
            cls_note = f" ({pct_cls:5.1f}% of classified teams)" if cat_name not in ['Unknown / Unclassified', 'No Authors'] else ""
            log_lines.append(f"    - {cat_name:<30}: {cat_cnt:>6,} articles ({pct_all:5.1f}% of corpus){cls_note}")
    else:
        log_lines.append("    (No team composition records available)")

    log_lines.extend([
        "",
        "  3.3. Career Progression & Scissors Effect Statistical Hypothesis Test:",
        f"    - Female First Author (Lead/Mentee) : {first_f:>6,} articles ({((first_f/total_articles)*100 if total_articles else 0):5.1f}%)",
        f"    - Female Last Author (Senior PI)    : {last_f:>6,} articles ({((last_f/total_articles)*100 if total_articles else 0):5.1f}%)",
        f"    - Scissors Effect Gap (First - Last): {((first_f - last_f)/total_articles*100 if total_articles else 0):+5.1f} percentage points",
    ])

    if not articles_df.empty and 'is_multi_author' in articles_df.columns:
        import math
        multi_df = articles_df[articles_df['is_multi_author'] == True]
        f1_known = multi_df[multi_df['first_author_gender'].isin(['female', 'male'])]
        f2_known = multi_df[multi_df['last_author_gender'].isin(['female', 'male'])]
        n1 = len(f1_known)
        n2 = len(f2_known)
        x1 = int((f1_known['first_author_gender'] == 'female').sum()) if n1 > 0 else 0
        x2 = int((f2_known['last_author_gender'] == 'female').sum()) if n2 > 0 else 0
        p1 = (x1 / n1) if n1 > 0 else 0.0
        p2 = (x2 / n2) if n2 > 0 else 0.0
        gap_pp = (p1 - p2) * 100.0
        if n1 > 0 and n2 > 0 and (x1 + x2) > 0 and (x1 + x2) < (n1 + n2):
            p_pool = (x1 + x2) / (n1 + n2)
            se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
            z_stat = (p1 - p2) / se if se > 0 else 0.0
            chi2_stat = z_stat ** 2
            p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
        else:
            z_stat, chi2_stat, p_val = 0.0, 0.0, 1.0
        sig_label = "STATISTICALLY SIGNIFICANT (p < 0.05)" if p_val < 0.05 else "NOT STATISTICALLY SIGNIFICANT (p >= 0.05)"
        log_lines.extend([
            f"    - Multi-Author Cohort Evaluated     : {len(multi_df):,} papers",
            f"    - Known Lead Authors (Female/Known) : {x1:,} / {n1:,} ({p1*100:.2f}%)",
            f"    - Known Senior PI (Female/Known)    : {x2:,} / {n2:,} ({p2*100:.2f}%)",
            f"    - Known Scissors Gap (p1 - p2)      : {gap_pp:+.2f} percentage points",
            f"    - Two-Proportion z-Statistic        : z = {z_stat:+.4f}",
            f"    - Pearson Chi-Square (1 df)         : Chi^2 = {chi2_stat:.4f}",
            f"    - Two-Tailed p-Value                : p = {p_val:.6f} -> {sig_label}",
        ])
    else:
        log_lines.append("    (Insufficient multi-author records for hypothesis testing)")

    log_lines.append("-" * 88)

    log_lines.extend([
        "[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]",
        "  4.1. Stratified Sample of Classified Author Mentions (Showing up to 30 mentions):",
    ])
    if not authors_df.empty:
        for idx_a, (_, r_a) in enumerate(authors_df.head(30).iterrows(), start=1):
            log_lines.append(
                f"    [{idx_a:02d}] {str(r_a.get('full_name', ''))[:28]:<28} | ISO2: {str(r_a.get('country_iso2', 'N/A')):<4} | Role: {str(r_a.get('position', '')):<6} | Gender: {str(r_a.get('gender', '')):<8} | P(g)={float(r_a.get('probability', 0.0)):.2f} | Engine: {r_a.get('engine', '')}"
            )

    disambiguated_count = results_dict.get('disambiguated_count', 0)
    disambiguation_log = results_dict.get('disambiguation_log', [])
    if disambiguated_count > 0:
        log_lines.extend([
            "",
            f"  4.2. Disambiguated Author Mentions (Showing up to 30 of {disambiguated_count:,}):",
        ])
        for entry in disambiguation_log[:30]:
            log_lines.append(f"    * {entry}")

    log_lines.extend(build_audit_footer("MOD-08-GENDER-DEMOGRAPHICS"))
    return "\n".join(log_lines)

# -----------------------------------------------------------------------------
# Author Parsing & First/Last Name Extraction
# -----------------------------------------------------------------------------
# Author Parsing & Multi-Author Delimiter Splitting
# -----------------------------------------------------------------------------
# Academic degrees, titles, and credentials that should not be treated as author names
from utils.author_utils import (
    ACADEMIC_DEGREES_AND_TITLES,
    is_degree_token,
    strip_academic_degrees,
    contains_non_latin,
    romanize_text,
    clean_author_text,
    norm_surname,
    split_authors_string,
    is_initial_token,
    extract_name_parts,
    author_has_initials,
    has_no_authors,
    standardize_author_name,
    standardize_author_string,
    flush_author_caches,
    load_oa_authors_cache,
    save_oa_authors_cache,
    load_oa_author_entities_cache,
    save_oa_author_entities_cache,
    load_orcid_cache,
    save_orcid_cache,
    load_ss_authors_cache,
    save_ss_authors_cache,
    fetch_orcid_author_profile,
    fetch_openalex_author_entities_batch,
    prefetch_authors_and_orcids_for_works,
    fetch_semanticscholar_authors_for_doi,
    fetch_openalex_authorships_batch,
    disambiguate_paper_authors,
    _clean_orcid_id,
)

def _resolve_single_country_info(text: str) -> tuple:
    val = text.strip().lower()
    if not val:
        return None, None, None
        
    val_clean = val.strip(' ,;.-')
    if val_clean in EXACT_ISO_DATA:
        d = EXACT_ISO_DATA[val_clean]
        return d['locale'], d['iso2'], d['name']
        
    # Full country names
    for key, data in COUNTRY_DATA.items():
        if re.search(r'\b' + re.escape(key) + r'\b', val):
            return data['locale'], data['iso2'], data['name']
            
    # Prominent institutions/cities for Brazil fallback
    if re.search(r'\b(universidade federal|instituto federal|universidade estadual|univ federal|usp|unicamp|unesp|ufrj|ufmg|ufrgs|ufsc|ufpr|ufpe|unb|ufba|ufc|ufscar|unifesp|puc-sp|puc-rio|pucrs|puc-pr|pucpr|pontifícia universidade católica|pontificia universidade catolica|fiocruz|inpe|embrapa)\b', val):
        return 'brazil', 'BR', 'Brazil'
        
    # Prominent institutions for Canada
    if re.search(r'\b(école de technologie supérieure|ecole de technologie superieure|ets montreal|quebec|montreal)\b', val):
        return 'usa', 'CA', 'Canada'
        
    return None, None, None

def extract_article_country_info(row: pd.Series) -> tuple:
    """Extracts (country_locale, country_iso2, display_country_name) strictly from author-bound fields (Country, Address, Affiliations).
    Supports semicolon-delimited countries/affiliations.
    Conference 'Location' is strictly excluded to prevent misattributing conference venue to author origin."""
    for col in ['Country', 'Address', 'Affiliations']:
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            raw_val = str(row[col]).strip()
            
            # If semicolon-separated, check each piece
            if ';' in raw_val:
                pieces = [p.strip() for p in raw_val.split(';') if p.strip()]
                for p in pieces:
                    loc, iso2, name = _resolve_single_country_info(p)
                    if name:
                        return loc, iso2, name
            else:
                loc, iso2, name = _resolve_single_country_info(raw_val)
                if name:
                    return loc, iso2, name
                
    return None, None, 'Unknown'

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Classification Engines (NamSor API v2 + Locality Intelligence)
# -----------------------------------------------------------------------------
def classify_gender_namsor_single(first_name: str, last_name: str = "", country_iso2: str = None, api_key: str = None) -> dict:
    """Queries NamSor v2 API for a single name endpoint (geo or generic)."""
    if not api_key:
        return {'gender': 'unknown', 'probability': 0.0, 'engine': 'NamSor (No Key)'}

    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'X-API-KEY': api_key.strip()
    }
    
    clean_fn = quote(first_name.strip())
    clean_ln = quote(last_name.strip() or 'author')

    # Use Geo endpoint if country ISO2 is available
    if country_iso2 and len(country_iso2) == 2:
        url = f"https://v2.namsor.com/NamSorAPIv2/api2/json/genderGeo/{clean_fn}/{clean_ln}/{country_iso2.upper()}"
        engine_label = f"NamSor API (Geo: {country_iso2.upper()})"
    else:
        url = f"https://v2.namsor.com/NamSorAPIv2/api2/json/gender/{clean_fn}/{clean_ln}"
        engine_label = "NamSor API (Generic)"

    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            return {
                'gender': str(data.get('likelyGender', 'unknown')).lower(),
                'probability': float(data.get('probabilityCalibrated', 0.0)),
                'engine': engine_label
            }
        elif resp.status_code in [401, 403]:
            return {
                'gender': 'unknown', 
                'probability': 0.0, 
                'engine': f'NamSor Quota/Auth Error ({resp.status_code})', 
                'is_quota_error': True, 
                'error_type': 'quota',
                'error_msg': f'NamSor Quota or Key Error ({resp.status_code})'
            }
        else:
            return {'gender': 'unknown', 'probability': 0.0, 'engine': f'NamSor HTTP {resp.status_code}'}
    except Exception:
        return {'gender': 'unknown', 'probability': 0.0, 'engine': 'NamSor Network Error'}

def classify_gender_namsor_adaptive(
    first_name: str, 
    last_name: str = "", 
    country_iso2: str = None, 
    api_key: str = None, 
    threshold: float = 0.75
) -> dict:
    """
    Queries NamSor v2 API with locality intelligence and automatic generic fallback.
    If a country-specific query does not meet the threshold (or returns unknown),
    it automatically queries the global generic endpoint so that nationality/locality
    is never an impediment to high-confidence classification.
    """
    if not api_key or not api_key.strip():
        return {'gender': 'unknown', 'probability': 0.0, 'engine': 'NamSor (No Key)'}

    # 1. If country_iso2 is provided, try country-specific query first
    if country_iso2 and len(country_iso2) == 2:
        geo_res = classify_gender_namsor_single(first_name, last_name, country_iso2=country_iso2, api_key=api_key)
        
        # Stop immediately if critical quota / auth error
        if geo_res.get('is_quota_error') or 'Quota/Auth Error' in geo_res.get('engine', ''):
            return geo_res
            
        geo_gender = geo_res.get('gender', 'unknown')
        geo_prob = geo_res.get('probability', 0.0)
        
        # If locality query meets the acceptance threshold, accept immediately
        if geo_gender in ['male', 'female'] and geo_prob >= threshold:
            return geo_res
            
        # 2. Locality was uncertain or below threshold -> fallback to global generic NamSor endpoint
        gen_res = classify_gender_namsor_single(first_name, last_name, country_iso2=None, api_key=api_key)
        if gen_res.get('is_quota_error') or 'Quota/Auth Error' in gen_res.get('engine', ''):
            return gen_res
            
        gen_gender = gen_res.get('gender', 'unknown')
        gen_prob = gen_res.get('probability', 0.0)
        
        # If generic query meets threshold or provides higher confidence, use generic result
        if (gen_gender in ['male', 'female'] and gen_prob >= threshold) or (gen_prob > geo_prob and gen_gender in ['male', 'female']):
            gen_res['engine'] = 'NamSor API (Generic Fallback)'
            return gen_res
            
        # Otherwise retain the highest confidence result
        return geo_res if geo_prob >= gen_prob else gen_res

    # No country specified: query generic global endpoint directly
    return classify_gender_namsor_single(first_name, last_name, country_iso2=None, api_key=api_key)

# Alias for backwards compatibility
classify_gender_namsor = classify_gender_namsor_adaptive

# -----------------------------------------------------------------------------
# Classification Resolver (Cache First -> NamSor API Adaptive Locality Fallback)
# -----------------------------------------------------------------------------
def classify_author_gender(
    first_name: str,
    last_name: str,
    country_iso2: str,
    gender_cache: dict,
    namsor_api_key: str = None,
    threshold: float = 0.75,
    **kwargs
) -> tuple:
    """
    Classifies author gender prioritizing verified local cache, followed by NamSor API:
    1. Check Local Cache:
       - Country-specific cache key: `{first_name}_{country_iso2}`
       - Generic cache key: `{first_name}`
       If found with probability >= threshold and in ['male', 'female'], accepted with 0 API calls!
    2. If Uncached or below threshold and NamSor API key provided:
       - Query NamSor adaptively (geo-localized with automatic generic fallback).
       - Store results in cache under both country and generic keys as appropriate.
    3. If no API key provided (Offline / Local Cache mode):
       - Use best available cached entry, or mark as unknown.
    Returns (result_dict, source_type) where source_type is 'cache', 'namsor', or 'namsor_error'.
    """
    fn_lower = first_name.strip().lower()
    
    # 1. Check Cache:
    # A) Specific country key
    if country_iso2:
        c_key = f"{fn_lower}_{country_iso2.strip().lower()}"
        if c_key in gender_cache:
            res = gender_cache[c_key].copy()
            if res.get('probability', 0.0) >= threshold and res.get('gender') in ['male', 'female']:
                res['reliable'] = True
                return res, 'cache'
                
    # B) Generic key
    if fn_lower in gender_cache:
        cached_entry = gender_cache[fn_lower]
        if cached_entry.get('probability', 0.0) >= threshold and cached_entry.get('gender') in ['male', 'female']:
            res = cached_entry.copy()
            res['reliable'] = True
            return res, 'cache'

    # 2. If uncached/sub-threshold and NamSor API key is active
    if namsor_api_key and namsor_api_key.strip():
        namsor_res = classify_gender_namsor_adaptive(
            first_name=first_name, 
            last_name=last_name, 
            country_iso2=country_iso2, 
            api_key=namsor_api_key, 
            threshold=threshold
        )
        
        # Check for Quota or Authentication errors
        if namsor_res.get('is_quota_error') or 'Quota/Auth Error' in namsor_res.get('engine', ''):
            err_msg = namsor_res.get('error_msg', 'NamSor Quota Exhausted or Invalid API Key')
            return {'gender': 'unknown', 'probability': 0.0, 'engine': err_msg, 'is_quota_error': True, 'error_msg': err_msg}, 'namsor_error'

        # Cache NamSor result
        if 'Error' not in namsor_res.get('engine', '') and 'HTTP 40' not in namsor_res.get('engine', ''):
            if country_iso2:
                gender_cache[f"{fn_lower}_{country_iso2.strip().lower()}"] = namsor_res
            if namsor_res.get('probability', 0.0) >= threshold or not country_iso2:
                gender_cache[fn_lower] = namsor_res
                
            res = namsor_res.copy()
            res['reliable'] = (res.get('probability', 0.0) >= threshold and res.get('gender') in ['male', 'female'])
            if not res['reliable']:
                res['gender'] = 'unknown'
            return res, 'namsor'

    # 3. Local Cache Only Mode (no API key or network disabled)
    res = {'gender': 'unknown', 'probability': 0.0, 'engine': 'Uncached (Local Cache Mode)'}
    found_in_cache = False
    if country_iso2 and f"{fn_lower}_{country_iso2.strip().lower()}" in gender_cache:
        res = gender_cache[f"{fn_lower}_{country_iso2.strip().lower()}"].copy()
        found_in_cache = True
    elif fn_lower in gender_cache:
        res = gender_cache[fn_lower].copy()
        found_in_cache = True

    res['reliable'] = (res.get('probability', 0.0) >= threshold and res.get('gender') in ['male', 'female'])
    if not res['reliable']:
        res['gender'] = 'unknown'
        # If it was in cache but sub-threshold or ambiguous, or not in cache at all
        if not found_in_cache:
            return res, 'cache_miss'
        return res, 'cache_subthreshold'
    return res, 'cache'

# Alias for backwards compatibility
classify_author_gender_hybrid = classify_author_gender

# -----------------------------------------------------------------------------
# Main Feature Presentation
# -----------------------------------------------------------------------------
@st.cache_data(max_entries=10, show_spinner=False)
def _count_unstandardized_authors(authors_col: pd.Series) -> int:
    mask = authors_col.apply(
        lambda x: (not has_no_authors(x)) and author_has_initials(x) if (pd.notna(x) and str(x).strip()) else False
    )
    return int(mask.sum())


def show(df: pd.DataFrame):
    st.markdown("""
    <div style="margin-bottom: 15px;">
        <h2 style="font-size: 24px; font-weight: 700; color: #1E293B; margin-bottom: 4px;">
            <i class="bi bi-gender-ambiguous" style="color: #697aa2;"></i> Authorship Gender Disparity & Demographic Mapping
        </h2>
        <div style="color: #64748B; font-size: 14px;">
            Automated gender inference from first names with locational intelligence, career progression analysis (first vs. last author), 
            thematic alignment, and Cochran sample validation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if df is None or df.empty:
        st.warning("⚠️ No dataset active in memory. Please upload and load your bibliographic records in the Data Preparation hub.")
        return

    # Check for Author column
    if 'Author' not in df.columns:
        st.error("🚨 The dataset does not contain an **Author** column. Please ensure author names are populated before running gender mapping.")
        return

    # Focus Mode Banner
    if 'focus_topics' in st.session_state and len(st.session_state.focus_topics) > 0:
        topic_str = ", ".join([str(t) for t in st.session_state.focus_topics])
        st.info(f"🎯 **Global Focus Mode Active:** Analyzing author gender disparity specifically for **Topic(s): [{topic_str}]** ({len(df)} articles).")

    # Load persistent cache for badge info
    gender_cache = load_gender_cache()
    cached_names_count = len(gender_cache)

    # Check for recent NamSor error
    if 'gender_error' in st.session_state:
        g_err = st.session_state.gender_error
        
        res_payload = st.session_state.get('gender_analysis_results')
        if res_payload and 'unique_authors' in res_payload:
            u_list = res_payload.get('unique_authors', [])
            total_u = len(u_list)
            pending_u = sum(1 for a in u_list if a.get('gender') == 'unclassified')
            classified_u = total_u - pending_u
        else:
            total_u = g_err.get('total_unique_names', len(df))
            classified_u = g_err.get('cached_resolved', 0) + g_err.get('api_resolved', g_err.get('processed_authors', 0))
            pending_u = g_err.get('pending_names', max(0, total_u - classified_u))

        err_msg = g_err.get('message', 'NamSor monthly quota reached or API key invalid.')
        err_title = g_err.get('title', 'NamSor API Quota / Authentication Error')

        c_err_box, c_err_btn = st.columns([0.88, 0.12])
        with c_err_box:
            st.error(
                f"🛑 **{err_title}**\n\n"
                f"**Details:** `{err_msg}`\n\n"
                f"💾 **Work Preserved & Cached:**\n"
                f"- **{classified_u:,} unique author names** successfully classified and safely cached in `utils/cache/gender_cache.json`.\n"
                f"- **{pending_u:,} unique author names** are currently **Pending API / Unclassified** (quota stopped before these could be queried).\n"
                f"- **Full Dataset Processed:** All {len(df):,} articles have been mapped with available classifications in the dashboard below.\n\n"
                f"👉 **Next Step to Complete:** Enter a new **NamSor API Key** below and click **Run Gender Inference Pipeline**. The pipeline will automatically skip all cached names and **only consume quota for the remaining {pending_u:,} pending names**.\n\n"
                f"*(Alternatively, you can switch to **Local Cache Only (Offline)** mode to analyze the corpus using only verified local classifications).*"
            )
        with c_err_btn:
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            if st.button("✕ Dismiss", key="btn_dismiss_gender_err", help="Dismiss this warning banner"):
                del st.session_state['gender_error']
                st.rerun()

    with st.expander("⚠️ Methodological Note: Gender Inference & Inclusivity", expanded=False):
        st.markdown(
            """
            This tool relies on automated algorithms that infer gender based on first names using historical societal name-gender associations. Consequently, this approach inevitably imposes a strict binary framework (male or female) and inherently excludes non-binary and transgender identities. 
            
            We recognize this limitation and want to clarify that what is being measured is the social association between names and genders, rather than an individual's true self-identified gender.
            """
        )

    # 1. Pipeline Configuration Panel
    is_panel_expanded = ('gender_analysis_results' not in st.session_state) or ('gender_error' in st.session_state)
    with st.expander("⚙️ NamSor Inference Engine & Persistent Cache Configuration", expanded=is_panel_expanded):
        st.markdown(f"""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #697aa2; padding: 10px 14px; border-radius: 6px; margin-bottom: 14px; font-size: 13px; color: #334155;">
            <b>🛡️ NamSor API & Locality Intelligence:</b> The pipeline queries the verified persistent cache first, consuming zero API credits for previously resolved names. 
            Uncached names are queried via <b>NamSor v2</b> with author-bound geo-localization (ISO-2 country codes). 
            If a localized query does not meet the acceptance threshold (e.g. international researchers affiliated abroad), 
            the system <b>automatically falls back to global generic inference</b>, ensuring locality is never an impediment to high-confidence classification.
            <br><span style="color: #64748B; font-size: 12px;">💾 Persistent Cache: <b>{cached_names_count:,} unique names</b> currently saved locally in <code>utils/cache/gender_cache.json</code>.</span>
        </div>
        """, unsafe_allow_html=True)

        c_conf1, c_conf2 = st.columns([1.2, 1.8], gap="medium")
        
        with c_conf1:
            mode_choice = st.radio(
                "Inference Strategy",
                [
                    "NamSor API + Persistent Cache",
                    "Local Cache Only (Offline)"
                ],
                help="NamSor API queries the persistent cache first and calls NamSor API only for uncached names. Local Cache Only never makes network calls."
            )
            
            namsor_api_key_input = ""
            if "NamSor API" in mode_choice:
                namsor_api_key_input = st.text_input(
                    "NamSor API Key", 
                    type="password", 
                    placeholder="Enter NamSor API key...",
                    help="Obtain at namsor.com. 1,000 free calls/month. Classified names are saved permanently to local cache."
                )

        with c_conf2:
            final_thresh_pct = st.slider(
                "NamSor Acceptance Threshold (%)",
                min_value=50,
                max_value=95,
                value=int(DEFAULT_CONFIDENCE_THRESHOLD * 100),
                step=5,
                help="Names with NamSor calibrated probability below this threshold are marked as 'Unknown' ([Minuzzo et al. 2026](https://doi.org/10.5753/reviews.2026.6779) recommends 75%)."
            )
            final_threshold = final_thresh_pct / 100.0

        # Check if unstandardized author names are present (cached)
        unstandardized_count = _count_unstandardized_authors(df['Author']) if 'Author' in df.columns else 0
        
        if unstandardized_count > 0:
            c_gadv1, c_gadv2 = st.columns([3.4, 1.6])
            with c_gadv1:
                st.markdown(f"""
                <div style="background-color: #FEF3C7; border: 1px solid #FDE68A; border-left: 4px solid #D97706; padding: 10px 14px; border-radius: 6px; font-size: 13px; color: #92400E;">
                    <b>⚠️ Unexpanded Author Initials Detected ({unstandardized_count:,} articles):</b><br>
                    Authors with initials yield higher classification confidence when expanded to verified full names. 
                    You can disambiguate them via OpenAlex now, or proceed immediately with current names.
                </div>
                """, unsafe_allow_html=True)
            with c_gadv2:
                st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)
                if st.button("✨ Disambiguate (OpenAlex)", key="btn_gender_disambiguate_oa", icon=":material/magic_button:", width="stretch", help="Run OpenAlex author disambiguation across the corpus to expand initials into full names before running gender analysis."):
                    from core.enrichment import run_enrichment_for_ui, render_enrichment_feedback
                    with st.spinner("Enriching author initials with OpenAlex..."):
                        proc_df, enrich_warnings, enrich_err = run_enrichment_for_ui(
                            st.session_state.master_df,
                            ['Author'],
                            st.session_state.get('execution_logs', []),
                            file_manifest=st.session_state.get('file_manifest', {}),
                            is_ultimate=False,
                        )
                        if enrich_err:
                            render_enrichment_feedback()
                        else:
                            if not enrich_warnings:
                                st.session_state.has_unstandardized_authors = False
                                st.toast("Author initials expanded to full verified names!", icon="🎉")
                            else:
                                st.toast("Partial author disambiguation saved (OpenAlex quota reached).", icon="⚠️")
                            st.rerun()

        run_btn = st.button("Run Gender Inference Pipeline", type="primary", icon=":material/play_arrow:", width="stretch")

    # 2. Execution Logic
    if run_btn or 'gender_analysis_results' not in st.session_state:
        if run_btn:
            gender_cache = load_gender_cache()
            
            progress_bar = st.progress(0, text="Initializing gender inference pipeline...")
            
            total_rows = len(df)
            parsed_authors = [] # list of dicts for author directory
            article_assessments = [] # list of dicts for article-level assessment
            unique_authors_seen = {} # full_name -> stats
            
            start_t = time.time()
            cache_hits_count = 0
            cache_misses_count = 0
            offline_hits_count = 0
            namsor_calls_count = 0
            disambiguated_count = 0
            disambiguation_log = []
            
            # Phase 1: Pre-process and collect all unique names to prevent rework
            progress_bar.progress(0.05, text="Parsing authors and deduplicating names...")
            all_articles_data = []
            unique_names_map = {} # (first_n, last_n, country_iso2) -> a_info dict
            
            for idx, row in df.reset_index().iterrows():
                orig_idx = row.get('index', idx)
                title = str(row.get('Title', 'Untitled Record'))
                from utils.formatters import clean_year_value
                year = clean_year_value(row.get('Publication Year', '')) or 'Unknown'
                authors_str = str(row.get('Author', ''))
                country_loc, country_iso2, display_country = extract_article_country_info(row)
                
                if not authors_str or authors_str.strip() == '' or authors_str.lower() == 'nan':
                    continue

                raw_author_list = split_authors_string(authors_str)
                
                # Fast local pass: Apply manual user overrides and ensure Western format without network queries
                resolved_authors_list, was_enriched = disambiguate_paper_authors(raw_author_list, oa_authorships=[])
                new_author_str = "; ".join([a['full_name'] for a in resolved_authors_list])
                if new_author_str and new_author_str != authors_str:
                    try:
                        df.at[orig_idx, 'Author'] = new_author_str
                    except Exception:
                        pass
                    if 'master_df' in st.session_state and st.session_state.master_df is not None:
                        try:
                            st.session_state.master_df.at[orig_idx, 'Author'] = new_author_str
                        except Exception:
                            pass
                if was_enriched:
                    for ra in resolved_authors_list:
                        if ra.get('was_enriched'):
                            disambiguated_count += 1
                            disambiguation_log.append(f"'{title[:45]}...': {ra['last_name']} -> {ra['full_name']}")

                all_articles_data.append({
                    'idx': idx, 'orig_idx': orig_idx, 'title': title, 'year': year, 
                    'country_iso2': country_iso2, 'display_country': display_country, 
                    'resolved_authors_list': resolved_authors_list, 'raw_author_list': raw_author_list
                })
                
                for a_info in resolved_authors_list:
                    if not a_info['is_initial'] and a_info['first_name']:
                        key = (a_info['first_name'], a_info['last_name'], country_iso2)
                        if key not in unique_names_map:
                            unique_names_map[key] = {
                                'first_name': a_info['first_name'],
                                'last_name': a_info['last_name'],
                                'country_iso2': country_iso2
                            }
                            
                if idx % 15 == 0:
                    pct = 0.05 + 0.15 * (idx / total_rows)
                    progress_bar.progress(pct, text=f"Parsing article {idx+1}/{total_rows}...")
                    
            # Phase 2: Resolve names from Cache vs API
            active_key = namsor_api_key_input if "NamSor API" in mode_choice else ""
            name_resolutions = {} # key -> (res, source_type)
            
            # First, check cache instantly for all unique names
            uncached_names = []
            progress_bar.progress(0.25, text=f"Checking local cache for {len(unique_names_map)} unique names...")
            for key, info in unique_names_map.items():
                res, source_type = classify_author_gender(
                    first_name=info['first_name'],
                    last_name=info['last_name'],
                    country_iso2=info['country_iso2'],
                    gender_cache=gender_cache,
                    namsor_api_key="", # Check cache only!
                    threshold=final_threshold
                )
                if source_type == 'cache':
                    name_resolutions[key] = (res, source_type)
                else:
                    uncached_names.append(info)
                    name_resolutions[key] = (res, source_type) # store temporary miss
                    
            # Then query API concurrently for uncached names (optimizing network sleep time)
            if active_key and uncached_names:
                progress_bar.progress(0.3, text=f"Querying NamSor API for {len(uncached_names)} uncached names...")
                
                def fetch_api(info):
                    return info, classify_author_gender(
                        first_name=info['first_name'],
                        last_name=info['last_name'],
                        country_iso2=info['country_iso2'],
                        gender_cache=gender_cache,
                        namsor_api_key=active_key,
                        threshold=final_threshold
                    )
                
                import concurrent.futures
                has_api_error = False
                api_error_info = None
                with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                    futures = {executor.submit(fetch_api, info): info for info in uncached_names}
                    completed = 0
                    for future in concurrent.futures.as_completed(futures):
                        info, (res, source_type) = future.result()
                        key = (info['first_name'], info['last_name'], info['country_iso2'])
                        name_resolutions[key] = (res, source_type)
                        
                        if source_type == 'namsor_error':
                            has_api_error = True
                            api_error_info = res
                            executor.shutdown(wait=False, cancel_futures=True)
                            break
                            
                        completed += 1
                        if completed % 10 == 0 or completed == len(uncached_names):
                            progress_bar.progress(0.3 + 0.6 * (completed / len(uncached_names)), 
                                                  text=f"Querying NamSor API... ({completed}/{len(uncached_names)})")
                
                if has_api_error:
                    # Critical API error (Quota exceeded or invalid key)
                    # We will continue to Phase 3 to preserve partial work properly!
                    save_gender_cache(gender_cache)

            # Phase 3: Construct output
            progress_bar.progress(0.9, text="Finalizing composition analysis...")
            for data in all_articles_data:
                idx = data['idx']
                title = data['title']
                year = data['year']
                country_iso2 = data['country_iso2']
                display_country = data['display_country']
                resolved_authors_list = data['resolved_authors_list']
                raw_author_list = data['raw_author_list']
                
                article_authors = []
                for a_pos, a_info in enumerate(resolved_authors_list):
                    first_n = a_info['first_name']
                    last_n = a_info['last_name']
                    is_initial = a_info['is_initial']
                    full_a_name = a_info['full_name']
                    
                    if is_initial or not first_n:
                        res = {
                            'gender': 'unknown',
                            'probability': 0.0,
                            'reliable': False,
                            'engine': 'Initial / Abbreviated'
                        }
                    else:
                        key = (first_n, last_n, country_iso2)
                        res, source_type = name_resolutions[key]
                        
                        if source_type in ['cache_miss', 'cache_subthreshold'] and 'has_api_error' in locals() and has_api_error:
                            res = res.copy()
                            res['gender'] = 'unclassified'
                            res['engine'] = 'Pending API / Quota Error'
                            
                        if source_type == 'cache':
                            cache_hits_count += 1
                        elif source_type in ['cache_miss', 'cache_subthreshold']:
                            cache_misses_count += 1
                        elif source_type == 'namsor':
                            namsor_calls_count += 1

                    a_record = {
                        'article_index': idx,
                        'article_title': title,
                        'year': year,
                        'full_name': full_a_name,
                        'first_name': first_n or '',
                        'last_name': last_n or '',
                        'country': display_country,
                        'country_iso2': country_iso2 or '',
                        'gender': res.get('gender', 'unknown'),
                        'probability': res.get('probability', 0.0),
                        'reliable': res.get('reliable', False),
                        'engine': res.get('engine', 'Unknown'),
                        'position': 'first' if a_pos == 0 else ('last' if a_pos == len(raw_author_list) - 1 else 'middle')
                    }
                    parsed_authors.append(a_record)
                    article_authors.append(a_record)
                    
                    if full_a_name not in unique_authors_seen:
                        unique_authors_seen[full_a_name] = a_record

                # Analyze article composition
                m_count = sum(1 for a in article_authors if a['gender'] == 'male' and a['reliable'])
                f_count = sum(1 for a in article_authors if a['gender'] == 'female' and a['reliable'])
                unc_count = sum(1 for a in article_authors if a['gender'] == 'unclassified')
                u_count = sum(1 for a in article_authors if a['gender'] == 'unknown' or (not a['reliable'] and a['gender'] != 'unclassified'))
                tot_a = len(article_authors)
                
                first_g = article_authors[0]['gender'] if article_authors and article_authors[0]['reliable'] else 'unknown'
                last_g = article_authors[-1]['gender'] if article_authors and article_authors[-1]['reliable'] else 'unknown'
                
                # Composition category
                if tot_a == 0:
                    comp = "No Authors"
                elif tot_a == 1:
                    if m_count == 1:
                        comp = "Single Man"
                    elif f_count == 1:
                        comp = "Single Woman"
                    else:
                        comp = "Unknown / Unclassified"
                else:
                    if f_count > 0 and m_count == 0:
                        comp = "Multi-Author (Only Women)"
                    elif m_count > 0 and f_count == 0:
                        comp = "Multi-Author (Only Men)"
                    elif f_count > m_count:
                        comp = "Multi-Author (More Women)"
                    elif m_count > f_count:
                        comp = "Multi-Author (More Men)"
                    elif f_count == m_count and f_count > 0:
                        comp = "Multi-Author (Equal Gender)"
                    else:
                        comp = "Unknown / Unclassified"

                is_multi_author = (tot_a >= 2)

                article_assessments.append({
                    'article_index': idx,
                    'title': title,
                    'year': year,
                    'total_authors': tot_a,
                    'is_multi_author': is_multi_author,
                    'male_count': m_count,
                    'female_count': f_count,
                    'unknown_count': u_count,
                    'unclassified_count': unc_count,
                    'has_female': f_count > 0,
                    'has_male': m_count > 0,
                    'composition': comp,
                    'detailed_composition': comp,
                    'first_author_gender': first_g,
                    'last_author_gender': last_g,
                    'first_author_female': first_g == 'female',
                    'last_author_female': last_g == 'female',
                    'first_author_male': first_g == 'male',
                    'last_author_male': last_g == 'male',
                    'country': display_country
                })

                if idx % 15 == 0 or idx == total_rows - 1:
                    pct = (idx + 1) / total_rows
                    progress_bar.progress(pct, text=f"Analyzing article {idx+1}/{total_rows} ({pct:.0%})...")

            save_gender_cache(gender_cache)
            progress_bar.empty()
            
            # Save updated dataset with disambiguated author names to project disk
            if disambiguated_count > 0 and 'master_df' in st.session_state and st.session_state.master_df is not None:
                try:
                    save_master_dataset(st.session_state.master_df)
                except Exception:
                    pass

            # Handle API error state reporting
            if 'active_key' in locals() and active_key and 'has_api_error' in locals() and has_api_error:
                cached_resolved = len(unique_names_map) - len(uncached_names)
                api_resolved = completed
                pending_names = max(0, len(uncached_names) - completed)
                total_unique_names = len(unique_names_map)
                
                st.session_state.gender_error = {
                    'title': 'NamSor API Quota / Authentication Error',
                    'message': api_error_info.get('error_msg', 'Quota exhausted or invalid API key (HTTP 403).'),
                    'total_unique_names': total_unique_names,
                    'cached_resolved': cached_resolved,
                    'api_resolved': api_resolved,
                    'pending_names': pending_names,
                    'total_articles': total_rows
                }
            else:
                # Clear error state on successful complete run
                if 'gender_error' in st.session_state:
                    del st.session_state['gender_error']
            
            duration = time.time() - start_t
            total_eval = len(parsed_authors)
            quota_saved = (cache_hits_count / total_eval * 100) if total_eval > 0 else 100.0
            
            # Save results to session_state
            results_payload = {
                'authors_df': pd.DataFrame(parsed_authors),
                'articles_df': pd.DataFrame(article_assessments),
                'unique_authors': list(unique_authors_seen.values()),
                'duration': duration,
                'cache_hits': cache_hits_count,
                'cache_misses': cache_misses_count,
                'offline_hits': 0,
                'namsor_calls': namsor_calls_count,
                'quota_saved_pct': quota_saved,
                'threshold': final_threshold,
                'mode_choice': mode_choice,
                'disambiguated_count': disambiguated_count,
                'disambiguation_log': disambiguation_log,
                'is_partial': ('has_api_error' in locals() and has_api_error)
            }
            st.session_state.gender_analysis_results = results_payload
            
            if 'has_api_error' in locals() and has_api_error:
                st.rerun()

            # Generate and save detailed audit log into active project's logs folder
            audit_log_text = generate_gender_audit_log(
                results_payload, 
                strategy_name=mode_choice, 
                final_thresh=final_threshold
            )
            st.session_state.last_gender_audit_log = audit_log_text
            log_fname = f"gender_mapping_{get_timestamp_str()}.log"
            try:
                saved_log_path = save_project_file("logs", log_fname, audit_log_text)
                st.session_state.last_gender_log_path = saved_log_path
            except Exception:
                pass

            formatted_duration = format_duration(duration)
            st.toast(f"Gender Analysis Complete! Processed {total_eval} author instances in {formatted_duration}. Audit log saved to project logs!", icon="🎉")

    # If results exist in session_state, display the analytics dashboard
    if 'gender_analysis_results' not in st.session_state:
        st.info("👆 Click **'Run Gender Inference Pipeline'** above to compute gender distributions.")
        return

    res_data = st.session_state.gender_analysis_results
    authors_df = res_data['authors_df']
    articles_df = res_data['articles_df']
    unique_authors = res_data['unique_authors']
    
    if articles_df.empty:
        st.warning("No authors could be extracted from the dataset.")
        return

    # Ensure backwards compatibility for previously run sessions
    if 'total_authors' not in articles_df.columns:
        articles_df['total_authors'] = articles_df.apply(
            lambda r: int(r.get('male_count', 0) + r.get('female_count', 0) + r.get('unknown_count', 0) + r.get('unclassified_count', 0)), axis=1
        )
    if 'is_multi_author' not in articles_df.columns:
        articles_df['is_multi_author'] = articles_df['total_authors'] >= 2
    if 'first_author_male' not in articles_df.columns:
        articles_df['first_author_male'] = articles_df['first_author_gender'] == 'male'
    if 'last_author_male' not in articles_df.columns:
        articles_df['last_author_male'] = articles_df['last_author_gender'] == 'male'
    if 'has_male' not in articles_df.columns:
        articles_df['has_male'] = articles_df['male_count'] > 0

    def derive_composition(r):
        tot_a = r.get('total_authors', 0)
        f_count = r.get('female_count', 0)
        m_count = r.get('male_count', 0)
        if tot_a == 0:
            return "No Authors"
        elif tot_a == 1:
            if m_count == 1:
                return "Single Man"
            elif f_count == 1:
                return "Single Woman"
            else:
                return "Unknown / Unclassified"
        else:
            # Multi-author papers
            if f_count > 0 and m_count == 0:
                return "Multi-Author (Only Women)"
            elif m_count > 0 and f_count == 0:
                return "Multi-Author (Only Men)"
            elif f_count > m_count:
                return "Multi-Author (More Women)"
            elif m_count > f_count:
                return "Multi-Author (More Men)"
            elif f_count == m_count and f_count > 0:
                return "Multi-Author (Equal Gender)"
            else:
                return "Unknown / Unclassified"

    articles_df['composition'] = articles_df.apply(derive_composition, axis=1)
    articles_df['detailed_composition'] = articles_df['composition']

    if authors_df.empty:
        st.warning("No authors could be extracted from the dataset.")
        return

    # Calculate Top-Level Demographic Metrics
    u_authors_df = pd.DataFrame(unique_authors)
    total_unique_authors = len(u_authors_df)
    
    male_unique = (u_authors_df['gender'] == 'male').sum()
    female_unique = (u_authors_df['gender'] == 'female').sum()
    unknown_unique = (u_authors_df['gender'] == 'unknown').sum()
    unclassified_unique = (u_authors_df['gender'] == 'unclassified').sum()
    
    male_pct = (male_unique / total_unique_authors * 100) if total_unique_authors else 0
    female_pct = (female_unique / total_unique_authors * 100) if total_unique_authors else 0
    unknown_pct = (unknown_unique / total_unique_authors * 100) if total_unique_authors else 0
    unclassified_pct = (unclassified_unique / total_unique_authors * 100) if total_unique_authors else 0
    
    total_articles_eval = len(articles_df)
    articles_with_female = articles_df['has_female'].sum()
    female_art_pct = (articles_with_female / total_articles_eval * 100) if total_articles_eval else 0

    # Quota Protection & Efficiency Summary Card
    formatted_duration_str = format_duration(res_data.get('duration', 0))
    cache_misses = res_data.get('cache_misses', 0)
    cache_hits = res_data.get('cache_hits', 0)
    namsor_calls = res_data.get('namsor_calls', 0)
    mode_choice_res = res_data.get('mode_choice', '')
    total_eval_mentions = len(authors_df)
    
    if res_data.get('disambiguated_count', 0) > 0:
        st.markdown(f"""
        <div style="background-color: #EFF6FF; border: 1px solid #BFDBFE; border-left: 4px solid #3B82F6; padding: 10px 16px; border-radius: 6px; margin-bottom: 12px; font-size: 13px; color: #1E3A8A;">
            <span style="font-weight: 700;">✨ Author Disambiguation Engine:</span>
            Successfully expanded <b>{res_data['disambiguated_count']:,} author records</b> from abbreviated initials into full verified names via OpenAlex!
        </div>
        """, unsafe_allow_html=True)

    is_local_cache_mode = ('Local Cache' in mode_choice_res) or (namsor_calls == 0 and cache_misses > 0)
    if is_local_cache_mode:
        cache_resolution_pct = (cache_hits / total_eval_mentions * 100) if total_eval_mentions else 0
        cache_miss_pct = (cache_misses / total_eval_mentions * 100) if total_eval_mentions else 0
        st.markdown(f"""
        <div style="background-color: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #64748B; padding: 10px 16px; border-radius: 6px; margin-bottom: 15px; font-size: 13px;">
            <span style="font-weight: 700; color: #334155;">🛡️ Local Cache Resolution Report:</span>
            <b>{cache_hits:,} author queries ({cache_resolution_pct:.1f}%) resolved from verified local cache!</b>
            <div style="color: #475569; margin-top: 3px;">
                • <b>{cache_hits:,}</b> Verified Cache Hits ({cache_resolution_pct:.1f}%) &nbsp;|&nbsp; 
                • <b>{cache_misses:,}</b> Not Found in Cache ({cache_miss_pct:.1f}%, Marked as Unknown) &nbsp;|&nbsp; 
                • <b>0</b> NamSor API Calls &nbsp;|&nbsp; 
                • Completed in <b>{formatted_duration_str}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background-color: #F0FDF4; border: 1px solid #DCFCE7; border-left: 4px solid #16A34A; padding: 10px 16px; border-radius: 6px; margin-bottom: 15px; font-size: 13px;">
            <span style="font-weight: 700; color: #166534;">🛡️ NamSor API Quota Efficiency Report:</span>
            <b>{res_data['quota_saved_pct']:.1f}% of author queries resolved from verified local cache!</b>
            <div style="color: #15803d; margin-top: 3px;">
                • <b>{cache_hits:,}</b> Verified Cache Hits &nbsp;|&nbsp; 
                • <b>{namsor_calls:,}</b> NamSor API Calls &nbsp;|&nbsp; 
                • Completed in <b>{formatted_duration_str}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 3. Known Genders Toggle & KPI Metrics Bar
    filter_known_only = st.toggle(
        "Filter Known Genders Only (Exclude Unknown / Unclassified)",
        value=False,
        key="toggle_filter_known_genders",
        help="When enabled, recalculates all demographic metrics, authorship compositions, and visualizations focusing strictly on confirmed Male and Female authors, excluding unclassified initials and ambiguous records."
    )

    # Demographic calculations based on toggle state
    if filter_known_only:
        active_u_authors = u_authors_df[u_authors_df['gender'].isin(['male', 'female'])].copy()
        active_total_authors = len(active_u_authors)
        active_male = (active_u_authors['gender'] == 'male').sum()
        active_female = (active_u_authors['gender'] == 'female').sum()
        active_male_pct = (active_male / active_total_authors * 100) if active_total_authors else 0
        active_female_pct = (active_female / active_total_authors * 100) if active_total_authors else 0
        corpus_rep_pct = (active_total_authors / total_unique_authors * 100) if total_unique_authors else 0
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #F0F7FF 0%, #FFFFFF 100%); border: 1px solid #BFDBFE; border-left: 4px solid #2563EB; padding: 12px 18px; border-radius: 8px; margin: 10px 0 16px 0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 20px;">🎯</span>
                <div>
                    <div style="font-size: 13.5px; font-weight: 700; color: #1E3A8A;">
                        Known Authorship Cohort Active
                    </div>
                    <div style="font-size: 12.5px; color: #3B82F6; margin-top: 1px;">
                        Displaying verified <b>{active_total_authors:,} unique authors</b>, representing <b>{corpus_rep_pct:.1f}%</b> of the complete catalog ({total_unique_authors:,} unique authors).
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 8px; align-items: center;">
                <span style="background-color: #DBEAFE; color: #1E40AF; padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 600;">
                    {active_male:,} Men ({active_male_pct:.1f}%)
                </span>
                <span style="background-color: #FCE7F3; color: #9D174D; padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 600;">
                    {active_female:,} Women ({active_female_pct:.1f}%)
                </span>
                <span style="background-color: #F1F5F9; color: #64748B; padding: 4px 10px; border-radius: 9999px; font-size: 12px; font-weight: 500;">
                    {unknown_unique:,} Unclassified Excluded
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
            
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Classified Authors", f"{active_total_authors:,}", f"{corpus_rep_pct:.1f}% of total corpus", delta_color="normal")
        m2.metric("Female Authors", f"{active_female:,}", f"{active_female_pct:.1f}% of classified", delta_color="normal")
        m3.metric("Male Authors", f"{active_male:,}", f"{active_male_pct:.1f}% of classified", delta_color="normal")
        m4.metric("Excluded Unknown", f"{unknown_unique + unclassified_unique:,}", f"{unknown_pct + unclassified_pct:.1f}% of corpus", delta_color="off")
        m5.metric("Articles with ≥1 Woman", f"{articles_with_female:,}", f"{female_art_pct:.1f}% of papers", delta_color="normal")
    else:
        st.markdown(f"""
        <!--div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #94A3B8; padding: 10px 18px; border-radius: 8px; margin: 10px 0 16px 0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 18px;">🌐</span>
                <span style="font-size: 13px; color: #334155;">
                    <b>Full Corpus View:</b> Evaluating all <b>{total_unique_authors:,} unique authors</b> across the entire literature dataset (including unclassified initials).
                </span>
            </div>
            <span style="background-color: #E2E8F0; color: #475569; padding: 3px 9px; border-radius: 9999px; font-size: 11.5px; font-weight: 500;">
                {male_unique:,} Men ({male_pct:.1f}%) · {female_unique:,} Women ({female_pct:.1f}%) · {unknown_unique:,} Unclassified ({unknown_pct:.1f}%)
            </span>
        </div-->
        """, unsafe_allow_html=True)
            
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Unique Authors", f"{total_unique_authors:,}")
        m2.metric("Female Authors", f"{female_unique:,}", f"{female_pct:.1f}% of authors", delta_color="normal")
        m3.metric("Male Authors", f"{male_unique:,}", f"{male_pct:.1f}% of authors", delta_color="normal")
        m4.metric("Unknown / Pending API", f"{unknown_unique + unclassified_unique:,}", f"{unknown_pct + unclassified_pct:.1f}% total", delta_color="off")
        m5.metric("Articles with ≥1 Woman", f"{articles_with_female:,}", f"{female_art_pct:.1f}% of papers", delta_color="normal")

    st.divider()

    # 4. Interactive Tabs Structure
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Demographic Distribution",
        "✂️ Career Progression & 'Scissors Effect'",
        "🧠 Thematic Profile",
        "📂 Author Directory & Exports"
    ], on_change="rerun")

    # -------------------------------------------------------------------------
    # TAB 1: Demographic Distribution
    # -------------------------------------------------------------------------
    if tab1.open:
        with tab1:
            @st.fragment
            def _render_gender_tab1():
                st.markdown("<h4 style='font-size:17px; font-weight:700; color:#1E293B;'>Gender Distribution & Authorship Composition</h4>", unsafe_allow_html=True)
        
                c_t1_left, c_t1_right = st.columns([1, 1], gap="medium")
        
                with c_t1_left:
                    b_hdr1, b_hdr2 = st.columns([0.65, 0.35], vertical_alignment="center")
                    with b_hdr1:
                        st.markdown("<div style='font-size:14px; font-weight:700; color:#1E293B;'>Unique Authors by Gender</div>", unsafe_allow_html=True)
                    with b_hdr2:
                        if filter_known_only:
                            df_bar_export = pd.DataFrame({
                                'Gender': ['Male', 'Female'],
                                'Unique Authors': [active_male, active_female],
                                'Percentage': [active_male_pct, active_female_pct]
                            })
                        else:
                            df_bar_export = pd.DataFrame({
                                'Gender': ['Male', 'Female', 'Unknown / Ambiguous'],
                                'Unique Authors': [male_unique, female_unique, unknown_unique],
                                'Percentage': [male_pct, female_pct, unknown_pct]
                            })
                        _download_button(df_bar_export, "Download CSV", "authors_by_gender.csv", key="dl_gender_authors_bar")

                    # Bar chart of unique authors
                    if filter_known_only:
                        fig_bar = go.Figure(go.Bar(
                            x=['Male Authors', 'Female Authors'],
                            y=[active_male, active_female],
                            marker_color=['#2563EB', '#EC4899'],
                            text=[f"{active_male:,} ({active_male_pct:.1f}%)", f"{active_female:,} ({active_female_pct:.1f}%)"],
                            textposition='auto',
                            hovertemplate="<b>%{x}</b>: %{y:,} authors (%{text})<extra></extra>"
                        ))
                        fig_bar.update_layout(
                            title=dict(text="Absolute Number of Unique Authors by Gender", font=dict(size=14)),
                            yaxis=dict(title="Number of Authors"),
                            margin=dict(l=20, r=20, t=20, b=20),
                            height=320
                        )
                        st.plotly_chart(fig_bar, width='stretch')
                        st.caption(f"Showing confirmed Male & Female authors ({active_total_authors:,} individuals, representing {corpus_rep_pct:.1f}% of all {total_unique_authors:,} unique authors).")
                    else:
                        fig_bar = go.Figure(go.Bar(
                            x=['Male Authors', 'Female Authors', 'Unknown / Ambiguous'],
                            y=[male_unique, female_unique, unknown_unique],
                            marker_color=['#2563EB', '#EC4899', '#94A3B8'],
                            text=[f"{male_unique:,} ({male_pct:.1f}%)", f"{female_unique:,} ({female_pct:.1f}%)", f"{unknown_unique:,} ({unknown_pct:.1f}%)"],
                            textposition='auto',
                            hovertemplate="<b>%{x}</b>: %{y:,} authors<extra></extra>"
                        ))
                        fig_bar.update_layout(
                            title=dict(text="Absolute Number of Unique Authors by Gender Category", font=dict(size=14)),
                            yaxis=dict(title="Number of Authors"),
                            margin=dict(l=20, r=20, t=20, b=20),
                            height=320
                        )
                        st.plotly_chart(fig_bar, width='stretch')
                        st.caption("Counts unique individuals across the analyzed corpus.")

                with c_t1_right:
                    # Authorship composition donut chart
                    if filter_known_only:
                        # Exclude Unknown / Unclassified and No Authors to show classified team structures only
                        classified_articles_df = articles_df[~articles_df['composition'].isin(['Unknown / Unclassified', 'No Authors'])].copy()
                        comp_counts = classified_articles_df['composition'].value_counts()
                        pie_title = f"Authorship Composition by Team Structure (Known Genders Only, n={len(classified_articles_df):,})"
                    else:
                        comp_counts = articles_df['composition'].value_counts()
                        pie_title = "Authorship Composition by Gender & Team Structure"

                    p_hdr1, p_hdr2 = st.columns([0.65, 0.35], vertical_alignment="center")
                    with p_hdr1:
                        st.markdown("<div style='font-size:14px; font-weight:700; color:#1E293B;'>Team Structure Breakdown</div>", unsafe_allow_html=True)
                    with p_hdr2:
                        df_comp_export = pd.DataFrame({
                            'Team Structure': comp_counts.index,
                            'Article Count': comp_counts.values
                        })
                        _download_button(df_comp_export, "Download CSV", "authorship_composition.csv", key="dl_gender_team_comp")

                    color_map = {
                        'Single Man': '#1D4ED8',
                        'Single Woman': '#DB2777',
                        'Multi-Author (Only Men)': '#3B82F6',
                        'Multi-Author (Only Women)': '#EC4899',
                        'Multi-Author (More Men)': '#93C5FD',
                        'Multi-Author (More Women)': '#F472B6',
                        'Multi-Author (Equal Gender)': '#10B981',
                        'Unknown / Unclassified': '#CBD5E1',
                        'No Authors': '#94A3B8'
                    }

                    if comp_counts.empty:
                        st.info("No articles with classified gender composition available.")
                    else:
                        fig_pie = px.pie(
                            names=comp_counts.index,
                            values=comp_counts.values,
                            hole=0.45,
                            color=comp_counts.index,
                            color_discrete_map=color_map,
                            title=pie_title
                        )
                        fig_pie.update_traces(textinfo='percent', textposition='inside')
                        fig_pie.update_layout(
                            margin=dict(l=20, r=20, t=20, b=20), 
                            height=400, 
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
                        )
                        st.plotly_chart(fig_pie, width='stretch')
            
                    # Drill-down expander to inspect the composition
                    with st.expander("🔍 Inspect Authorship Breakdown per Article"):
                        st.markdown("""
                        **Why might 'More Men than Women' or 'Equal' be 0% in your corpus?**
                        If your corpus consists predominantly of single-authored papers or teams where all classified authors share the same gender (or co-authors are initials/unclassified), mixed categories naturally remain at 0.
                        """)
                        active_comp_df = classified_articles_df if filter_known_only else articles_df
                        comp_summary = pd.DataFrame({
                            'Category': comp_counts.index,
                            'Articles': comp_counts.values,
                            'Percentage': (comp_counts.values / len(active_comp_df) * 100).round(1) if len(active_comp_df) > 0 else 0
                        })
                        st.dataframe(comp_summary, hide_index=True, width='stretch')

                st.divider()

                # Temporal Evolution Over the Years
                st.markdown("<h4 style='font-size:16px; font-weight:700; color:#1E293B;'>Temporal Evolution of Authors by Gender</h4>", unsafe_allow_html=True)
        
                # Clean years
                articles_df['year_clean'] = pd.to_numeric(articles_df['year'].astype(str).str.extract(r'((?:18|19|20)\d{2})')[0], errors='coerce')
                valid_years_df = articles_df.dropna(subset=['year_clean']).copy()
                valid_years_df['year_clean'] = valid_years_df['year_clean'].astype(int)
        
                if not valid_years_df.empty:
                    yearly_stats = valid_years_df.groupby('year_clean').agg(
                        Male=('male_count', 'sum'),
                        Female=('female_count', 'sum'),
                        Unknown=('unknown_count', 'sum'),
                        Pending=('unclassified_count', 'sum'),
                        Articles=('title', 'count')
                    ).reset_index()

                    if filter_known_only:
                        yearly_stats['Total_Known'] = yearly_stats['Male'] + yearly_stats['Female']
                        yearly_stats['Female_Pct'] = (yearly_stats['Female'] / yearly_stats['Total_Known'] * 100).fillna(0)
                        yearly_stats['Male_Pct'] = (yearly_stats['Male'] / yearly_stats['Total_Known'] * 100).fillna(0)
                        yearly_stats['Unknown_Pct'] = 0.0
                    else:
                        yearly_stats['Total_Authors'] = yearly_stats['Male'] + yearly_stats['Female'] + yearly_stats['Unknown'] + yearly_stats['Pending']
                        yearly_stats['Female_Pct'] = (yearly_stats['Female'] / yearly_stats['Total_Authors'] * 100).fillna(0)
                        yearly_stats['Male_Pct'] = (yearly_stats['Male'] / yearly_stats['Total_Authors'] * 100).fillna(0)
                        yearly_stats['Unknown_Pct'] = (yearly_stats['Unknown'] / yearly_stats['Total_Authors'] * 100).fillna(0)
                        yearly_stats['Pending_Pct'] = (yearly_stats['Pending'] / yearly_stats['Total_Authors'] * 100).fillna(0)

                    t_hdr1, t_hdr2 = st.columns([0.7, 0.3], vertical_alignment="center")
                    with t_hdr1:
                        mode_toggle = st.radio("", ["Normalized Percentage Distribution (%)", "Absolute Counts (Number of Authors)"], horizontal=True, label_visibility="collapsed")
                    with t_hdr2:
                        _download_button(yearly_stats, "Download Yearly Stats CSV", "gender_temporal_evolution.csv", key="dl_gender_temporal_stats")

                    if "Percentage" in mode_toggle:
                        fig_time = go.Figure()
                        fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Female_Pct'], name='Female Authors (%)', marker_color='#EC4899'))
                        fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Male_Pct'], name='Male Authors (%)', marker_color='#2563EB'))
                        if not filter_known_only:
                            fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Unknown_Pct'], name='Unknown (%)', marker_color='#CBD5E1'))
                            fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Pending_Pct'], name='Pending API (%)', marker_color='#F59E0B'))
                        fig_time.update_layout(
                            barmode='stack',
                            yaxis=dict(title="Percentage (%)", range=[0, 100]),
                            xaxis=dict(title="Publication Year", dtick=1, tickformat="d"),
                            title="Normalized Gender Percentage Distribution Over Time" + (" (Known Genders Only)" if filter_known_only else ""),
                            height=400,
                            margin=dict(l=20, r=20, t=40, b=20)
                        )
                    else:
                        fig_time = go.Figure()
                        fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Male'], name='Male Authors', marker_color='#2563EB'))
                        fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Female'], name='Female Authors', marker_color='#EC4899'))
                        if not filter_known_only:
                            fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Unknown'], name='Unknown Authors', marker_color='#CBD5E1'))
                            fig_time.add_trace(go.Bar(x=yearly_stats['year_clean'], y=yearly_stats['Pending'], name='Pending API', marker_color='#F59E0B'))
                        fig_time.update_layout(
                            barmode='group',
                            yaxis=dict(title="Total Author Appearances"),
                            xaxis=dict(title="Publication Year", dtick=1, tickformat="d"),
                            title="Absolute Number of Author Appearances by Year" + (" (Known Genders Only)" if filter_known_only else ""),
                            height=400,
                            margin=dict(l=20, r=20, t=40, b=20)
                        )
                    st.plotly_chart(fig_time, width='stretch')

            # -------------------------------------------------------------------------
            # TAB 2: Career Progression & The Scissors Effect
            # -------------------------------------------------------------------------
            _render_gender_tab1()
    if tab2.open:
        with tab2:
            @st.fragment
            def _render_gender_tab2():
                st.markdown("<h4 style='font-size:17px; font-weight:700; color:#1E293B;'>Mentee vs. Advisor Positions (The 'Scissors Effect')</h4>", unsafe_allow_html=True)
        
                st.markdown("""
                In scientific literature, the **First Author** is traditionally regarded as the mentee/primary researcher (e.g. PhD student, postdoc), 
                while the **Last Author** signifies the senior academic advisor or laboratory director.
                Comparing female participation across these two roles reveals structural progression bottlenecks:
                """)

                c_cp_top1, c_cp_top2 = st.columns([1, 1], gap="medium")
                with c_cp_top1:
                    gender_target_view = st.selectbox(
                        "Select Gender to Analyze:",
                        ["Female Representation (Mentee vs. Advisor)", "Male Representation (Mentee vs. Advisor)", "Comparative Overview (Both Genders)"],
                        help="Analyze career progression for female researchers, male researchers, or view both together."
                    )
                with c_cp_top2:
                    cohort_scope = st.radio(
                        "Article Cohort Filter:",
                        ["Multi-Author Articles Only (≥2 Authors) [Recommended]", "All Articles (Includes Single-Author)"],
                        horizontal=True,
                        help="Single-author papers have identical First and Last author (the sole author). Multi-author papers isolate authentic Mentee (First Author) vs. Senior Advisor (Last Author) dynamics."
                    )

                # Filter valid years
                analysis_df = valid_years_df.copy()
                if "Multi-Author" in cohort_scope:
                    analysis_df = analysis_df[analysis_df['is_multi_author']].copy()
                    if analysis_df.empty:
                        st.warning("No multi-author articles found in the dataset with valid publication years.")
                        return
                    st.caption(f"Analyzing **{len(analysis_df):,}** multi-author articles across {analysis_df['year_clean'].nunique()} distinct years.")
                else:
                    single_count = (analysis_df['is_multi_author'] == False).sum()
                    st.caption(f"Analyzing all **{len(analysis_df):,}** articles (including **{single_count}** single-author publications where first author == last author).")

                if not analysis_df.empty:
                    year_role_stats = analysis_df.groupby('year_clean').agg(
                        Total_Papers=('title', 'count'),
                        First_Female=('first_author_female', 'sum'),
                        Last_Female=('last_author_female', 'sum'),
                        First_Male=('first_author_male', 'sum'),
                        Last_Male=('last_author_male', 'sum')
                    ).reset_index()

                    year_role_stats['First_Female_Pct'] = (year_role_stats['First_Female'] / year_role_stats['Total_Papers'] * 100).fillna(0)
                    year_role_stats['Last_Female_Pct'] = (year_role_stats['Last_Female'] / year_role_stats['Total_Papers'] * 100).fillna(0)
                    year_role_stats['First_Male_Pct'] = (year_role_stats['First_Male'] / year_role_stats['Total_Papers'] * 100).fillna(0)
                    year_role_stats['Last_Male_Pct'] = (year_role_stats['Last_Male'] / year_role_stats['Total_Papers'] * 100).fillna(0)

                    sc_hdr1, sc_hdr2 = st.columns([0.7, 0.3], vertical_alignment="center")
                    with sc_hdr1:
                        st.markdown(f"<div style='font-size:15px; font-weight:700; color:#1E293B;'>Career Progression Dynamics ({gender_target_view})</div>", unsafe_allow_html=True)
                    with sc_hdr2:
                        _download_button(year_role_stats, "Download CSV", "gender_scissors_effect.csv", key="dl_gender_scissors_stats")

                    fig_scissors = go.Figure()
            
                    if "Female" in gender_target_view or "Comparative" in gender_target_view:
                        fig_scissors.add_trace(go.Scatter(
                            x=year_role_stats['year_clean'], 
                            y=year_role_stats['First_Female_Pct'],
                            mode='lines+markers',
                            name='Female First Author % (Mentee)',
                            line=dict(color='#EC4899', width=3),
                            marker=dict(size=7)
                        ))
                        fig_scissors.add_trace(go.Scatter(
                            x=year_role_stats['year_clean'], 
                            y=year_role_stats['Last_Female_Pct'],
                            mode='lines+markers',
                            name='Female Last Author % (Advisor)',
                            line=dict(color='#8B5CF6', width=3, dash='dash'),
                            marker=dict(size=7)
                        ))

                    if "Male" in gender_target_view or "Comparative" in gender_target_view:
                        fig_scissors.add_trace(go.Scatter(
                            x=year_role_stats['year_clean'], 
                            y=year_role_stats['First_Male_Pct'],
                            mode='lines+markers',
                            name='Male First Author % (Mentee)',
                            line=dict(color='#2563EB', width=3),
                            marker=dict(size=7)
                        ))
                        fig_scissors.add_trace(go.Scatter(
                            x=year_role_stats['year_clean'], 
                            y=year_role_stats['Last_Male_Pct'],
                            mode='lines+markers',
                            name='Male Last Author % (Advisor)',
                            line=dict(color='#0284C7', width=3, dash='dash'),
                            marker=dict(size=7)
                        ))

                    max_y = max(
                        50,
                        year_role_stats['First_Female_Pct'].max() + 10 if "Female" in gender_target_view else 0,
                        year_role_stats['First_Male_Pct'].max() + 10 if "Male" in gender_target_view else 0,
                        100 if "Comparative" in gender_target_view else 50
                    )

                    fig_scissors.update_layout(
                        title=f"First vs. Last Author Representation Over Time ({gender_target_view})",
                        xaxis=dict(title="Publication Year", dtick=1, tickformat="d"),
                        yaxis=dict(title="% Author Participation", range=[0, min(100, max_y)]),
                        height=440,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(l=20, r=20, t=50, b=20)
                    )
                    st.plotly_chart(fig_scissors, width='stretch')

                    avg_f_first = year_role_stats['First_Female_Pct'].mean()
                    avg_f_last = year_role_stats['Last_Female_Pct'].mean()
                    gap_f = avg_f_first - avg_f_last

                    avg_m_first = year_role_stats['First_Male_Pct'].mean()
                    avg_m_last = year_role_stats['Last_Male_Pct'].mean()
                    gap_m = avg_m_first - avg_m_last

                    if "Female" in gender_target_view:
                        st.info(f"📌 **Key Finding (Female Cohort):** Female First Authors average **{avg_f_first:.1f}%**, whereas Female Last Authors (Senior Advisors) average **{avg_f_last:.1f}%** (a progression gap of **{gap_f:.1f} percentage points**).")
                    elif "Male" in gender_target_view:
                        st.info(f"📌 **Key Finding (Male Cohort):** Male First Authors average **{avg_m_first:.1f}%**, whereas Male Last Authors (Senior Advisors) average **{avg_m_last:.1f}%** (a difference of **{gap_m:.1f} percentage points**).")
                    else:
                        st.info(f"📌 **Comparative Findings:** Female first author avg: **{avg_f_first:.1f}%** (last: **{avg_f_last:.1f}%** | gap: **{gap_f:.1f} pp**). Male first author avg: **{avg_m_first:.1f}%** (last: **{avg_m_last:.1f}%** | gap: **{gap_m:.1f} pp**).")

            # -------------------------------------------------------------------------
            # TAB 3: Thematic Profile
            # -------------------------------------------------------------------------
            _render_gender_tab2()
    if tab3.open:
        with tab3:
            @st.fragment
            def _render_gender_tab3():
                st.markdown("<h4 style='font-size:17px; font-weight:700; color:#1E293B;'>Research Topics & Technological Focus by Gender</h4>", unsafe_allow_html=True)
                st.write("Examines the thematic focus and technological keywords in articles co-authored by women, men, or across the whole corpus.")

                c_th_top1, c_th_top2 = st.columns([1, 1])
                with c_th_top1:
                    thematic_gender_sel = st.selectbox(
                        "Filter Thematic Profile by Author Gender:",
                        ["Articles with Female Authorship", "Articles with Male Authorship", "All Analyzed Articles"],
                        help="Switch between female and male authorship cohorts to compare research priorities."
                    )

                # Extract articles based on selection
                if "Female" in thematic_gender_sel:
                    target_indices = articles_df[articles_df['has_female']]['article_index']
                    kw_bar_color = ['#EC4899']
                    chart_subtitle = "Articles with Female Authorship"
                elif "Male" in thematic_gender_sel:
                    target_indices = articles_df[articles_df['has_male']]['article_index']
                    kw_bar_color = ['#2563EB']
                    chart_subtitle = "Articles with Male Authorship"
                else:
                    target_indices = articles_df['article_index']
                    kw_bar_color = ['#38BDF8']
                    chart_subtitle = "All Analyzed Articles"

                selected_articles_df = df.loc[target_indices]
        
                all_keywords = []
                for kw_val in selected_articles_df.get('Keywords', []):
                    if pd.notna(kw_val) and str(kw_val).strip():
                        for kw in re.split(r'[;,]', str(kw_val)):
                            cleaned_kw = kw.strip().title()
                            if len(cleaned_kw) > 2:
                                all_keywords.append(cleaned_kw)

                if all_keywords:
                    kw_counter = Counter(all_keywords)
                    top20_kw = kw_counter.most_common(20)
            
                    c_kw_left, c_kw_right = st.columns([1.2, 1], gap="medium")
            
                    with c_kw_left:
                        kw_df = pd.DataFrame(top20_kw, columns=['Topic / Keyword', 'Occurrences']).sort_values('Occurrences', ascending=True)
                        kw_h1, kw_h2 = st.columns([0.65, 0.35], vertical_alignment="center")
                        with kw_h1:
                            st.markdown(f"<div style='font-size:14px; font-weight:700; color:#1E293B;'>Top 20 Main Topics ({chart_subtitle})</div>", unsafe_allow_html=True)
                        with kw_h2:
                            _download_button(kw_df.sort_values('Occurrences', ascending=False), "Download CSV", "gender_topics_keywords.csv", key="dl_gender_topics_kw")

                        fig_kw = px.bar(
                            kw_df,
                            x='Occurrences',
                            y='Topic / Keyword',
                            orientation='h',
                            color_discrete_sequence=kw_bar_color
                        )
                        fig_kw.update_layout(height=460, margin=dict(l=20, r=20, t=10, b=20))
                        st.plotly_chart(fig_kw, width='stretch')

                    with c_kw_right:
                        st.markdown(f"<div style='font-weight:700; margin-bottom:6px;'>Thematic Word Cloud ({chart_subtitle})</div>", unsafe_allow_html=True)
                        if HAS_WORDCLOUD:
                            colormap_choice = 'PuRd' if "Female" in thematic_gender_sel else ('Blues' if "Male" in thematic_gender_sel else 'cool')
                            wc = WordCloud(
                                width=600, 
                                height=440, 
                                background_color='white', 
                                colormap=colormap_choice, 
                                max_words=60
                            ).generate_from_frequencies(dict(top20_kw))
                    
                            fig_wc, ax = plt.subplots(figsize=(6, 4.4))
                            ax.imshow(wc, interpolation='bilinear')
                            ax.axis('off')
                            plt.tight_layout(pad=0)
                            st.pyplot(fig_wc)
                            plt.close(fig_wc)
                        else:
                            st.dataframe(pd.DataFrame(top20_kw, columns=['Keyword', 'Frequency']), height=420)
                else:
                    st.info(f"No populated keywords found for {chart_subtitle.lower()} to generate topic rankings.")

            # -------------------------------------------------------------------------
            # TAB 4: Author Directory & Exports
            # -------------------------------------------------------------------------
            _render_gender_tab3()
    if tab4.open:
        with tab4:
            @st.fragment
            def _render_gender_tab4():
                st.markdown("<h4 style='font-size:17px; font-weight:700; color:#1E293B;'>Curated Author Directory & Reproducible Exports</h4>", unsafe_allow_html=True)
                st.write("Browse all evaluated authors, inspect classification engines, and export structured datasets for downstream analysis.")

                c_exp_top1, c_exp_top2 = st.columns([2, 1])
                with c_exp_top1:
                    search_q = st.text_input("Search author directory by name or first name:", placeholder="Type a name to filter...")
                with c_exp_top2:
                    default_g_filter = "All (Known Only)" if filter_known_only else "All"
                    filter_options = ["All (Known Only)", "female", "male"] if filter_known_only else ["All", "female", "male", "unknown"]
                    gender_filter = st.selectbox("Filter Gender", filter_options, index=0)

                display_authors = authors_df.copy()
                if filter_known_only:
                    display_authors = display_authors[display_authors['gender'].isin(['male', 'female'])]
                if search_q.strip():
                    display_authors = display_authors[
                        display_authors['full_name'].str.contains(search_q, case=False, na=False) |
                        display_authors['first_name'].str.contains(search_q, case=False, na=False)
                    ]
                if gender_filter in ["female", "male", "unknown"]:
                    display_authors = display_authors[display_authors['gender'] == gender_filter]

                st.dataframe(
                    display_authors[['full_name', 'first_name', 'gender', 'probability', 'reliable', 'country', 'engine', 'position', 'year', 'article_title']],
                    hide_index=True,
                    height=300,
                    width="stretch"
                )

                st.markdown("<h5 style='font-size:15px; font-weight:700; margin-top:15px;'><i class='bi bi-download' style='color:#697aa2;'></i> Export Research Datasets & Audit Trail</h5>", unsafe_allow_html=True)
                render_project_saved_notice("exports", "Author records, gender metrics, caches, and audit logs are automatically saved to your active project workspace.")
        
                exp_col1, exp_col2, exp_col3, exp_col4, exp_col5, exp_col6 = st.columns(6, gap="small")
        
                with exp_col1:
                    csv_authors = display_authors.to_csv(index=False).encode('utf-8-sig')
                    fn_authors = format_timestamped_filename("Authors_Assessed.csv")
                    st.download_button(
                        "Authors (.csv)", 
                        data=csv_authors, 
                        file_name=fn_authors, 
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_on_click,
                        args=("exports", "Authors_Assessed.csv", csv_authors, "wb"),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )
            
                with exp_col2:
                    csv_articles = articles_df.to_csv(index=False).encode('utf-8-sig')
                    fn_articles = format_timestamped_filename("LibAssessed_Gender.csv")
                    st.download_button(
                        "Articles (.csv)", 
                        data=csv_articles, 
                        file_name=fn_articles, 
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_on_click,
                        args=("exports", "LibAssessed_Gender.csv", csv_articles, "wb"),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )

                with exp_col3:
                    if not valid_years_df.empty:
                        csv_yearly = yearly_stats.to_csv(index=False).encode('utf-8-sig')
                        fn_yearly = format_timestamped_filename("Gender_Yearly_Report.csv")
                        st.download_button(
                            "Yearly (.csv)", 
                            data=csv_yearly, 
                            file_name=fn_yearly, 
                            icon=":material/download:", 
                            width="stretch",
                            on_click=_save_export_on_click,
                            args=("exports", "Gender_Yearly_Report.csv", csv_yearly, "wb"),
                            help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                        )
                    else:
                        st.button("Yearly (.csv)", disabled=True, width="stretch")

                with exp_col4:
                    if gender_cache:
                        cache_json = json.dumps(gender_cache, ensure_ascii=False, indent=2).encode('utf-8')
                        fn_cache = format_timestamped_filename("gender_cache.json")
                        st.download_button(
                            "Cache (.json)", 
                            data=cache_json, 
                            file_name=fn_cache, 
                            icon=":material/download:", 
                            width="stretch",
                            on_click=_save_export_on_click,
                            args=("sessions", "gender_cache.json", cache_json, "wb"),
                            help=f"Saves directly to Projects/{get_active_project_name()}/sessions/ and downloads"
                        )
                    else:
                        st.button("Cache (.json)", disabled=True, width="stretch")

                with exp_col5:
                    audit_text = st.session_state.get('last_gender_audit_log', '')
                    if audit_text:
                        fn_log = format_timestamped_filename("gender_audit_report.log")
                        audit_bytes = audit_text.encode('utf-8')
                        st.download_button(
                            "Audit Log", 
                            data=audit_bytes, 
                            file_name=fn_log, 
                            icon=":material/description:", 
                            width="stretch",
                            on_click=_save_export_on_click,
                            args=("logs", "gender_audit_report.log", audit_bytes, "wb"),
                            help=f"Saves directly to Projects/{get_active_project_name()}/logs/ and downloads"
                        )
                    else:
                        st.button("Audit Log", disabled=True, width="stretch", icon=":material/description:")

                with exp_col6:
                    if st.button("Open Folder", icon=":material/folder_open:", width="stretch", key="btn_open_gender_folder", help="Opens active project folder"):
                        open_project_folder("exports")
            _render_gender_tab4()
