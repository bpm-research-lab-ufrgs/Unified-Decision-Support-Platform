import pandas as pd
import numpy as np
import re
from typing import Tuple

def normalize_doi(val) -> str:
    """Standardizes a DOI string: strips URL prefixes, doi: label, whitespace, and lowercases."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().lower()
    s = re.sub(r'^https?://(dx\.)?doi\.org/', '', s)
    s = re.sub(r'^doi:\s*', '', s)
    s = s.strip().rstrip('/')
    return s if s and s not in ('nan', '<na>', 'none', 'null', '') else None

def normalize_openalex_id(val) -> str:
    """Standardizes an OpenAlex ID (e.g. 'https://openalex.org/W2122410182' -> 'W2122410182')."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    s = re.sub(r'^https?://openalex\.org/', '', s).strip()
    return s.upper() if s and s.lower() not in ('nan', '<na>', 'none', 'null', '') else None

def normalize_pmid(val) -> str:
    """Standardizes a PubMed ID string."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    # Guard: PubMed Central IDs (PMCID) must not be confused with PubMed IDs (PMID)
    if s.upper().startswith('PMC'):
        return None
    if s.endswith('.0'):
        s = s[:-2]
    # Digits only check
    digits = re.sub(r'\D', '', s)
    return digits if digits and digits not in ('0', '') else None

def normalize_title(val) -> str:
    """
    Standardizes a title for deduplication:
    Strips translated bracket notation like '[ON ARTIFICIAL INTELLIGENCE]' -> 'on artificial intelligence',
    removes punctuation, collapses whitespace, and lowercases.
    """
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().lower()
    # Strip enclosing square brackets or parentheses commonly added by NLM / Medline for translations
    s = re.sub(r'^[\[\(]\s*|\s*[\]\)]$', '', s)
    # Remove punctuation
    s = re.sub(r'[^\w\s]', '', s)
    # Collapse whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s if s and s not in ('nan', '<na>', 'none', 'null', '') else None

def is_blank_value(val) -> bool:
    """Checks whether a cell value is null, empty string, or blank placeholder."""
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    if isinstance(val, (list, tuple, pd.Series, np.ndarray)):
        if len(val) == 0:
            return True
        return all(is_blank_value(v) for v in val)
    s = str(val).strip()
    return s.lower() in ('', 'nan', '<na>', 'none', 'null')

def compute_row_richness(row: pd.Series) -> float:
    """
    Calculates metadata richness for a record:
    Richness = (N_non_null * 10^6) + Times_Cited
    where non-null counts only truly populated, non-empty attributes.
    """
    valid_count = sum(1 for col, val in row.items() if not str(col).startswith('_') and not is_blank_value(val))
    try:
        cit = float(row.get('Times Cited', 0)) if not pd.isna(row.get('Times Cited', 0)) else 0.0
    except (ValueError, TypeError):
        cit = 0.0
    return valid_count * 1000000.0 + cit

def merge_duplicate_records(primary: pd.Series, donor: pd.Series) -> pd.Series:
    """
    Fuses two duplicate records cell-by-cell to preserve maximal information:
    - Retains primary record's populated fields as authoritative baseline.
    - Preserves primary record's 'Source File' provenance, ensuring the article is
      anchored to the source file that contributed the richest/most correct record.
    - Backfills any missing or empty fields in primary from donor.
    - For 'Times Cited', takes the maximum non-null citation count across duplicates.
    - For 'Abstract', if primary has a short/truncated abstract and donor has a substantially
      longer one, preserves the longer narrative.
    - Dynamically updates '_richness' to reflect the enhanced metadata completeness.
    """
    fused = primary.copy()
    for col in primary.index:
        if str(col).startswith('_'):
            continue
        p_val = fused[col]
        d_val = donor.get(col)
        
        # If primary field is missing or empty, backfill from donor
        if is_blank_value(p_val):
            if not is_blank_value(d_val):
                fused[col] = d_val
        else:
            # Domain-specific optimizations when both records provide data:
            if col == 'Times Cited':
                try:
                    c1 = float(p_val) if not pd.isna(p_val) else 0.0
                    c2 = float(d_val) if not pd.isna(d_val) else 0.0
                    fused[col] = int(max(c1, c2))
                except (ValueError, TypeError):
                    pass
            elif col == 'Abstract' and not is_blank_value(d_val):
                p_str = str(p_val).strip()
                d_str = str(d_val).strip()
                # Preserve longer abstract if primary is short or truncated (e.g. ends with '...')
                if len(d_str) > len(p_str) and (len(p_str) < 150 or p_str.endswith('...') or len(d_str) >= len(p_str) * 1.5):
                    fused[col] = d_val

    fused['_richness'] = compute_row_richness(fused)
    return fused

def deduplicate_dataset(df: pd.DataFrame, return_duplicates: bool = False, phase_name: str = "Ingestion") -> Tuple[pd.DataFrame, int] | Tuple[pd.DataFrame, int, list]:
    """
    Multi-stage hierarchical deduplication for bibliographic datasets:
    1. DOI deduplication (exact normalized DOI match, guarded against conflicting PMIDs)
    2. OpenAlex ID deduplication (exact canonical OpenAlex ID match)
    3. PMID deduplication (exact PubMed ID match)
    4. Normalized Title + Authors deduplication (guarded against conflicting DOIs/PMIDs)

    When duplicates are identified within each stage:
    - Records in each duplicate cluster are sorted by metadata richness (Equation 5.1: non-null fields * 10^6 + citations).
    - The record of highest richness serves as the authoritative primary survivor, preserving its
      'Source File' provenance and populated attributes.
    - Cell-by-cell backfilling copies any unique missing fields from discarded records into the survivor.
    - Maximum reported citations and most informative abstracts are preserved.

    Returns:
        If return_duplicates is False: (deduplicated_df, total_duplicates_removed)
        If return_duplicates is True:  (deduplicated_df, total_duplicates_removed, duplicates_list)
    """
    if df is None or df.empty:
        return (df, 0, []) if return_duplicates else (df, 0)

    initial_count = len(df)
    df_clean = df.copy()

    # Pre-calculate metadata richness for intelligent record preservation
    eval_cols = [c for c in df_clean.columns if not str(c).startswith('_')]
    cit_col = df_clean["Times Cited"] if "Times Cited" in df_clean.columns else pd.Series(0, index=df_clean.index)
    cit_numeric = pd.to_numeric(cit_col, errors="coerce").fillna(0)
    non_null_counts = df_clean[eval_cols].map(lambda v: not is_blank_value(v)).sum(axis=1)
    df_clean["_richness"] = non_null_counts * 1000000.0 + cit_numeric

    duplicates_list = []
    
    def _apply_dedup(df_subset, subset_col, stage_name):
        df_subset = df_subset.sort_values("_richness", ascending=False)
        dup_mask = df_subset.duplicated(subset=[subset_col], keep=False)
        if not dup_mask.any():
            return df_subset
            
        surviving_rows = []
        for key_val, group in df_subset.groupby(subset_col, sort=False):
            if len(group) == 1:
                surviving_rows.append(group.iloc[0])
                continue
                
            primary = group.iloc[0].copy()
            for i in range(1, len(group)):
                donor = group.iloc[i]
                if return_duplicates:
                    duplicates_list.append({
                        'phase': phase_name,
                        'stage': stage_name,
                        'kept': primary.copy(),
                        'removed': donor
                    })
                primary = merge_duplicate_records(primary, donor)
            surviving_rows.append(primary)
            
        return pd.DataFrame(surviving_rows, columns=df_subset.columns)

    # Stage 1: DOI Deduplication
    if "DOI" in df_clean.columns:
        norm_doi = df_clean["DOI"].apply(normalize_doi)
        has_doi = norm_doi.notna()
        if has_doi.any():
            df_doi = df_clean[has_doi].copy()
            df_doi["_norm_doi"] = norm_doi[has_doi]
            df_doi = df_doi.sort_values("_richness", ascending=False)
            
            # NOTE / SPECIAL HANDLING:
            # Certain medical and scientific journals (e.g., NEJM, The Lancet, JAMA) assign a single
            # shared DOI to an entire Correspondence / Letters to the Editor section (e.g., '10.1056/NEJMc2408971').
            # However, the National Library of Medicine (PubMed / NLM) indexes each individual letter
            # and the authors' reply as distinct publications with unique PMIDs (e.g., PMID 39321378 vs PMID 39321381).
            # Because these represent distinct dialogue contributions (e.g. Letter vs. Reply) written by
            # different authors rather than duplicate versions of the same article, records sharing a DOI
            # but bearing conflicting non-null PMIDs must NOT be merged and must be preserved as distinct records.
            surviving_rows = []
            
            for doi_val, group in df_doi.groupby("_norm_doi", sort=False):
                if len(group) == 1:
                    surviving_rows.append(group.iloc[0])
                    continue
                
                clusters = []
                for idx, row in group.iterrows():
                    row_pmid = normalize_pmid(row.get('PMID')) if 'PMID' in row else None
                    
                    merged = False
                    for c in clusters:
                        conflict = False
                        if row_pmid and c['pmid'] and row_pmid != c['pmid']:
                            conflict = True
                            
                        if not conflict:
                            if return_duplicates:
                                duplicates_list.append({
                                    'phase': phase_name,
                                    'stage': 'DOI',
                                    'kept': c['row'].copy(),
                                    'removed': row
                                })
                            c['row'] = merge_duplicate_records(c['row'], row)
                            if not c['pmid'] and row_pmid:
                                c['pmid'] = row_pmid
                            merged = True
                            break
                    
                    if not merged:
                        clusters.append({
                            'row': row.copy(),
                            'pmid': row_pmid
                        })
                        
                for c in clusters:
                    surviving_rows.append(c['row'])
                        
            df_doi = pd.DataFrame(surviving_rows, columns=df_doi.columns).drop(columns=["_norm_doi"])
            df_no_doi = df_clean[~has_doi]
            df_clean = pd.concat([df_doi, df_no_doi], ignore_index=True)

    # Stage 2: OpenAlex ID Deduplication
    if "OpenAlex ID" in df_clean.columns:
        norm_oa = df_clean["OpenAlex ID"].apply(normalize_openalex_id)
        has_oa = norm_oa.notna()
        if has_oa.any():
            df_oa = df_clean[has_oa].copy()
            df_oa["_norm_oa"] = norm_oa[has_oa]
            df_oa = _apply_dedup(df_oa, "_norm_oa", "OpenAlex ID").drop(columns=["_norm_oa"])
            df_no_oa = df_clean[~has_oa]
            df_clean = pd.concat([df_oa, df_no_oa], ignore_index=True)

    # Stage 3: PMID Deduplication
    if "PMID" in df_clean.columns:
        norm_pmid = df_clean["PMID"].apply(normalize_pmid)
        has_pmid = norm_pmid.notna()
        if has_pmid.any():
            df_pm = df_clean[has_pmid].copy()
            df_pm["_norm_pm"] = norm_pmid[has_pmid]
            df_pm = _apply_dedup(df_pm, "_norm_pm", "PMID").drop(columns=["_norm_pm"])
            df_no_pm = df_clean[~has_pmid]
            df_clean = pd.concat([df_pm, df_no_pm], ignore_index=True)

    # Stage 4: Normalized Title + Authors Deduplication
    if "Title" in df_clean.columns and "Author" in df_clean.columns:
        norm_title = df_clean["Title"].apply(normalize_title)
        
        def normalize_author(val):
            if pd.isna(val):
                return ""
            s = str(val).strip().lower()
            s = re.sub(r'[^\w\s]', '', s)
            s = re.sub(r'\s+', ' ', s).strip()
            return s
            
        norm_author = df_clean["Author"].apply(normalize_author)
        
        has_title = norm_title.notna() & (norm_title.str.len() >= 10)
        
        if has_title.any():
            df_t = df_clean[has_title].copy()
            df_t["_norm_t"] = norm_title[has_title]
            df_t["_norm_a"] = norm_author[has_title]
            
            df_t["_dedup_t_key"] = df_t["_norm_t"] + " | " + df_t["_norm_a"]
            df_t = df_t.sort_values("_richness", ascending=False)
            
            surviving_rows = []
            
            for key, group in df_t.groupby("_dedup_t_key", sort=False):
                if len(group) == 1:
                    surviving_rows.append(group.iloc[0])
                    continue
                
                clusters = []
                for idx, row in group.iterrows():
                    row_doi = normalize_doi(row.get('DOI')) if 'DOI' in row else None
                    row_pmid = normalize_pmid(row.get('PMID')) if 'PMID' in row else None
                    
                    merged = False
                    for c in clusters:
                        conflict = False
                        if row_doi and c['doi'] and row_doi != c['doi']:
                            conflict = True
                        if row_pmid and c['pmid'] and row_pmid != c['pmid']:
                            conflict = True
                            
                        if not conflict:
                            if return_duplicates:
                                duplicates_list.append({
                                    'phase': phase_name,
                                    'stage': 'Title + Authors',
                                    'kept': c['row'].copy(),
                                    'removed': row
                                })
                            c['row'] = merge_duplicate_records(c['row'], row)
                            if not c['doi'] and row_doi: c['doi'] = row_doi
                            if not c['pmid'] and row_pmid: c['pmid'] = row_pmid
                            merged = True
                            break
                    
                    if not merged:
                        clusters.append({
                            'row': row.copy(),
                            'doi': row_doi,
                            'pmid': row_pmid
                        })
                for c in clusters:
                    surviving_rows.append(c['row'])
            
            df_t = pd.DataFrame(surviving_rows, columns=df_t.columns)
            df_t = df_t.drop(columns=["_norm_t", "_norm_a", "_dedup_t_key"])
            
            df_no_t = df_clean[~has_title]
            df_clean = pd.concat([df_t, df_no_t], ignore_index=True)

    # Clean up temporary ranking/helper columns
    temp_cols = [c for c in df_clean.columns if str(c).startswith('_')]
    if temp_cols:
        df_clean = df_clean.drop(columns=temp_cols)

    df_clean = df_clean.reset_index(drop=True)
    duplicates_removed = initial_count - len(df_clean)
    if return_duplicates:
        return df_clean, duplicates_removed, duplicates_list
    return df_clean, duplicates_removed
