from collections import OrderedDict
import io
import threading
import warnings

import pandas as pd
import streamlit as st

EXCEL_MAX_URLS = 65530
EXCEL_MAX_ROWS = 1048575

_EXPORT_CACHE_MAX = 8
_EXPORT_CACHE: OrderedDict = OrderedDict()
_EXPORT_CACHE_LOCK = threading.Lock()
_URL_PREFIXES = ("http://", "https://", "ftp://", "mailto:", "internal:", "external:")


def _export_cache_key(kind: str, df: pd.DataFrame) -> tuple:
    """Build a fast, unhashable-safe cache key for deferred export generation."""
    if df is None:
        return (kind, 0, (), "", "")
    head_sig = repr(df.head(3).values.tolist()) if len(df) > 0 else ""
    tail_sig = repr(df.tail(3).values.tolist()) if len(df) > 3 else ""
    return (kind, len(df), tuple(df.columns), head_sig, tail_sig)


def _get_or_build_export(kind: str, df: pd.DataFrame, builder) -> bytes:
    key = _export_cache_key(kind, df)
    with _EXPORT_CACHE_LOCK:
        if key in _EXPORT_CACHE:
            _EXPORT_CACHE.move_to_end(key)
            return _EXPORT_CACHE[key]
    data = builder(df)
    with _EXPORT_CACHE_LOCK:
        _EXPORT_CACHE[key] = data
        _EXPORT_CACHE.move_to_end(key)
        while len(_EXPORT_CACHE) > _EXPORT_CACHE_MAX:
            _EXPORT_CACHE.popitem(last=False)
    return data


def count_excel_urls(df: pd.DataFrame, stop_at: int | None = None) -> int:
    """Count cells whose string value xlsxwriter would convert into an Excel hyperlink."""
    if df is None or df.empty:
        return 0
    total = 0
    for col in df.columns:
        series = df[col]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            non_null = series.dropna()
            if non_null.empty:
                continue
            s_lower = non_null.astype(str).str.lstrip().str.lower()
            total += int(s_lower.str.startswith(_URL_PREFIXES).sum())
            if stop_at is not None and total >= stop_at:
                return total
    return total


@st.cache_data(show_spinner=False)
def check_excel_export_limits(df: pd.DataFrame) -> dict:
    """Inspect whether a DataFrame exceeds Excel worksheet row or hyperlink limits."""
    row_count = len(df) if df is not None else 0
    exceeds_max_rows = row_count > EXCEL_MAX_ROWS
    url_count = count_excel_urls(df, stop_at=EXCEL_MAX_URLS + 1) if df is not None and not df.empty else 0
    return {
        "row_count": row_count,
        "exceeds_max_rows": exceeds_max_rows,
        "url_count": url_count,
        "exceeds_max_urls": url_count > EXCEL_MAX_URLS,
    }

def _is_empty_val(val):
    if val is None:
        return True
    if isinstance(val, (list, tuple, set)):
        for item in val:
            if pd.notna(item) and str(item).strip() != '' and str(item).strip().lower() not in ('nan', '<na>', 'none'):
                return False
        return True
    if isinstance(val, pd.Series):
        for item in val:
            if pd.notna(item) and str(item).strip() != '' and str(item).strip().lower() not in ('nan', '<na>', 'none'):
                return False
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    v_str = str(val).strip().lower()
    return v_str == '' or v_str == 'nan' or v_str == '<na>' or v_str == 'none'

def _get_val(row, key):
    """Safely extracts a scalar non-empty string value from a row, handling Series and duplicate columns."""
    val = row.get(key)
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

def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures unique columns and clean data formatting before exporting."""
    res = df
    if not df.columns.is_unique:
        unique_cols = list(dict.fromkeys(df.columns))
        merged_data = {}
        for col in unique_cols:
            sub = df.loc[:, df.columns == col]
            if sub.ndim == 1 or sub.shape[1] == 1:
                merged_data[col] = sub.iloc[:, 0] if sub.ndim > 1 else sub
            else:
                sub_cleaned = sub.apply(lambda col_s: col_s.apply(
                    lambda val: pd.NA if _is_empty_val(val) else val
                ))
                combined = sub_cleaned.bfill(axis=1).iloc[:, 0]
                merged_data[col] = combined
        res = pd.DataFrame(merged_data, index=df.index)
    if "Publication Year" in res.columns:
        from utils.formatters import clean_year_series
        res = res.copy()
        res["Publication Year"] = clean_year_series(res["Publication Year"])
    return res

def _build_csv_bytes(df: pd.DataFrame) -> bytes:
    df_clean = _clean_df(df)
    return df_clean.to_csv(index=False).encode("utf-8-sig")


def _build_excel_bytes(df: pd.DataFrame) -> bytes:
    df_clean = _clean_df(df)
    if len(df_clean) > EXCEL_MAX_ROWS:
        raise ValueError(
            f"Dataset has {len(df_clean):,} rows, exceeding Excel's limit of {EXCEL_MAX_ROWS:,} rows per worksheet. Please use CSV export instead."
        )

    exceeds_urls = count_excel_urls(df_clean, stop_at=EXCEL_MAX_URLS + 1) > EXCEL_MAX_URLS
    writer_kwargs = {"engine": "xlsxwriter"}
    if exceeds_urls:
        # Preserve URL cells as plain text instead of hitting Excel's 65,530-URL limit per sheet.
        writer_kwargs["engine_kwargs"] = {"options": {"strings_to_urls": False}}

    output = io.BytesIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module=r"xlsxwriter(\..*)?")
        with pd.ExcelWriter(output, **writer_kwargs) as writer:
            df_clean.to_excel(writer, index=False, sheet_name="Data")
    return output.getvalue()


def _build_ris_bytes(df: pd.DataFrame) -> bytes:
    """Basic RIS generator from DataFrame with robust type handling."""
    from utils.formatters import clean_year_value

    df_clean = _clean_df(df)
    ris_content = []
    for _, row in df_clean.iterrows():
        ris_content.append("TY  - JOUR")

        title = _get_val(row, 'Title')
        if title:
            ris_content.append(f"T1  - {title}")

        author_str = _get_val(row, 'Author')
        if author_str:
            for author in author_str.split(','):
                if author.strip():
                    ris_content.append(f"AU  - {author.strip()}")

        py_str = _get_val(row, 'Publication Year')
        if py_str:
            py_clean = clean_year_value(py_str)
            if py_clean:
                ris_content.append(f"PY  - {py_clean}")

        doi = _get_val(row, 'DOI')
        if doi:
            ris_content.append(f"DO  - {doi}")

        abstract = _get_val(row, 'Abstract')
        if abstract:
            ris_content.append(f"AB  - {abstract}")

        ris_content.append("ER  - \n")

    return "\n".join(ris_content).encode("utf-8")


def _build_bib_bytes(df: pd.DataFrame) -> bytes:
    """Basic BibTeX generator from DataFrame with robust type handling."""
    from utils.formatters import clean_year_value

    df_clean = _clean_df(df)
    bib_content = []
    for i, row in df_clean.iterrows():
        author_str = _get_val(row, 'Author')
        author = author_str.replace(',', ' and ') if author_str else 'Unknown'

        title = _get_val(row, 'Title') or 'Unknown'

        py_str = _get_val(row, 'Publication Year')
        year = clean_year_value(py_str) or 'Unknown'

        entry = f"@article{{ref{i},\n"
        entry += f"  title={{ {title} }},\n"
        entry += f"  author={{ {author} }},\n"
        entry += f"  year={{ {year} }},\n"

        publisher = _get_val(row, 'Publisher') or _get_val(row, 'Journal')
        if publisher:
            entry += f"  journal={{ {publisher} }},\n"

        doi = _get_val(row, 'DOI')
        if doi:
            entry += f"  doi={{ {doi} }},\n"

        entry += "}\n"
        bib_content.append(entry)

    return "\n".join(bib_content).encode("utf-8")


def _build_nbib_bytes(df: pd.DataFrame) -> bytes:
    """Basic NBIB generator from DataFrame with robust type handling."""
    from utils.formatters import clean_year_value

    df_clean = _clean_df(df)
    nbib_content = []
    for _, row in df_clean.iterrows():
        pmid = _get_val(row, 'PMID')
        if pmid:
            nbib_content.append(f"PMID- {pmid}")

        title = _get_val(row, 'Title')
        if title:
            nbib_content.append(f"TI  - {title}")

        author_str = _get_val(row, 'Author')
        if author_str:
            for author in author_str.split(','):
                if author.strip():
                    nbib_content.append(f"FAU - {author.strip()}")

        py_str = _get_val(row, 'Publication Year')
        if py_str:
            py_clean = clean_year_value(py_str)
            if py_clean:
                nbib_content.append(f"DP  - {py_clean}")

        doi = _get_val(row, 'DOI')
        if doi:
            nbib_content.append(f"AID - {doi} [doi]")

        abstract = _get_val(row, 'Abstract')
        if abstract:
            nbib_content.append(f"AB  - {abstract}")

        journal = _get_val(row, 'Journal') or _get_val(row, 'Publisher')
        if journal:
            nbib_content.append(f"JT  - {journal}")

        keywords = _get_val(row, 'Keywords')
        if keywords:
            for kw in str(keywords).split(';'):
                if kw.strip():
                    nbib_content.append(f"OT  - {kw.strip()}")

        nbib_content.append("")

    return "\n".join(nbib_content).encode("utf-8")


def generate_csv_bytes(df: pd.DataFrame) -> bytes:
    """Thread-safe, lazily callable CSV export generator with bounded in-memory caching."""
    return _get_or_build_export("csv", df, _build_csv_bytes)


def generate_excel_bytes(df: pd.DataFrame) -> bytes:
    """Thread-safe, lazily callable Excel export generator with URL/row limit guards."""
    return _get_or_build_export("xlsx", df, _build_excel_bytes)


def generate_ris_bytes(df: pd.DataFrame) -> bytes:
    """Thread-safe, lazily callable RIS export generator."""
    return _get_or_build_export("ris", df, _build_ris_bytes)


def generate_bib_bytes(df: pd.DataFrame) -> bytes:
    """Thread-safe, lazily callable BibTeX export generator."""
    return _get_or_build_export("bib", df, _build_bib_bytes)


def generate_nbib_bytes(df: pd.DataFrame) -> bytes:
    """Thread-safe, lazily callable NBIB export generator."""
    return _get_or_build_export("nbib", df, _build_nbib_bytes)


@st.cache_data
def df_to_csv(df: pd.DataFrame) -> bytes:
    return _build_csv_bytes(df)


@st.cache_data
def df_to_excel(df: pd.DataFrame) -> bytes:
    return _build_excel_bytes(df)


@st.cache_data
def df_to_ris(df: pd.DataFrame) -> bytes:
    """Basic RIS generator from DataFrame with robust type handling."""
    return _build_ris_bytes(df)


@st.cache_data
def df_to_bib(df: pd.DataFrame) -> bytes:
    """Basic BibTeX generator from DataFrame with robust type handling."""
    return _build_bib_bytes(df)


@st.cache_data
def df_to_nbib(df: pd.DataFrame) -> bytes:
    """Basic NBIB generator from DataFrame with robust type handling."""
    return _build_nbib_bytes(df)