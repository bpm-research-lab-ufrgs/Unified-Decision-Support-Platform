import streamlit as st
import pandas as pd
import numpy as np
from typing import Callable, Any, Optional, List, Union

from dashboard.metrics_general import display_header_data, display_most_cited_per_year_graph, display_authors_with_more_citations, display_error_info
from dashboard.metrics_impact import calculate_metrics_per_author, display_top_10_tables, display_gini_and_lorenz
from dashboard.metrics_aging import display_citation_data_per_year
from utils.author_utils import split_authors_string


@st.cache_data(max_entries=10, show_spinner=False)
def _prepare_dashboard_author_table(df_author_cols: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Explode and clean author rows once per dataset so header KPIs and metrics share the result."""
    parsed_authors = df_author_cols["Author"].apply(
        lambda x: split_authors_string(str(x)) if pd.notna(x) else []
    )
    df_authors = df_author_cols.assign(Author=parsed_authors).explode("Author")
    df_authors = df_authors[df_authors["Author"].notna()].copy()
    df_authors["Author"] = df_authors["Author"].astype(str).str.strip()
    invalid_tokens = {'', 'nan', '<na>', 'none', 'null', 'n/a', 'unknown', 'et al', 'et al.', 'anonymous'}
    df_authors = df_authors[~df_authors["Author"].str.lower().isin(invalid_tokens)]
    valid_unique = df_authors[df_authors["Author"].str.len() >= 2]["Author"].nunique()
    return int(valid_unique), df_authors

def show(profile="ALL"):
    st.markdown("<h2 style='font-size: 24px; font-weight: 700; color: #1E293B;'><i class='bi bi-bar-chart-line-fill' style='color: #697aa2;'></i> Main Dashboard</h2>", unsafe_allow_html=True)

    if 'master_df' not in st.session_state or st.session_state.master_df is None:
        st.warning("Please upload or process a file in the 'Data Prep & Upload' tab first.")
        return

    # Fetch the dataset directly from memory (use working_df for Focus Mode support)
    if 'working_df' in st.session_state:
        df = st.session_state.working_df.copy()
    else:
        df = st.session_state.master_df.copy()

    # Safety validation to ensure required columns exist
    expected = {"Author", "Title", "Times Cited", "Publication Year"}
    missing = expected - set(df.columns)
    if missing:
        st.error(f"Missing required columns for this analysis: {', '.join(missing)}")
        return

    if "Publication Year" in df.columns:
        from utils.formatters import clean_year_series
        df["Publication Year"] = clean_year_series(df["Publication Year"])

    if "Times Cited" in df.columns:
        df["Times Cited"] = pd.to_numeric(df["Times Cited"], errors="coerce").fillna(0).astype(int)

    if df.empty:
        st.warning("The loaded dataset is empty.")
        return

    if "Author" not in df.columns or df["Author"].dropna().empty:
        display_header_data(df, num_authors=0)
        st.warning("No author information available.")
        return

    author_cols = [c for c in ["Author", "Title", "Times Cited", "Publication Year"] if c in df.columns]
    num_unique_authors, df_authors = _prepare_dashboard_author_table(df[author_cols])
    display_header_data(df, num_authors=num_unique_authors)
    df_results = calculate_metrics_per_author(df_authors)

    # Graphs and tables
    display_top_10_tables(df_results)
    display_most_cited_per_year_graph(df)
    display_authors_with_more_citations(df_results, df)
    display_gini_and_lorenz(df_results)
    display_citation_data_per_year(df)
    display_error_info(df, key_prefix="dash_main")
    _write_bibliometric_dashboard_audit_log(df, df_results)


def _write_bibliometric_dashboard_audit_log(df: pd.DataFrame, df_results: pd.DataFrame):
    """Generate and persist the 4-block PUAC audit log for Descriptive Scientometric KPIs."""
    from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer, save_audit_log
    from utils.project_manager import format_timestamped_filename
    from dashboard.metrics_impact import h_index, g_index, calculate_lotka_mle

    n_papers = len(df)
    n_authors = len(df_results)
    lotka = calculate_lotka_mle(df_results["Number of Articles"].values) if (not df_results.empty and "Number of Articles" in df_results.columns) else {"alpha_mle": np.nan, "se_alpha": np.nan, "ks_stat": np.nan, "singletons_pct": 0.0}
    cits_series = pd.to_numeric(df["Times Cited"], errors="coerce").fillna(0).astype(int)
    tot_cits = int(cits_series.sum())
    mean_cits = float(cits_series.mean()) if n_papers > 0 else 0.0
    med_cits = float(cits_series.median()) if n_papers > 0 else 0.0
    max_cits = int(cits_series.max()) if n_papers > 0 else 0
    corpus_h = h_index(cits_series.tolist())
    corpus_g = g_index(cits_series.tolist())

    # Gini on authors and on articles
    def _calc_gini(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return 0.0
        s_arr = np.sort(arr)
        if s_arr[-1] == 0:
            return 0.0
        n_v = len(s_arr)
        csum = np.cumsum(s_arr)
        return float((n_v + 1.0 - 2.0 * np.sum(csum) / csum[-1]) / n_v)

    gini_authors = _calc_gini(df_results["Total Citations"].values) if not df_results.empty else 0.0
    gini_articles = _calc_gini(cits_series.values)

    yr_num = pd.to_numeric(df["Publication Year"], errors="coerce").dropna().astype(int)
    yr_span = f"{int(yr_num.min())} - {int(yr_num.max())}" if not yr_num.empty else "N/A"
    lotka_str = (
        f"alpha_MLE = {lotka['alpha_mle']:.2f} +/- {lotka['se_alpha']:.2f} (D_KS = {lotka['ks_stat']:.4f}, singletons = {lotka['singletons_pct']:.1f}%)"
        if np.isfinite(lotka.get("alpha_mle", np.nan))
        else "N/A"
    )

    kpi_lines = build_audit_header(
        module_title="Descriptive Scientometric Performance & Impact Laws",
        module_code="MOD-09-BIBLIOMETRIC-KPIS",
        input_rows=n_papers,
        output_rows=n_papers,
        extra_meta={
            "Publication Span": yr_span,
            "Unique Disambiguated Authors": f"{n_authors:,} authors",
            "Total Corpus Citations": f"{tot_cits:,} (Mean: {mean_cits:.2f}, Median: {med_cits:.1f}, Max: {max_cits:,})",
            "Global Corpus Indices": f"h-index = {corpus_h} | g-index = {corpus_g}",
            "Gini Concentration Index": f"G_authors = {gini_authors:.4f} | G_articles = {gini_articles:.4f}",
            "Lotka Productivity Law (MLE)": lotka_str,
        },
    )
    kpi_lines.extend(
        build_parameter_ledger(
            {
                "Hirsch h-index Estimator": "h = max{i : c_(i) >= i} (Hirsch, 2005)",
                "Egghe g-index Estimator": "g = max{i : sum_{k<=i} c_(k) >= i^2} (Egghe, 2006)",
                "Lorenz-Gini Concentration": "G = (n + 1 - 2 * sum(cum_c) / tot_c) / n",
                "Lotka Power-Law Estimator": "Discrete MLE P(X=k) = k^(-alpha) / zeta(alpha, 1) (Clauset et al., 2009)",
            }
        )
    )

    kpi_lines.extend([
        "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
        "  3.1. Macroscopic Scientometric Impact Summary:",
        f"    - Total Evaluated Publications (N)      : {n_papers:>8,}",
        f"    - Unique Authors Identified             : {n_authors:>8,}",
        f"    - Total Cumulative Citations            : {tot_cits:>8,}",
        f"    - Mean / Median Citations per Article   : {mean_cits:>8.2f} / {med_cits:.1f}",
        f"    - Global Corpus h-index / g-index       : h = {corpus_h:<4} / g = {corpus_g:<4}",
        f"    - Author Citation Gini Coefficient      : {gini_authors:>8.4f}",
        f"    - Article Citation Gini Coefficient     : {gini_articles:>8.4f}",
        f"    - Lotka Productivity Fit (Discrete MLE) : {lotka_str}",
        "",
        "  3.2. Top-10 Authors by Scientometric Impact (Sorted by Total Citations):",
        f"  {'Rank':>4} | {'Author':<32} | {'Articles':>8} | {'Citations':>10} | {'Avg Cit':>8} | {'h-index':>7} | {'g-index':>7}",
        "  " + "-" * 92,
    ])
    if not df_results.empty:
        top10_auth = df_results.sort_values(["Total Citations", "h-index"], ascending=[False, False]).head(10)
        for rk_a, (_, r_a) in enumerate(top10_auth.iterrows(), start=1):
            kpi_lines.append(
                f"  {rk_a:>4} | {str(r_a['Author'])[:32]:<32} | {int(r_a['Number of Articles']):>8,} | {int(r_a['Total Citations']):>10,} | {float(r_a['Average Citations']):>8.2f} | {int(r_a['h-index']):>7} | {int(r_a['g-index']):>7}"
            )
    kpi_lines.append("-" * 88)

    # Block IV: Top-15 Most Cited Landmark Articles
    kpi_lines.append("[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]")
    kpi_lines.append("  Top-15 Most Cited Landmark Publications in Corpus:")
    df_top_c = df.assign(_cit_num=cits_series).sort_values("_cit_num", ascending=False).head(15)
    for rk_p, (_, r_p) in enumerate(df_top_c.iterrows(), start=1):
        p_yr = str(r_p.get("Publication Year", "N/A"))[:6]
        p_cit = int(r_p.get("_cit_num", 0))
        p_doi = str(r_p.get("DOI", "N/A"))[:24]
        p_title = str(r_p.get("Title", "Untitled"))[:62]
        kpi_lines.append(f"  [{rk_p:02d}] Citations: {p_cit:>6,} | Year: {p_yr:<6} | DOI: {p_doi:<24} | \"{p_title}\"")

    kpi_lines.extend(build_audit_footer("MOD-09-BIBLIOMETRIC-KPIS"))
    kpi_sig = f"dash_{n_papers}_{n_authors}_{tot_cits}_{corpus_h}_{corpus_g}"
    _, kpi_report_txt = save_audit_log("bibliometric_indicators", kpi_lines, dedup_signature=kpi_sig)

    st.divider()
    fn_kpi_log = format_timestamped_filename("bibliometric_indicators.log")
    st.download_button(
        "Download Scientometric KPI & Impact Laws Audit Log (.log)",
        data=kpi_report_txt,
        file_name=fn_kpi_log,
        mime="text/plain",
        icon=":material/analytics:",
        width="stretch",
        key="btn_dl_dash_kpi_log",
    )