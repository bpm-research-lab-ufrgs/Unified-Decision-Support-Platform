import streamlit as st
import pandas as pd
import numpy as np
from typing import Callable, Any, Optional, List, Union
from utils.exports import _download_button, safe_run

def h_index(citations: List[Union[int, float, None]]) -> int:
    try:
        citations = [int(c) for c in citations if pd.notna(c)]
    except Exception:
        return 0
    citations.sort(reverse=True)
    return sum(c >= i + 1 for i, c in enumerate(citations))

def g_index(citations: List[Union[int, float, None]]) -> int:
    try:
        citations = [int(c) for c in citations if pd.notna(c)]
    except Exception:
        return 0
    citations.sort(reverse=True)
    total = 0
    g = 0
    for i, c in enumerate(citations, start=1):
        total += c
        if total >= i**2:
            g = i
    return g

def calculate_lotka_mle(article_counts) -> dict:
    """
    Fits Lotka's discrete power-law P(X=k) = k^(-alpha) / zeta(alpha, 1) via
    exact Maximum Likelihood Estimation (Clauset, Shalizi & Newman, 2009),
    avoiding the small-tail bias of log-log OLS on raw frequency histograms.
    """
    k = np.asarray(article_counts, dtype=float)
    k = k[np.isfinite(k) & (k >= 1)]
    n_authors = int(len(k))
    if n_authors < 2 or int(np.max(k)) <= 1:
        return {
            "n_authors": n_authors,
            "alpha_mle": np.nan,
            "se_alpha": np.nan,
            "ks_stat": np.nan,
            "singletons_pct": float(np.mean(k == 1) * 100.0) if n_authors else 0.0,
            "max_articles": int(np.max(k)) if n_authors else 0,
        }

    from scipy import optimize, special

    sum_log_k = float(np.sum(np.log(k)))

    def _zeta_val(a: float) -> float:
        z = float(special.zeta(a, 1.0))
        if not np.isfinite(z) or z <= 0:
            grid = np.arange(1.0, 20001.0)
            z = float(np.sum(grid ** (-a)))
        return z

    def _nll(alpha: float) -> float:
        z = _zeta_val(alpha)
        if z <= 0 or not np.isfinite(z):
            return 1e18
        return alpha * sum_log_k + n_authors * float(np.log(z))

    res = optimize.minimize_scalar(_nll, bounds=(1.05, 8.0), method="bounded")
    alpha_hat = float(res.x)
    eps = 1e-4
    hess = (_nll(alpha_hat + eps) - 2.0 * _nll(alpha_hat) + _nll(alpha_hat - eps)) / (eps ** 2)
    se_alpha = float(1.0 / np.sqrt(max(hess, 1e-12)))

    max_k = int(np.max(k))
    ks_grid = np.arange(1, max_k + 1, dtype=float)
    pmf = (ks_grid ** (-alpha_hat)) / _zeta_val(alpha_hat)
    cdf_theo = np.cumsum(pmf)
    emp_counts = np.bincount(k.astype(int), minlength=max_k + 1)[1:]
    cdf_emp = np.cumsum(emp_counts) / n_authors
    ks_stat = float(np.max(np.abs(cdf_emp - cdf_theo)))

    return {
        "n_authors": n_authors,
        "alpha_mle": alpha_hat,
        "se_alpha": se_alpha,
        "ks_stat": ks_stat,
        "singletons_pct": float(np.mean(k == 1) * 100.0),
        "max_articles": max_k,
    }


@st.cache_data
def _compute_metrics_per_author_vectorized(df_authors: pd.DataFrame) -> pd.DataFrame:
    if df_authors.empty or "Author" not in df_authors.columns:
        return pd.DataFrame(columns=["Author", "Number of Articles", "Total Citations", "Average Citations", "h-index", "g-index"])

    df_clean = df_authors[["Author", "Times Cited"]].copy()
    df_clean["Times Cited"] = pd.to_numeric(df_clean["Times Cited"], errors="coerce").fillna(0).astype(int)

    # Defensive filtering against empty or invalid placeholder authors
    df_clean = df_clean[df_clean["Author"].notna()]
    df_clean["Author"] = df_clean["Author"].astype(str).str.strip()
    invalid_tokens = {'', 'nan', '<na>', 'none', 'null', 'n/a', 'unknown', 'et al', 'et al.', 'anonymous'}
    df_clean = df_clean[~df_clean["Author"].str.lower().isin(invalid_tokens)]
    df_clean = df_clean[df_clean["Author"].str.len() >= 2]

    if df_clean.empty:
        return pd.DataFrame(columns=["Author", "Number of Articles", "Total Citations", "Average Citations", "h-index", "g-index"])

    # Fast vectorized aggregation
    agg_df = df_clean.groupby("Author")["Times Cited"].agg(
        Number_of_Articles="count",
        Total_Citations="sum"
    )
    agg_df["Average Citations"] = agg_df["Total_Citations"] / agg_df["Number_of_Articles"].replace(0, 1)

    # h-index and g-index can only be > 0 for authors with Total_Citations > 0
    active_authors = set(agg_df[agg_df["Total_Citations"] > 0].index)
    
    h_dict = {}
    g_dict = {}
    
    if active_authors:
        active_df = df_clean[df_clean["Author"].isin(active_authors) & (df_clean["Times Cited"] > 0)]
        for author, group in active_df.groupby("Author"):
            citations = sorted(group["Times Cited"].tolist(), reverse=True)
            # h-index
            h = sum(c >= i + 1 for i, c in enumerate(citations))
            # g-index
            total = 0
            g = 0
            for i, c in enumerate(citations, start=1):
                total += c
                if total >= i**2:
                    g = i
            h_dict[author] = h
            g_dict[author] = g

    agg_df["h-index"] = agg_df.index.map(h_dict).fillna(0).astype(int)
    agg_df["g-index"] = agg_df.index.map(g_dict).fillna(0).astype(int)

    res = agg_df.reset_index().rename(columns={
        "Number_of_Articles": "Number of Articles",
        "Total_Citations": "Total Citations",
        "Average Citations": "Average Citations"
    })
    return res

@safe_run
def calculate_metrics_per_author(df_authors: pd.DataFrame) -> pd.DataFrame:
    return _compute_metrics_per_author_vectorized(df_authors)

@safe_run
def display_top_10_tables(df_results: pd.DataFrame):
    if df_results.empty:
        st.info("No author results to display.")
        return
    st.subheader("Top 10 Authors by Metric")
    col1, col2 = st.columns(2)
    _display_citations(col1, df_results)
    _display_number_and_index(col2, df_results)
    _display_g_index(df_results)

def _display_citations(col, df_results):
    with col:
        top_total = df_results.nlargest(10, "Total Citations")
        t1, b1 = st.columns([0.7, 0.3], vertical_alignment="center")
        with t1:
            st.markdown("**Top 10 by Total Citations**")
        with b1:
            _download_button(top_total, "Download CSV", "top10_total_citations.csv")
        st.dataframe(top_total, width="stretch")

        top_avg = df_results.nlargest(10, "Average Citations")
        t2, b2 = st.columns([0.7, 0.3], vertical_alignment="center")
        with t2:
            st.markdown("**Top 10 by Average Citations**")
        with b2:
            _download_button(top_avg, "Download CSV", "top10_avg_citations.csv")
        st.dataframe(top_avg, width="stretch")

def _display_number_and_index(col, df_results):
    with col:
        top_articles = df_results.nlargest(10, "Number of Articles")
        t1, b1 = st.columns([0.7, 0.3], vertical_alignment="center")
        with t1:
            st.markdown("**Top 10 by Number of Articles**")
        with b1:
            _download_button(top_articles, "Download CSV", "top10_articles.csv")
        st.dataframe(top_articles, width="stretch")

        top_h = df_results.nlargest(10, "h-index")
        t2, b2 = st.columns([0.7, 0.3], vertical_alignment="center")
        with t2:
            st.markdown("**Top 10 by h-index**")
        with b2:
            _download_button(top_h, "Download CSV", "top10_h_index.csv")
        st.dataframe(top_h, width="stretch")

def _display_g_index(df_results):
    top_g = df_results.nlargest(10, "g-index")
    t1, b1 = st.columns([0.85, 0.15], vertical_alignment="center")
    with t1:
        st.markdown("**Top 10 by g-index**")
    with b1:
        _download_button(top_g, "Download CSV", "top10_g_index.csv")
    st.dataframe(top_g, width="stretch")

@safe_run
def display_gini_and_lorenz(df_results: pd.DataFrame):
    st.subheader("Lorenz Curve of Citations")
    if df_results.empty:
        st.info("No author data to compute the Gini coefficient.")
        return
    sorted_citations = np.sort(df_results["Total Citations"].values)
    if sorted_citations[-1] == 0:
        st.info("All authors have zero citations.")
        return

    cumulative_citations = np.cumsum(sorted_citations) / sorted_citations.sum()
    x_axis = np.arange(1, len(sorted_citations) + 1) / len(sorted_citations)
    
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_axis, y=cumulative_citations, mode='lines', name="Lorenz Curve", line=dict(color="#C69C55", width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name="Equality Line", line=dict(color="gray", dash="dash")))
    
    fig.update_layout(
        title="Lorenz Curve of Citation Distribution",
        xaxis=dict(title="Cumulative Fraction of Authors", range=[0, 1.02]),
        yaxis=dict(title="Cumulative Fraction of Citations", range=[0, 1.02]),
        margin=dict(l=20, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, width="stretch")

    n = len(sorted_citations)
    cumulative_sum = np.cumsum(sorted_citations)
    gini = (n + 1 - 2 * np.sum(cumulative_sum) / cumulative_sum[-1]) / n
    st.markdown(f"**Gini Coefficient (Citations):** {gini:.3f}")

    if "Number of Articles" in df_results.columns:
        lotka = calculate_lotka_mle(df_results["Number of Articles"].values)
        if np.isfinite(lotka["alpha_mle"]):
            from scipy import special
            st.subheader("Lotka Author Productivity Distribution (Discrete MLE)")
            k_vals = pd.Series(df_results["Number of Articles"].astype(int)).value_counts().sort_index()
            x_k = k_vals.index.to_numpy(dtype=float)
            y_emp = (k_vals.values / lotka["n_authors"]) * 100.0
            y_mle = ((x_k ** (-lotka["alpha_mle"])) / float(special.zeta(lotka["alpha_mle"], 1.0))) * 100.0
            y_classic = ((x_k ** (-2.0)) / float(special.zeta(2.0, 1.0))) * 100.0

            fig_lotka = go.Figure()
            fig_lotka.add_trace(go.Scatter(x=x_k, y=y_emp, mode="markers", name="Empirical Share (%)", marker=dict(color="#1E293B", size=8)))
            fig_lotka.add_trace(go.Scatter(x=x_k, y=y_mle, mode="lines", name=f"Discrete MLE (α={lotka['alpha_mle']:.2f})", line=dict(color="#C69C55", width=2.5)))
            fig_lotka.add_trace(go.Scatter(x=x_k, y=y_classic, mode="lines", name="Classical Lotka (α=2.00)", line=dict(color="gray", dash="dash")))
            fig_lotka.update_layout(
                title="Author Productivity Law (Log-Log Scale)",
                xaxis=dict(title="Articles per Author (k)", type="log"),
                yaxis=dict(title="Share of Authors (%)", type="log"),
                margin=dict(l=20, r=20, t=40, b=40),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_lotka, width="stretch")
            st.markdown(
                f"**Lotka Exponent (Discrete MLE):** $\\hat{{\\alpha}} = {lotka['alpha_mle']:.2f} \\pm {lotka['se_alpha']:.2f}$ "
                f"| **Singletons ($k=1$):** {lotka['singletons_pct']:.1f}% | **$D_{{KS}}$:** {lotka['ks_stat']:.4f}"
            )
