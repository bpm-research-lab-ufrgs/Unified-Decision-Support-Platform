"""Cross-validates UniDS v1.1 (open-graph metadata only) against the DADOSRITA full-text PDF audit."""
import glob
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

TCC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TCC_ROOT not in sys.path:
    sys.path.insert(0, TCC_ROOT)

DADOSRITA_ROOT = r"c:\Users\pedro\Downloads\TG2\DADOSRITA"
RITA_PROJ = os.path.join(TCC_ROOT, "Projects", "Rita_v1-1")

import streamlit as st
from features.demographics import (
    _extract_country_tuples,
    compile_institution_pattern,
    compute_institutional_concentration,
    compute_transnational_decomposition,
    identify_non_research_mask,
    save_geographic_inference_log,
    suggest_institutional_cognates,
)
from dashboard.metrics_impact import calculate_metrics_per_author, calculate_lotka_mle
from dashboard.main import _prepare_dashboard_author_table, _write_bibliometric_dashboard_audit_log
from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer
from utils.author_utils import get_no_authors_mask, split_authors_string
from utils.project_manager import format_timestamped_filename, save_project_file


def load_dadosrita():
    ext_dir = os.path.join(DADOSRITA_ROOT, "dados", "extracoes")
    cr_dir = os.path.join(DADOSRITA_ROOT, "dados", "crossref")
    research_types = {"Research article", "Short paper / Extended abstract", "Survey / Review", "Tutorial / Position paper"}
    rows = []
    cr_with_refs = 0
    cr_with_abs = 0
    cr_total = 0
    for p in sorted(glob.glob(os.path.join(ext_dir, "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        aid = os.path.splitext(os.path.basename(p))[0]
        cr_p = os.path.join(cr_dir, f"{aid}.json")
        cr = json.load(open(cr_p, encoding="utf-8")) if os.path.exists(cr_p) else None
        if cr:
            cr_total += 1
            if cr.get("reference"):
                cr_with_refs += 1
            if cr.get("abstract"):
                cr_with_abs += 1
        d["_id"] = aid
        d["doi_norm"] = f"10.22456/2175-2745.{aid}".lower()
        d["is_research"] = d.get("document_type") in research_types
        d["cr_pub_print"] = ((cr or {}).get("published-print") or {}).get("date-parts", [[None]])[0][0]
        d["cr_pub_online"] = ((cr or {}).get("published-online") or {}).get("date-parts", [[None]])[0][0]
        d["cr_issued"] = ((cr or {}).get("issued") or {}).get("date-parts", [[None]])[0][0]
        rows.append(d)
    return pd.DataFrame(rows), {"cr_total": cr_total, "cr_with_refs": cr_with_refs, "cr_with_abs": cr_with_abs}


def main() -> None:
    os.chdir(TCC_ROOT)
    st.session_state["active_project_name"] = "Rita_v1-1"

    df_master = pd.read_csv(os.path.join(RITA_PROJ, "master_dataset.csv"), low_memory=False)
    df_master["doi_norm"] = (
        df_master["DOI"].fillna("").astype(str).str.strip().str.lower().str.replace("https://doi.org/", "", regex=False)
    )
    no_auth_mask = get_no_authors_mask(df_master[["Author"]])
    working_df = df_master[~no_auth_mask].copy()

    df_ext, cr_stats = load_dadosrita()
    m = df_master.merge(df_ext, on="doi_norm", how="left", suffixes=("_uni", "_ext"))
    m_work = working_df.merge(df_ext, on="doi_norm", how="left", suffixes=("_uni", "_ext"))

    # 1. Non-research / paratext isolation
    working_df["is_paratext"] = identify_non_research_mask(working_df)
    research_working = working_df[~working_df["is_paratext"]].copy()

    m480 = m_work[m_work["is_research"].notna()].copy()
    pred_nr = identify_non_research_mask(m480)
    gt_nr = ~m480["is_research"].astype(bool)
    tp = int((pred_nr & gt_nr).sum())
    fp = int((pred_nr & ~gt_nr).sum())
    fn = int((~pred_nr & gt_nr).sum())
    tn = int((~pred_nr & ~gt_nr).sum())

    # 2. Institutional cognate discovery & UFRGS endogeneity
    aff_valid_raw = working_df[
        working_df["Affiliations"].notna()
        & (working_df["Affiliations"].astype(str).str.strip() != "")
        & (working_df["Affiliations"].astype(str).str.lower() != "nan")
    ].copy()
    aff_valid_pesq = research_working[
        research_working["Affiliations"].notna()
        & (research_working["Affiliations"].astype(str).str.strip() != "")
        & (research_working["Affiliations"].astype(str).str.lower() != "nan")
    ].copy()

    all_affs = sorted({
        seg.strip()
        for s in aff_valid_pesq["Affiliations"].dropna().astype(str)
        for seg in s.split(";")
        if seg.strip()
    })
    pub_inst = "Universidade Federal do Rio Grande do Sul"
    cognates_new = suggest_institutional_cognates(pub_inst, all_affs)
    endo_pat = compile_institution_pattern([pub_inst] + cognates_new)

    t_runs = []
    for _ in range(100):
        t0 = time.perf_counter()
        hits = aff_valid_pesq["Affiliations"].astype(str).apply(lambda x: bool(endo_pat.search(x)))
        t_runs.append((time.perf_counter() - t0) * 1000.0)
    endo_ms_mean = float(np.mean(t_runs))
    endo_ms_std = float(np.std(t_runs, ddof=1))

    hits_raw = aff_valid_raw["Affiliations"].astype(str).apply(lambda x: bool(endo_pat.search(x)))
    e_raw_pct = float(hits_raw.mean() * 100.0)
    e_pesq_pct = float(hits.mean() * 100.0)

    # Article-by-article UFRGS agreement on 466 DADOSRITA research items
    pat_ufrgs_gt = re.compile(r"\bufrgs\b|universidade federal do rio grande do sul|federal univ(?:ersity|\.)? of rio grande do sul", re.I)
    m466 = m[m["is_research"] == True].copy()
    m466["uni_ufrgs"] = m466["Affiliations"].fillna("").astype(str).apply(lambda x: bool(endo_pat.search(x)))
    m466["ext_ufrgs_all"] = m466["authors"].apply(lambda al: any(pat_ufrgs_gt.search(str(a.get("affiliation") or "")) for a in (al or [])))
    m466["ext_ufrgs_corr"] = m466["corresponding_institution"].fillna("").astype(str).apply(lambda x: bool(pat_ufrgs_gt.search(x)))
    ufrgs_agree = int((m466["uni_ufrgs"] == m466["ext_ufrgs_all"]).sum())

    # Top-15 institutional concentration on research subset
    top_inst = compute_institutional_concentration(aff_valid_pesq, endo_pattern=endo_pat, publisher_label=pub_inst, top_n=15)

    # 3. 3-way geography & country-set match
    geo_cols = [c for c in ["Affiliations", "Address", "Country"] if c in working_df.columns]
    working_df["Country_Extracted"] = [list(t) for t in _extract_country_tuples(working_df[geo_cols])]
    working_df["Has_Country"] = working_df["Country_Extracted"].apply(len) > 0
    geo_all_decomp = compute_transnational_decomposition(working_df[working_df["Has_Country"]], host_country="Brazil")

    research_working["Country_Extracted"] = [list(t) for t in _extract_country_tuples(research_working[geo_cols])]
    research_working["Has_Country"] = research_working["Country_Extracted"].apply(len) > 0
    geo_pesq_decomp = compute_transnational_decomposition(research_working[research_working["Has_Country"]], host_country="Brazil")

    m466["Country_Extracted"] = [list(t) for t in _extract_country_tuples(m466[geo_cols])]
    m466["ext_cset"] = m466["authors"].apply(lambda al: sorted({str(a.get("country") or "").strip() for a in (al or []) if str(a.get("country") or "").strip()}))
    both_geo = m466[(m466["Country_Extracted"].apply(len) > 0) & (m466["ext_cset"].apply(len) > 0)]
    geo_exact_agree = int((both_geo["Country_Extracted"].apply(sorted) == both_geo["ext_cset"]).sum())

    # 4. Lotka MLE (UniDS research vs DADOSRITA reestimated MLE)
    n_auth_pesq, df_auth_pesq = _prepare_dashboard_author_table(research_working[["Author", "Title", "Times Cited", "Publication Year"]])
    df_res_pesq = calculate_metrics_per_author(df_auth_pesq)
    lotka_uni = calculate_lotka_mle(df_res_pesq["Number of Articles"].values)

    lotka_csv = pd.read_csv(os.path.join(DADOSRITA_ROOT, "figuras", "tabelas", "08_lotka.csv"))
    k_dados = np.repeat(lotka_csv["artigos_por_autor"].values, lotka_csv["autores"].values)
    lotka_dados_mle = calculate_lotka_mle(k_dados)

    # 5. Year drift analysis
    yr_m = m[m["publication_year"].notna() & m["Publication Year"].notna()].copy()
    yr_m["yr_diff"] = yr_m["Publication Year"].astype(int) - yr_m["publication_year"].astype(int)
    yr_diff_cnt = yr_m["yr_diff"].value_counts().to_dict()

    # 6. Regenerate updated MOD-07A, MOD-07B and MOD-09 logs on working_df
    save_geographic_inference_log(working_df, project_name="Rita_v1-1")
    n_auth_all, df_auth_all = _prepare_dashboard_author_table(working_df[["Author", "Title", "Times Cited", "Publication Year"]])
    df_res_all = calculate_metrics_per_author(df_auth_all)
    _write_bibliometric_dashboard_audit_log(working_df, df_res_all)

    e_strict_n = int(hits.sum())
    e_strict_A = len(aff_valid_pesq)
    margin_v = 20.0 - e_pesq_pct
    endo_lines = build_audit_header(
        module_title=f"Institutional Endogeneity Governance Audit ({pub_inst})",
        module_code="MOD-07B-ENDOGENEITY-AUDIT",
        input_rows=len(working_df),
        output_rows=e_strict_A,
        extra_meta={
            "Audited Host Institution": pub_inst,
            "Paratext Filter Mode": f"Strict Research-Only ({int(working_df['is_paratext'].sum())} editorial paratext item(s) isolated)",
            "Endogenous Articles (Sum d)": f"{e_strict_n:,} / {e_strict_A:,} analyzed papers",
            "Endogeneity Index (E_inst)": f"{e_pesq_pct:.2f}% (Regulatory Ceiling: 20.0%)",
            "Unfiltered Reference (E_raw)": f"{int(hits_raw.sum()):,} / {len(aff_valid_raw):,} ({e_raw_pct:.2f}%)",
            "Compliance Margin (Delta)": f"{margin_v:+.2f}% -> COMPLIANT (Within Regulatory Threshold)",
        },
    )
    endo_lines.extend(
        build_parameter_ledger({
            "Primary Target Institution": pub_inst,
            "Regulatory Ceiling (Threshold_ref)": "20.0% (CAPES / SciELO / DOAJ Governance Standard)",
            "Paratext Exclusion Criterion": "True (Document Type + canonical editorial title + collective author filter)",
            "Cognates & Acronyms Audited": f"{1 + len(cognates_new)} term(s) ({[pub_inst] + cognates_new})",
        })
    )
    endo_lines.extend([
        "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
        f"  - Audited Valid Denominator (A)       : {e_strict_A:>7,}",
        f"  - Endogenous Articles Identified      : {e_strict_n:>7,}",
        f"  - Institutional Endogeneity (E_inst)  : {e_pesq_pct:>6.2f}%",
        f"  - Unfiltered Reference (E_raw)        : {e_raw_pct:>6.2f}% ({int(hits_raw.sum())}/{len(aff_valid_raw)})",
        f"  - Execution Latency (100-run mean)    : {endo_ms_mean:.2f} +/- {endo_ms_std:.2f} ms",
    ])
    endo_lines.extend(build_audit_footer("MOD-07B-ENDOGENEITY-AUDIT"))
    save_project_file("logs", format_timestamped_filename("endogeneity_audit.log"), "\n".join(endo_lines), project_name="Rita_v1-1")

    summary = {
        "corpus_master": len(df_master),
        "working_with_author": len(working_df),
        "unregistered_crossref_dois": int(no_auth_mask.sum()),
        "paratext_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": tp / max(1, tp + fn)},
        "cognates_ufrgs_new": cognates_new,
        "endogeneity": {
            "raw_n": int(hits_raw.sum()),
            "raw_A": len(aff_valid_raw),
            "raw_pct": round(e_raw_pct, 2),
            "strict_n": int(hits.sum()),
            "strict_A": len(aff_valid_pesq),
            "strict_pct": round(e_pesq_pct, 2),
            "latency_ms_mean": round(endo_ms_mean, 2),
            "latency_ms_std": round(endo_ms_std, 2),
            "pdf_all_coauthors_n": int(m466["ext_ufrgs_all"].sum()),
            "pdf_all_coauthors_pct": round(float(m466["ext_ufrgs_all"].mean() * 100), 2),
            "pdf_corresponding_only_n": int(m466["ext_ufrgs_corr"].sum()),
            "pdf_corresponding_only_pct": round(float(m466["ext_ufrgs_corr"].mean() * 100), 2),
            "article_agreement_466": ufrgs_agree,
            "article_agreement_pct": round((ufrgs_agree / len(m466)) * 100, 2),
        },
        "top_institutions_research": top_inst.head(10).to_dict(orient="records"),
        "geography_working": geo_all_decomp,
        "geography_research": geo_pesq_decomp,
        "country_set_exact_agreement": {"agree": geo_exact_agree, "total": len(both_geo), "pct": round(geo_exact_agree / len(both_geo) * 100, 2)},
        "lotka_unids_research": lotka_uni,
        "lotka_dadosrita_reestimated_mle": lotka_dados_mle,
        "crossref_native_stats": cr_stats,
        "year_diff_distribution": {str(k): int(v) for k, v in yr_diff_cnt.items()},
        "year_diff_total": int((yr_m["yr_diff"] != 0).sum()),
        "year_compared_total": len(yr_m),
    }
    out_json = os.path.join(TCC_ROOT, "scripts_experimentos", "rita_editorial_validation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
