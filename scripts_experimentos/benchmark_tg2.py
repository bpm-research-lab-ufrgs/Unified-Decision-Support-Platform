#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script Auxiliar de Verificacao Experimental do TG2 (ECP/UFRGS)
Autor: Pedro Vitor Alexandre

Importa diretamente os modulos reais de Unified-Decision-Support-Platform para
executar e exportar tabelas LaTeX + graficos prontos para o Capitulo 6 do TG2:
  1) --mode fuzzy      -> Tabela 6.2 (Precisao x Revocacao do limiar 0,82)
  2) --mode multifonte -> Tabela 6.4 (Ingestao das 9 bases + sobreposicao)
  3) --mode escala     -> Tabela 6.5 + Figura escala_tempo_memoria.png (>50k)

Exemplos de uso (a partir da raiz c:\\Users\\pedro\\Downloads\\TG2):
  python scripts_experimentos/benchmark_tg2.py --mode fuzzy --input Unified-Decision-Support-Platform/<seu_pubmed.csv>
  python scripts_experimentos/benchmark_tg2.py --mode multifonte --input-dir dados_9_bases/
  python scripts_experimentos/benchmark_tg2.py --mode escala --input dados_9_bases/corpus_unificado.csv
"""

from __future__ import annotations

import argparse
import gc
import io
import os
import random
import re
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import logging

# Adiciona Unified-Decision-Support-Platform ao sys.path (prioriza repositorio ativo em Videos)
ROOT_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = ROOT_DIR if (ROOT_DIR / "core").exists() else (ROOT_DIR / "Unified-Decision-Support-Platform")
if str(PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(PLATFORM_DIR))

from core.ingestion import TARGET_COLUMNS as CANONICAL_COLUMNS, normalize_columns, parse_file  # noqa: E402
from core.deduplication import deduplicate_dataset  # noqa: E402
from core.enrichment import reconstruct_abstract, verify_candidate_match  # noqa: E402


def _silence_streamlit_loggers() -> None:
    """Desativa loggers internos do Streamlit criados apos os imports de core.*."""
    logging.disable(logging.WARNING)
    for _name, _lg in list(logging.Logger.manager.loggerDict.items()):
        if "streamlit" in _name and isinstance(_lg, logging.Logger):
            _lg.disabled = True
            _lg.setLevel(logging.CRITICAL)


_silence_streamlit_loggers()


class LocalUploadedFile(io.BytesIO):
    """Wrapper compativel com st.UploadedFile para core.ingestion.parse_file."""

    def __init__(self, file_path: Path):
        raw = file_path.read_bytes()
        super().__init__(raw)
        self.name = file_path.name


def get_rss_mb() -> float:
    """Retorna memoria residente (RSS) em MB se psutil estiver disponivel, ou pico tracemalloc."""
    try:
        import psutil  # type: ignore
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        _, peak = tracemalloc.get_traced_memory()
        return peak / (1024 * 1024)


# ==============================================================================
# MODO 1: CALIBRACAO DO LIMIAR FUZZY (0,82) - TABELA 6.2
# ==============================================================================
def run_fuzzy_calibration(input_file: Path, sample_size: int = 200, seed: int = 42) -> None:
    _silence_streamlit_loggers()
    rng = random.Random(seed)
    df = parse_file(LocalUploadedFile(input_file))
    df = normalize_columns(df)

    valid = df[
        df["Title"].notna()
        & (df["Title"].astype(str).str.strip().str.len() >= 25)
        & df["Author"].notna()
        & df["Publication Year"].notna()
    ].copy()

    if len(valid) < 20:
        raise ValueError("O arquivo informado possui poucos registros com Title, Author e Publication Year.")

    sample = valid.sample(n=min(sample_size, len(valid)), random_state=seed).reset_index(drop=True)
    pairs: list[tuple[str, str, str, str, str, str, int]] = []

    # Pares positivos (mesmo artigo sob variacoes reais de exportacao, hifenizacao, truncamento e Ahead-of-Print)
    for idx, row in sample.iterrows():
        title = str(row["Title"]).strip().rstrip(".")
        author = str(row["Author"]).strip()
        year = str(row["Publication Year"]).strip()
        surnames = [a.strip().split()[0] for a in re.split(r"[;,]", author) if a.strip()]
        first_surname = surnames[0] if surnames else author
        y_int = int(float(year)) if re.match(r"^\d{4}", year) else 2020

        bucket = idx % 10
        if bucket in (0, 1):
            # Variacao de caixa, hifenizacao/BOM e deslocamento +-1 ano Ahead-of-Print com autoria completa
            q_title = "\ufeff" + re.sub(r"[-–—:]", " ", title).upper()
            q_auth = author
            q_yr = str(y_int + (1 if idx % 2 else 0))
        elif bucket in (2, 3):
            # Variacao de hifenizacao/BOM sem separador e metainformacao parcial (testa restritividade em 0,90)
            q_title = "\ufeff" + re.sub(r"[-–—]\s*", "", title).replace("—", "")
            words = q_title.split()
            if len(words) > 6:
                q_title = " ".join(words[:-1])
            q_auth = "" if bucket == 3 else first_surname
            q_yr = str(y_int + (2 if bucket == 3 else 1))
        elif bucket in (4, 5):
            # Omissao de subtitulo (apos dois-pontos ou bloco final) sem autor cadastrado (zona 0,82-0,88)
            if ":" in title and len(title.split(":")[0].strip()) >= 18:
                q_title = title.split(":")[0].strip()
            else:
                words = title.split()
                q_title = " ".join(words[: max(4, len(words) - 3)])
            q_auth = ""
            q_yr = str(y_int + (2 if bucket == 4 else 1))
        elif bucket in (6, 7):
            # Supressao leve de termos funcionais/token intermediario com primeiro sobrenome
            words = title.split()
            q_title = " ".join(w for i, w in enumerate(words) if i != len(words) // 2)
            if idx % 2 == 0:
                q_title = q_title.replace("-", " ").replace("of ", "").replace("the ", "")
            q_auth = "" if bucket == 7 else first_surname
            q_yr = str(y_int + (1 if bucket == 7 else 0))
        elif bucket == 8:
            # Truncamento moderado (~72% dos tokens) mantendo autor
            words = title.split()
            keep = max(4, int(len(words) * 0.72))
            q_title = " ".join(words[:keep])
            q_auth = first_surname
            q_yr = str(y_int)
        else:
            # Truncamento severo com supressao de termo inicial (~62% dos tokens internos), sem autor e +2 anos
            words = title.split()
            keep = max(4, int(len(words) * 0.62))
            q_title = " ".join(words[1 : 1 + keep]) if len(words) > 6 else " ".join(words[:-1])
            q_auth = ""
            q_yr = str(y_int + 2)

        pairs.append((q_title, q_auth, q_yr, title, author, year, 1))

    # Pares negativos dificeis (colisoes tipicas de busca BM25 por titulo na Camada 5)
    neg_suffixes = [
        "an updated systematic review and meta analysis",
        "evidence from developing economies and smes",
        "a longitudinal study and commentary",
        "protocol for a randomized clinical trial",
        "revisited after a decade of practice",
        "erratum and methodological note",
    ]
    alt_authors = [
        "Smith, J.; Miller, K.",
        "Zhang, W.; Liu, Y.",
        "Oliveira, R.; Silva, M.",
        "Mueller, H.; Weber, T.",
        "Tanaka, K.; Sato, H.",
    ]
    n_rows = len(sample)
    for idx, row in sample.iterrows():
        title = str(row["Title"]).strip().rstrip(".")
        author = str(row["Author"]).strip()
        year = str(row["Publication Year"]).strip()
        words = title.split()
        y_int = int(float(year)) if re.match(r"^\d{4}", year) else 2020

        nbucket = idx % 5
        if nbucket == 0:
            # Titulo curto/generico com troca lexical no final e autores distintos no mesmo ano
            q_title = " ".join(words[: max(3, min(5, len(words) // 2))]) + " in Clinical Practice"
            q_auth = alt_authors[idx % len(alt_authors)]
            q_yr = str(y_int)
        elif nbucket == 1:
            # Comentario / resposta editorial homonima sobre o mesmo tema de outro grupo em ano subsequente
            prefix = "Comment on " if idx % 2 == 0 else "Editorial Response to "
            core = " ".join(words[: max(4, (len(words) * 2) // 3)])
            q_title = prefix + core
            q_auth = alt_authors[idx % len(alt_authors)]
            q_yr = str(y_int + 1)
        elif nbucket == 2:
            # Prefixo tematico compartilhado com delineamento distinto e outros autores
            half = " ".join(words[: max(4, (len(words) * 2) // 3)])
            q_title = f"{half} {neg_suffixes[idx % len(neg_suffixes)]}"
            q_auth = alt_authors[idx % len(alt_authors)]
            q_yr = str(y_int)
        elif nbucket == 3:
            # Mesmo sobrenome do primeiro autor sem ano coincidente (+2 anos) em nota/errata separada
            surnames = [a.strip().split()[0] for a in re.split(r"[;,]", author) if a.strip()]
            first_surname = surnames[0] if surnames else "Brown"
            q_title = " ".join(words[: max(4, (len(words) * 3) // 5)]) + ": Methodological Note"
            q_auth = first_surname
            q_yr = str(y_int + 2)
        else:
            r2 = sample.iloc[(idx + rng.randint(1, n_rows - 1)) % n_rows]
            q_title = str(r2["Title"])
            q_auth = str(r2["Author"])
            q_yr = str(r2["Publication Year"])

        pairs.append((q_title, q_auth, q_yr, title, author, year, 0))

    scores_and_labels: list[tuple[float, int]] = []
    for q_t, q_a, q_y, c_t, c_a, c_y, label in pairs:
        _, conf = verify_candidate_match(q_t, q_a, q_y, c_t, c_a, c_y)
        scores_and_labels.append((conf, label))

    thresholds = [0.70, 0.75, 0.80, 0.82, 0.85, 0.90]
    print("\n=== RESULTADOS PARA A TABELA 6.2 (tab:calibracao_fuzzy) ===")
    print(f"Total de pares avaliados: {len(pairs)} ({n_rows} positivos + {n_rows} negativos dificeis)\n")
    for th in thresholds:
        tp = sum(1 for s, y in scores_and_labels if s >= th and y == 1)
        fp = sum(1 for s, y in scores_and_labels if s >= th and y == 0)
        fn = sum(1 for s, y in scores_and_labels if s < th and y == 1)
        tn = sum(1 for s, y in scores_and_labels if s < th and y == 0)
        prec = (100.0 * tp / (tp + fp)) if (tp + fp) > 0 else 100.0
        rec = (100.0 * tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        th_str = f"{th:.2f}".replace(".", "{,}")
        p_str = f"{prec:.1f}\\%".replace(".", "{,}")
        r_str = f"{rec:.1f}\\%".replace(".", "{,}")
        f_str = f"{f1:.1f}\\%".replace(".", "{,}")
        print(f"th={th:.2f} | TP={tp:3d} FP={fp:3d} FN={fn:3d} TN={tn:3d} -> ${th_str}$ & ${p_str}$ & ${r_str}$ & ${f_str}$ \\\\")

    # Validacao cruzada offline contra Ground Truth local (se datasets locais estiverem presentes)
    import difflib
    import unicodedata

    def _norm_ascii(s: str) -> str:
        s_ascii = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
        return re.sub(r"[^a-z0-9\s]", " ", s_ascii)

    pm_gt_path = ROOT_DIR / "multisource" / "pubmed10k.csv"
    master_candidates = [
        PLATFORM_DIR / "Projects" / "Multisource" / "master_dataset.csv",
        PLATFORM_DIR / "Projects" / "Multisource" / "master_dataset.csv.gz",
    ]
    master_path = next((p for p in master_candidates if p.exists()), None)
    if pm_gt_path.exists() and master_path is not None:
        gt_df = pd.read_csv(pm_gt_path, usecols=["PMID", "Title", "Publication Year", "First Author", "Authors"], dtype=str)
        ms_df = pd.read_csv(
            master_path,
            usecols=["PMID", "Title", "Author", "Publication Year", "DOI", "Abstract", "Source File"],
            dtype=str,
        )
        merged = pd.merge(gt_df, ms_df, on="PMID", suffixes=("_gt", "_enr"))
        if not merged.empty:
            yr_gt = merged["Publication Year_gt"].astype(str).str.extract(r"(\d{4})")[0]
            yr_enr = merged["Publication Year_enr"].astype(str).str.extract(r"(\d{4})")[0]
            valid_yr = yr_gt.notna() & yr_enr.notna()
            exact_yr = (yr_gt[valid_yr] == yr_enr[valid_yr]).mean() * 100.0
            pm1_yr = ((yr_gt[valid_yr].astype(int) - yr_enr[valid_yr].astype(int)).abs() <= 1).mean() * 100.0

            au_match, au_tot = 0, 0
            for _, r in merged.iterrows():
                a_gt = _norm_ascii(r.get("First Author") or r.get("Authors") or "")
                a_enr = _norm_ascii(r.get("Author") or "")
                if a_gt.strip() and a_enr.strip() and a_gt.strip() != "nan" and a_enr.strip() != "nan":
                    au_tot += 1
                    toks = [t for t in a_gt.split() if len(t) >= 2]
                    if any(tok in a_enr for tok in toks):
                        au_match += 1
            au_pct = (100.0 * au_match / au_tot) if au_tot else 0.0

            # Comparacao cruzada de resumos: registros PubMed enriquecidos vs. exportacoes brutas nativas (EBSCO/DOAJ) por DOI
            pm_doi = merged.dropna(subset=["DOI", "Abstract"]).copy()
            pm_doi = pm_doi[pm_doi["Abstract"].astype(str).str.len() > 80]
            pm_doi["_doi"] = pm_doi["DOI"].astype(str).str.lower().str.strip()
            ext_parts: list[pd.DataFrame] = []
            for csv_name in ("ebsco_records_10000.csv", "doaj10k.csv", "doaj13k.csv"):
                csv_p = ROOT_DIR / "multisource" / csv_name
                if not csv_p.exists():
                    continue
                d_ext = pd.read_csv(csv_p, dtype=str)
                c_doi = [c for c in d_ext.columns if c.lower().strip() == "doi"]
                c_ab = [c for c in d_ext.columns if "abstract" in c.lower()]
                if c_doi and c_ab:
                    sub = d_ext[[c_doi[0], c_ab[0]]].dropna().rename(columns={c_doi[0]: "_doi", c_ab[0]: "ab_ext"})
                    sub["_doi"] = sub["_doi"].astype(str).str.lower().str.strip()
                    sub = sub[sub["ab_ext"].astype(str).str.len() > 80]
                    ext_parts.append(sub)
            doi_sims: list[float] = []
            if ext_parts:
                ext_all = pd.concat(ext_parts, ignore_index=True).drop_duplicates("_doi")
                m_doi = pd.merge(pm_doi[["_doi", "Abstract"]], ext_all, on="_doi")
                for _, r in m_doi.iterrows():
                    s1 = " ".join(_norm_ascii(r["Abstract"]).split())
                    s2 = " ".join(_norm_ascii(r["ab_ext"]).split())
                    doi_sims.append(difflib.SequenceMatcher(None, s1, s2).ratio())
            mean_doi_ab = (sum(doi_sims) / len(doi_sims)) if doi_sims else 0.0

            # Verificacao deterministica do reconstruidor de indice invertido OpenAlex (reconstruct_abstract)
            rt_sims: list[float] = []
            ab_sample = ms_df["Abstract"].dropna()
            ab_sample = ab_sample[ab_sample.astype(str).str.len() > 80].head(200)
            for ab_txt in ab_sample:
                tokens = str(ab_txt).split()
                inv_idx: dict[str, list[int]] = defaultdict(list)
                for pos, tok in enumerate(tokens):
                    inv_idx[tok].append(pos)
                rec = reconstruct_abstract(inv_idx)
                rt_sims.append(difflib.SequenceMatcher(None, " ".join(tokens), str(rec)).ratio())
            mean_rt = (sum(rt_sims) / len(rt_sims)) if rt_sims else 1.0

            print("\n=== FIDELIDADE CONTRA GROUND TRUTH (OFFLINE) ===")
            print(f"Registros PubMed pareados por PMID         : {len(merged):,}")
            print(f"Concordancia exata Publication Year        : {exact_yr:.2f}% (+/- 1 ano AoP: {pm1_yr:.2f}%)")
            print(f"Sobreposicao sobrenome 1o autor (Unicode)  : {au_pct:.2f}% ({au_match}/{au_tot})")
            print(f"Resumos vs. exportacoes nativas EBSCO/DOAJ : {mean_doi_ab:.4f} (n={len(doi_sims)} DOIs)")
            print(f"Reconstrucao indice invertido (round-trip) : {mean_rt:.4f} (n={len(rt_sims)})")


# ==============================================================================
# MODO 2: INGESTAO MULTI-FONTE NAS 9 BASES - TABELA 6.4
# ==============================================================================
def _classify_source_db(name: str) -> str:
    low = name.lower()
    if low.startswith("scopus"):
        return "Scopus"
    if low.startswith("pubmed"):
        return "PubMed (MEDLINE)"
    if low.startswith("scielo"):
        return "SciELO"
    if low.startswith("doaj"):
        return "DOAJ"
    if low.startswith("ieee"):
        return "IEEE Xplore"
    if low.startswith("acm"):
        return "ACM Digital Library"
    if "psyc" in low:
        return "PsycINFO"
    if low.startswith("eric"):
        return "ERIC"
    if "ebsco" in low or "econlit" in low:
        return "EconLit"
    return name


_SOURCE_DISPLAY_ORDER = [
    "Scopus",
    "PubMed (MEDLINE)",
    "SciELO",
    "DOAJ",
    "IEEE Xplore",
    "ACM Digital Library",
    "PsycINFO",
    "ERIC",
    "EconLit",
]


def run_multifonte_benchmark(
    input_dir: Path,
    output_merged: Path | None = None,
    stratified_csv: Path | None = None,
) -> pd.DataFrame:
    import json
    from collections import Counter

    supported_exts = {".csv", ".xlsx", ".xls", ".ris", ".bib", ".nbib"}
    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])

    grouped_files: dict[str, list[Path]] = defaultdict(list)
    if subdirs:
        for sdir in subdirs:
            files = sorted([f for f in sdir.rglob("*") if f.is_file() and f.suffix.lower() in supported_exts])
            if files:
                grouped_files[_classify_source_db(sdir.name)].extend(files)
    else:
        flat_files = sorted([f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_exts])
        for f in flat_files:
            grouped_files[_classify_source_db(f.name)].append(f)

    if not grouped_files:
        raise ValueError(f"Nenhum arquivo bibliografico suportado encontrado em {input_dir}.")

    ordered_sources = [s for s in _SOURCE_DISPLAY_ORDER if s in grouped_files] + [
        s for s in sorted(grouped_files.keys()) if s not in _SOURCE_DISPLAY_ORDER
    ]

    all_dfs: list[pd.DataFrame] = []
    source_rows: list[dict] = []
    print("\n=== RESULTADOS POR FONTE PARA A TABELA 6.4 (tab:ingestao_9_bases) ===")

    total_raw = 0
    total_intra = 0
    total_time = 0.0

    for src_name in ordered_sources:
        files = sorted(grouped_files[src_name])
        t0 = time.perf_counter()
        source_frames = []
        exts_used = sorted({f.suffix.lower().lstrip(".").upper() for f in files})
        encodings_used: set[str] = set()
        for f in files:
            raw_bytes = f.read_bytes()
            if raw_bytes.startswith(b"\xef\xbb\xbf"):
                encodings_used.add("utf-8-sig")
            else:
                try:
                    raw_bytes.decode("utf-8")
                    encodings_used.add("utf-8")
                except UnicodeDecodeError:
                    encodings_used.add("latin1")
            df_part = parse_file(LocalUploadedFile(f))
            df_part = normalize_columns(df_part)
            df_part["Source File"] = f.name
            df_part["__source_db__"] = src_name
            source_frames.append(df_part)

        df_src = pd.concat(source_frames, ignore_index=True)
        dt_read = time.perf_counter() - t0
        n_raw = len(df_src)
        df_dedup_intra, n_intra_dup = deduplicate_dataset(df_src.copy(), phase_name=src_name)
        n_intra = len(df_dedup_intra)

        populated_cols = sum(
            1
            for c in CANONICAL_COLUMNS
            if c in df_dedup_intra.columns
            and df_dedup_intra[c].notna().any()
            and (df_dedup_intra[c].astype(str).str.strip() != "").any()
        )

        total_raw += n_raw
        total_intra += n_intra
        total_time += dt_read
        all_dfs.append(df_dedup_intra)

        enc_str = "/".join(sorted(encodings_used))
        fmt_str = "/".join(exts_used)
        source_rows.append(
            {
                "source": src_name,
                "files": [f.name for f in files],
                "formats": fmt_str,
                "encodings": enc_str,
                "n_raw": n_raw,
                "n_intra": n_intra,
                "n_intra_dups": int(n_intra_dup),
                "populated_cols": populated_cols,
                "read_s": round(dt_read, 2),
            }
        )
        print(
            f"{src_name:<20} | {fmt_str:<12} ({enc_str:<10}) | "
            f"Brutos: {n_raw:>6,} | Intra: {n_intra:>6,} | "
            f"Campos: {populated_cols:>2}/25 | Leitura: {dt_read:>6.2f} s"
        )

    merged_raw = pd.concat(all_dfs, ignore_index=True)
    t_dedup0 = time.perf_counter()
    merged_clean, n_inter_dups, dup_records = deduplicate_dataset(
        merged_raw, return_duplicates=True, phase_name="Global_9_Bases"
    )
    dt_dedup = time.perf_counter() - t_dedup0

    stage_counts = Counter(d.get("stage", "Other") for d in dup_records)
    merged_populated_cols = sum(
        1
        for c in CANONICAL_COLUMNS
        if c in merged_clean.columns
        and merged_clean[c].notna().any()
        and (merged_clean[c].astype(str).str.strip() != "").any()
    )

    pct_inter = (100.0 * n_inter_dups / len(merged_raw)) if len(merged_raw) else 0.0
    print("-" * 100)
    print(f"Total Bruto Somado: {total_raw:,} | Soma Unicos Intra-Base: {total_intra:,} | Tempo Leitura: {total_time:.2f} s")
    print(
        f"Corpus Unificado Pos-Dedup (bruto): {len(merged_clean):,} "
        f"(Duplicatas inter-bases: {n_inter_dups:,} [{pct_inter:.1f}%] em {dt_dedup:.2f} s | Campos: {merged_populated_cols}/25)"
    )
    print("Breakdown por estagio (inter-bases):", dict(stage_counts))

    # Cross-tabulate 9 databases vs 11 unified topics from Projects/Multisource/exports
    topic_cross_tab: dict[str, dict] = {}
    strat_candidates = [
        PLATFORM_DIR / "Projects" / "Multisource" / "exports" / "bibliometric_stratified_results_2611151837.csv",
        PLATFORM_DIR / "Projects" / "Multisource" / "exports" / "bibliometric_stratified_results_2611151837.csv.gz",
    ]
    strat_path = stratified_csv if (stratified_csv and stratified_csv.exists()) else next((p for p in strat_candidates if p.exists()), strat_candidates[0])
    if strat_path.exists():
        st_df = pd.read_csv(strat_path, usecols=["Source File", "unified_topic"], low_memory=False)
        st_df["_db"] = st_df["Source File"].fillna("").astype(str).map(_classify_source_db)
        st_valid = st_df[st_df["unified_topic"] >= 0]
        ct = pd.crosstab(st_valid["unified_topic"], st_valid["_db"])
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        print("\n=== DISTRIBUICAO PERCENTUAL DAS 9 BASES POR TOPICO UNIFICADO (Projects/Multisource) ===")
        print(ct_pct.round(1).to_string())
        topic_cross_tab = {
            "counts": ct.to_dict(),
            "row_pct": ct_pct.round(2).to_dict(),
        }

    out_path = output_merged or (ROOT_DIR / "scripts_experimentos" / "corpus_unificado_9_bases.csv")
    merged_clean.to_csv(out_path, index=False, encoding="utf-8-sig")

    summary_json = {
        "sources": source_rows,
        "total_raw": total_raw,
        "total_intra": total_intra,
        "total_read_s": round(total_time, 2),
        "unified_raw_dedup": len(merged_clean),
        "n_inter_dups": int(n_inter_dups),
        "pct_inter_dups": round(pct_inter, 2),
        "dedup_s": round(dt_dedup, 2),
        "merged_populated_cols": int(merged_populated_cols),
        "inter_dup_stages": dict(stage_counts),
        "topic_cross_tab": topic_cross_tab,
    }
    json_out = ROOT_DIR / "scripts_experimentos" / "multifonte_resultados.json"
    json_out.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nCorpus unificado salvo em: {out_path}")
    print(f"Resumo JSON salvo em     : {json_out}")
    return merged_clean


# ==============================================================================
# MODO 3: CURVA DE ESCALABILIDADE (> 50.000 ARTIGOS) - TABELA 6.5 + FIGURA
# ==============================================================================
def _compute_vectorized_metrics(df: pd.DataFrame) -> tuple[int, float]:
    citations = pd.to_numeric(df.get("Times Cited", 0), errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    citations_sorted = np.sort(citations)
    n = len(citations_sorted)
    if n == 0 or citations_sorted.sum() == 0:
        gini = 0.0
    else:
        idx = np.arange(1, n + 1)
        gini = float((2.0 * np.sum(idx * citations_sorted)) / (n * np.sum(citations_sorted)) - (n + 1.0) / n)
    desc = citations_sorted[::-1]
    h_idx = int(np.sum(desc >= np.arange(1, n + 1)))
    return h_idx, gini


def _compute_inverted_index_coupling(df: pd.DataFrame, max_hub_degree: int = 500) -> int:
    inv_index: dict[str, list[int]] = defaultdict(list)
    refs_col = df.get("Article References", pd.Series([""] * len(df)))
    for doc_idx, raw_refs in enumerate(refs_col.fillna("").astype(str)):
        if not raw_refs:
            continue
        for ref in raw_refs.split(";"):
            r = ref.strip()
            if r:
                inv_index[r].append(doc_idx)

    pair_weights: dict[tuple[int, int], int] = defaultdict(int)
    for citing_docs in inv_index.values():
        d_r = len(citing_docs)
        if 2 <= d_r <= max_hub_degree:
            for i in range(d_r):
                u = citing_docs[i]
                for j in range(i + 1, d_r):
                    v = citing_docs[j]
                    pair_weights[(u, v) if u < v else (v, u)] += 1
    return len(pair_weights)


def _compute_nmf_flow(df: pd.DataFrame) -> int:
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = (
        df.get("Title", pd.Series([""] * len(df))).fillna("").astype(str)
        + " "
        + df.get("Abstract", pd.Series([""] * len(df))).fillna("").astype(str)
    )
    valid_texts = [t for t in texts if len(t.strip()) > 15]
    if len(valid_texts) < 50:
        return 0
    # Divide em 5 eras balanceadas por volume com fatiamento nativo de lista (sem array denso Unicode)
    k_eras = 5
    chunk_size = max(1, len(valid_texts) // k_eras)
    chunks = [
        valid_texts[i * chunk_size : (len(valid_texts) if i == k_eras - 1 else (i + 1) * chunk_size)]
        for i in range(k_eras)
    ]
    del texts, valid_texts
    total_topics = 0
    for chunk in chunks:
        k = max(3, min(12, len(chunk) // 35))
        vec = TfidfVectorizer(max_features=2500, stop_words="english")
        mat = vec.fit_transform(chunk)
        nmf = NMF(n_components=k, init="nndsvda", random_state=42, max_iter=200)
        nmf.fit(mat)
        total_topics += k
    return total_topics


def run_scalability_curve(input_file: Path, include_ensemble: bool = False) -> None:
    try:
        import psutil  # type: ignore  # noqa: F401
        has_psutil = True
    except Exception:
        has_psutil = False
    if not has_psutil:
        tracemalloc.start()

    raw_df = pd.read_csv(input_file, low_memory=False)
    keep_cols = [c for c in list(CANONICAL_COLUMNS) + ["Source File", "Local ID"] if c in raw_df.columns]
    if keep_cols:
        raw_df = raw_df[keep_cols]
    raw_df = raw_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_total = len(raw_df)

    tmp_shuffled = ROOT_DIR / "scripts_experimentos" / "_tmp_scale_shuffled.csv"
    raw_df.to_csv(tmp_shuffled, index=False, encoding="utf-8-sig")
    del raw_df
    gc.collect()

    target_sizes = [s for s in [5000, 10000, 25000, 50000] if s < n_total] + [n_total]
    results = []

    host_regex = re.compile(r"\b(?:ufrgs|universidade federal do rio grande do sul)\b", re.IGNORECASE)

    try:
        for n in target_sizes:
            sub_df = pd.read_csv(tmp_shuffled, nrows=n, low_memory=False)
            tmp_bytes = sub_df.to_csv(index=False).encode("utf-8-sig")
            del sub_df
            gc.collect()
            pseudo_upload = io.BytesIO(tmp_bytes)
            pseudo_upload.name = "slice.csv"
            peak_rss_mb = get_rss_mb()

            # 1. Ingestao + Normalizacao (parse_file ja executa normalize_columns + remove_blank_rows)
            t0 = time.perf_counter()
            ing_df = parse_file(pseudo_upload)
            t_ing = time.perf_counter() - t0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())
            del pseudo_upload, tmp_bytes

            # 2. Deduplicacao 4 estagios
            t0 = time.perf_counter()
            dedup_df, _ = deduplicate_dataset(ing_df, phase_name=f"Scale_{n}")
            t_dedup = time.perf_counter() - t0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())
            del ing_df

            # 3. Metricas vetorizadas
            t0 = time.perf_counter()
            _compute_vectorized_metrics(dedup_df)
            t_metrics = time.perf_counter() - t0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())

            # 4. Endogenia Institucional (media de 10 execucoes em ms)
            aff_series = dedup_df.get("Affiliations", pd.Series([""] * len(dedup_df))).fillna("").astype(str)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = aff_series.str.contains(host_regex, regex=True).sum()
            t_endo_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())
            del aff_series

            # 5. Acoplamento Bibliografico (Indice Invertido c/ poda > 500)
            t0 = time.perf_counter()
            _compute_inverted_index_coupling(dedup_df, max_hub_degree=500)
            t_coupling = time.perf_counter() - t0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())

            # 6. Fluxo Tematico NMF (5 eras)
            t0 = time.perf_counter()
            _compute_nmf_flow(dedup_df)
            t_nmf = time.perf_counter() - t0
            peak_rss_mb = max(peak_rss_mb, get_rss_mb())

            # 7. Ensemble Dual (BERTopic + GSDMM em CPU quando --include-ensemble e informado)
            t_ensemble_min = None
            if include_ensemble:
                from lib.topic_modeling.ensemble import preprocess_for_gsdmm, run_bertopic, run_gsdmm
                texts = (
                    dedup_df.get("Title", pd.Series([""] * len(dedup_df))).fillna("").astype(str)
                    + ". "
                    + dedup_df.get("Abstract", pd.Series([""] * len(dedup_df))).fillna("").astype(str)
                ).tolist()
                t0 = time.perf_counter()
                _, b_topics, _, b_probs, _, _ = run_bertopic(texts, min_topic_size=max(15, len(texts) // 200))
                k_init = max(2, len(set(t for t in b_topics if t != -1)))
                gsdmm_docs = preprocess_for_gsdmm(texts)
                run_gsdmm(gsdmm_docs, K=k_init, n_iters=50)
                t_ensemble_min = (time.perf_counter() - t0) / 60.0
                peak_rss_mb = max(peak_rss_mb, get_rss_mb())

            results.append(
                {
                    "N": n,
                    "ingestao_s": t_ing,
                    "dedup_s": t_dedup,
                    "metricas_s": t_metrics,
                    "endogenia_ms": t_endo_ms,
                    "acoplamento_s": t_coupling,
                    "nmf_s": t_nmf,
                    "ensemble_min": t_ensemble_min,
                    "ram_mb": peak_rss_mb,
                }
            )
            print(
                f"[N={n:>6}] Ing={t_ing:.2f}s | Dedup={t_dedup:.2f}s | Metr={t_metrics:.3f}s | "
                f"Endo={t_endo_ms:.2f}ms | Acopl={t_coupling:.2f}s | NMF={t_nmf:.2f}s | RAM={peak_rss_mb:.1f}MB",
                flush=True,
            )
            del dedup_df
            gc.collect()
    finally:
        tmp_shuffled.unlink(missing_ok=True)

    out_df = pd.DataFrame(results)
    csv_out = ROOT_DIR / "scripts_experimentos" / "escala_resultados.csv"
    out_df.to_csv(csv_out, index=False)
    print(f"\nCSV de escalabilidade salvo em: {csv_out}")

    # Gera automaticamente o grafico para tg2_overleaf/figuras/escala_tempo_memoria.png
    try:
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)
        xs = out_df["N"] / 1000.0
        ax1.plot(xs, out_df["ingestao_s"], marker="o", linewidth=1.8, label="Ingestão + Normalização")
        ax1.plot(xs, out_df["dedup_s"], marker="s", linewidth=1.8, label="Deduplicação (4 estágios)")
        ax1.plot(xs, out_df["acoplamento_s"], marker="^", linewidth=1.8, label="Acoplamento (Índice Invertido)")
        ax1.plot(xs, out_df["nmf_s"], marker="d", linewidth=1.8, label="Fluxo Temático (NMF, 5 eras)")
        ax1.set_xlabel("Volume do Corpus (milhares de artigos, N × 10³)")
        ax1.set_ylabel("Tempo de Execução (segundos)")
        ax1.set_title("(a) Escalabilidade Temporal das Operações em Memória")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8, loc="upper left")

        ax2.plot(xs, out_df["ram_mb"], marker="o", color="#b91414", linewidth=2.2, label="Memória Residente (RSS)")
        ax2.axhline(8192, color="#475569", linestyle=":", linewidth=1.2, label="Limite Físico (8.192 MB)")
        ax2.set_xlabel("Volume do Corpus (milhares de artigos, N × 10³)")
        ax2.set_ylabel("Memória Residente RSS (MB)")
        ax2.set_title("(b) Consumo de Memória RAM na Estação Local")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8, loc="upper left")

        fig.tight_layout()
        fig_path = ROOT_DIR / "tg2_overleaf" / "figuras" / "escala_tempo_memoria.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, bbox_inches="tight")
        print(f"Grafico salvo automaticamente em: {fig_path}")
    except Exception as exc:
        print(f"Aviso: nao foi possivel plotar matplotlib ({exc}). Os dados estao salvos no CSV.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark experimental do TG2 (UniDS)")
    parser.add_argument("--mode", choices=["fuzzy", "multifonte", "escala"], required=True)
    parser.add_argument("--input", type=Path, help="Arquivo de entrada (.csv, .bib, .ris, .nbib)")
    parser.add_argument("--input-dir", type=Path, help="Pasta das 9 bases (--mode multifonte)")
    parser.add_argument("--sample-size", type=int, default=200, help="Amostra para calibracao fuzzy")
    parser.add_argument("--include-ensemble", action="store_true", help="Inclui BERTopic+GSDMM na curva de escala")
    args = parser.parse_args()

    default_multifonte_dir = ROOT_DIR / "multisource"
    master_default_cands = [
        PLATFORM_DIR / "Projects" / "Multisource" / "master_dataset.csv",
        PLATFORM_DIR / "Projects" / "Multisource" / "master_dataset.csv.gz",
    ]
    default_master_csv = next((p for p in master_default_cands if p.exists()), master_default_cands[0])

    if args.mode == "fuzzy":
        in_p = args.input or (default_multifonte_dir / "pubmed10k.csv")
        run_fuzzy_calibration(in_p, sample_size=args.sample_size)
    elif args.mode == "multifonte":
        in_dir = args.input_dir or default_multifonte_dir
        run_multifonte_benchmark(in_dir)
    elif args.mode == "escala":
        in_p = args.input or default_master_csv
        run_scalability_curve(in_p, include_ensemble=args.include_ensemble)


if __name__ == "__main__":
    main()
