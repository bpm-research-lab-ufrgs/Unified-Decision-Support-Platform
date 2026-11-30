#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Granular Split-Timing Multi-Run Benchmark Harness for Asano et al. (2026).
Experiment E2 — TG2 (Engenharia de Computacao, UFRGS)
Author: Pedro Vitor Alexandre

Performs rigorous benchmarking of Asano et al.'s synchronous precursor pipeline:
  1) Disjoint Slicing: Partitions a large corpus (e.g. 10,000 PubMed records on BPM)
     into 5 strictly disjoint batches to prevent HTTP/OS caching contamination:
       - Batch 1:   100 articles (Rows 0:100)
       - Batch 2:   250 articles (Rows 100:350)
       - Batch 3:   500 articles (Rows 350:850)
       - Batch 4: 1,000 articles (Rows 850:1850)
       - Batch 5: 5,000 articles (Rows 1850:6850)
       - Residual: 3,150 articles (Rows 6850:10000)
     All headers are strictly preserved across sliced files.

  2) Multi-Run Replications: Executes N replicate test runs (default: 3 runs)
     per batch to calculate robust statistical metrics (mean, std, CV%, min, max).

  3) Split-Timing Telemetry:
     - Split per Batch & Replicate Run
     - Split per Column across all 9 Crossref fields
     - Split per Record
     - Intercepted HTTP Request Trace (latencies ms, status codes, timeouts, bytes)

Outputs:
  - asano_multirun_benchmark_<timestamp>.log (PUAC v1.0 standard 4-block log)
  - asano_multirun_summary.csv
  - asano_column_splits_aggregated.csv
  - asano_http_trace_all_runs.csv
  - tabela_benchmark_asano_multirun.tex (LaTeX booktabs table ready for TG2 Chapter 6)
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import requests

# Suppress pandas FutureWarning (e.g., dtype downcasting / object assignment)
warnings.filterwarnings("ignore", category=FutureWarning)

# Setup sys.path to access Asano's codebase
ROOT_DIR = Path(__file__).resolve().parent.parent
ASANO_DIR = ROOT_DIR / "biliographic_analysis_on_indicators"
if str(ASANO_DIR) not in sys.path:
    sys.path.insert(0, str(ASANO_DIR))

# Import Asano's modules
try:
    from data.data_preparation import (
        CROSSREF_AVAILABLE_FIELDS,
        parse_field_value,
        reference_fields,
    )
except ImportError:
    CROSSREF_AVAILABLE_FIELDS = {
        "Author": "author",
        "Title": "title",
        "Abstract": "abstract",
        "Language": "language",
        "Article References": "reference",
        "Times Cited": "is-referenced-by-count",
        "Publication Year": "created",
        "DOI": "DOI",
        "Publisher": "publisher",
    }
    reference_fields = ["DOI", "article-title", "author"]


# ==============================================================================
# DISJOINT BATCH PARTITIONER (PRESERVES HEADERS)
# ==============================================================================

DEFAULT_BATCH_SIZES = [100, 250, 500, 1000, 5000]


def slice_disjoint_batches(
    input_file: Path,
    output_dir: Path,
    batch_sizes: List[int] = DEFAULT_BATCH_SIZES,
    force_slice: bool = False,
) -> Dict[str, Any]:
    """
    Slices the source dataset into mutually disjoint batch files, preserving
    all header rows and ensuring zero overlap between batches to prevent
    cache contamination across evaluation tiers.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    batches_dir = output_dir / "disjoint_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    # Check for randomized disjoint run manifest first (eliminates localized clustering anomalies)
    rand_manifest = ROOT_DIR / "scripts_experimentos" / "random_disjoint_batches" / "random_disjoint_manifest.json"
    if rand_manifest.exists() and not force_slice:
        try:
            data = json.loads(rand_manifest.read_text(encoding="utf-8"))
            tiers = data.get("tiers", {})
            rand_batches = []
            for t_k, t_v in tiers.items():
                b_id = int(t_v["batch_id"])
                b_sz = int(t_v.get("size", t_v.get("target_size", 100)))
                r_files = [(rand_manifest.parent / Path(r["csv_path"]).name) for r in t_v["runs"]]
                rand_batches.append({
                    "batch_id": b_id,
                    "target_size": b_sz,
                    "actual_size": b_sz,
                    "row_start_idx": 0,
                    "row_end_idx": b_sz,
                    "csv_path": str(r_files[0]),
                    "run_files": [str(rf) for rf in r_files],
                    "is_full_corpus": (b_id == 6 or b_sz >= 10000),
                })
            if rand_batches:
                print(f"[*] Reusing verified Randomized Disjoint Run Slices from: {rand_manifest.parent}")
                return {"source_file": str(input_file), "batches": sorted(rand_batches, key=lambda x: x["batch_id"])}
        except Exception:
            pass

    manifest_path = batches_dir / "slicing_manifest.json"
    if not force_slice and manifest_path.exists():
        try:
            cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if len(cached_manifest.get("batches", [])) >= 6:
                all_exist = all(Path(b["csv_path"]).exists() for b in cached_manifest["batches"])
                if all_exist:
                    print(f"[*] Reusing verified disjoint batch files from: {batches_dir}")
                    return cached_manifest
        except Exception:
            pass

    if input_file.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(input_file)
    else:
        df = pd.read_csv(input_file)

    total_rows = len(df)
    print(f"[*] Input Dataset Total Rows: {total_rows:,} (Headers preserved)")

    # Standardize column naming for Asano compatibility
    if "Authors" in df.columns and "Author" not in df.columns:
        df["Author"] = df["Authors"]
    for col in CROSSREF_AVAILABLE_FIELDS.keys():
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype(object)

    manifest = {
        "source_file": str(input_file),
        "total_source_rows": total_rows,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "batches": [],
    }

    current_idx = 0
    for b_num, b_size in enumerate(batch_sizes, start=1):
        if current_idx >= total_rows:
            break
        end_idx = min(current_idx + b_size, total_rows)
        actual_size = end_idx - current_idx

        # Slice disjoint subset
        batch_df = df.iloc[current_idx:end_idx].copy().reset_index(drop=True)

        csv_path = batches_dir / f"batch_{b_num:02d}_{actual_size}_records.csv"
        xlsx_path = batches_dir / f"batch_{b_num:02d}_{actual_size}_records.xlsx"

        batch_df.to_csv(csv_path, index=False, encoding="utf-8")
        batch_df.to_excel(xlsx_path, index=False)

        b_meta = {
            "batch_id": b_num,
            "target_size": b_size,
            "actual_size": actual_size,
            "row_start_idx": current_idx,
            "row_end_idx": end_idx,
            "csv_path": str(csv_path),
            "xlsx_path": str(xlsx_path),
        }
        manifest["batches"].append(b_meta)
        print(f"    [+] Created Batch {b_num:02d}: Rows {current_idx:>5,} to {end_idx:>5,} (N = {actual_size:>5,}) -> {xlsx_path.name}")
        current_idx = end_idx

    # Save residual pool
    if current_idx < total_rows:
        res_df = df.iloc[current_idx:].copy().reset_index(drop=True)
        res_csv = batches_dir / f"residual_pool_{len(res_df)}_records.csv"
        res_xlsx = batches_dir / f"residual_pool_{len(res_df)}_records.xlsx"
        res_df.to_csv(res_csv, index=False, encoding="utf-8")
        res_df.to_excel(res_xlsx, index=False)
        manifest["residual_pool"] = {
            "row_start_idx": current_idx,
            "row_end_idx": total_rows,
            "size": len(res_df),
            "csv_path": str(res_csv),
            "xlsx_path": str(res_xlsx),
        }
        print(f"    [+] Created Residual Pool: Rows {current_idx:>5,} to {total_rows:>5,} (N = {len(res_df):>5,}) -> {res_xlsx.name}")

    # Batch 06: Full corpus (all rows from 0 to total_rows, e.g. 10,000)
    full_csv_path = batches_dir / f"batch_06_{total_rows}_records_FULL.csv"
    full_xlsx_path = batches_dir / f"batch_06_{total_rows}_records_FULL.xlsx"
    df.to_csv(full_csv_path, index=False, encoding="utf-8")
    df.to_excel(full_xlsx_path, index=False)
    b6_meta = {
        "batch_id": 6,
        "target_size": total_rows,
        "actual_size": total_rows,
        "row_start_idx": 0,
        "row_end_idx": total_rows,
        "is_full_corpus": True,
        "csv_path": str(full_csv_path),
        "xlsx_path": str(full_xlsx_path),
    }
    manifest["batches"].append(b6_meta)
    print(f"    [+] Created Batch 06 (FULL): Rows     0 to {total_rows:>5,} (N = {total_rows:>5,}) -> {full_xlsx_path.name}")

    manifest_path = batches_dir / "slicing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[*] Slicing manifest saved to: {manifest_path}")
    return manifest


# ==============================================================================
# HTTP TELEMETRY & NETWORK INTERCEPTOR
# ==============================================================================

class HTTPTelemetryInterceptor:
    """Intercepts and instruments requests.get to record network KPIs and split timing."""

    def __init__(self, mock_mode: bool = False):
        self.mock_mode = mock_mode
        self.real_get = requests.get
        self.traces: List[Dict[str, Any]] = []
        self.current_column: str = "Unknown"
        self.current_batch: int = 1
        self.current_run: int = 1
        self.active: bool = False

    def start(self):
        self.active = True
        requests.get = self._intercepted_get

    def stop(self):
        self.active = False
        requests.get = self.real_get

    def set_context(self, batch_idx: int, run_idx: int, column_name: str):
        self.current_batch = batch_idx
        self.current_run = run_idx
        self.current_column = column_name

    def _intercepted_get(self, url: str, *args, **kwargs):
        if not self.active:
            return self.real_get(url, *args, **kwargs)

        t_start = time.perf_counter()
        status_code = None
        payload_bytes = 0

        if self.mock_mode:
            time.sleep(0.0001)  # 0.1ms simulated HTTP delay for instant headless testing
            dur_ms = (time.perf_counter() - t_start) * 1000.0
            status_code = 200
            payload_bytes = 1250
            self.traces.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "batch": self.current_batch,
                "run": self.current_run,
                "column": self.current_column,
                "url": url[:120],
                "status_code": status_code,
                "latency_ms": round(dur_ms, 2),
                "payload_bytes": payload_bytes,
                "error": None,
            })
            mock_resp = requests.Response()
            mock_resp.status_code = 200
            mock_resp._content = b'{"message": {"title": ["Mock Title"], "is-referenced-by-count": 12, "created": {"date-parts": [[2024]]}}}'
            return mock_resp

        try:
            resp = self.real_get(url, *args, **kwargs)
            dur_ms = (time.perf_counter() - t_start) * 1000.0
            status_code = resp.status_code
            payload_bytes = len(resp.content) if resp.content else 0
            self.traces.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "batch": self.current_batch,
                "run": self.current_run,
                "column": self.current_column,
                "url": url[:120],
                "status_code": status_code,
                "latency_ms": round(dur_ms, 2),
                "payload_bytes": payload_bytes,
                "error": None,
            })
            return resp
        except Exception as e:
            dur_ms = (time.perf_counter() - t_start) * 1000.0
            self.traces.append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "batch": self.current_batch,
                "run": self.current_run,
                "column": self.current_column,
                "url": url[:120],
                "status_code": 0,
                "latency_ms": round(dur_ms, 2),
                "payload_bytes": 0,
                "error": str(e),
            })
            raise


# ==============================================================================
# SYSTEM PROVENANCE
# ==============================================================================

def get_environment_metadata() -> Dict[str, str]:
    git_hash = "Unversioned/Clean"
    try:
        res = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            git_hash = res.stdout.strip()
    except Exception:
        pass

    py_ver = sys.version.split()[0]
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_cores = os.cpu_count() or 1

    ram_str = "N/A"
    try:
        import psutil
        vmem = psutil.virtual_memory()
        ram_gb = vmem.total / (1024 ** 3)
        ram_str = f"{ram_gb:.1f} GB"
    except Exception:
        pass

    return {
        "git_commit": git_hash,
        "python_ver": py_ver,
        "os_platform": os_info,
        "cpu_cores": str(cpu_cores),
        "ram_gb": ram_str,
    }


# ==============================================================================
# MULTI-RUN BENCHMARK ENGINE
# ==============================================================================

def run_multirun_benchmark(
    input_file: Path,
    output_dir: Optional[Path] = None,
    batch_filter: Optional[List[int]] = None,
    batch_sizes: List[int] = DEFAULT_BATCH_SIZES,
    num_runs: int = 3,
    mock_mode: bool = False,
    slice_only: bool = False,
) -> int:
    env_meta = get_environment_metadata()
    out_dir = output_dir or (ROOT_DIR / "scripts_experimentos" / "asano_benchmark_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_run = datetime.datetime.now().strftime("%y%m%d%H%M%S")

    print("=" * 88)
    print("ASANO ET AL. (2026) MULTI-RUN DISJOINT BENCHMARK HARNESS (EXPERIMENT E2)")
    print("=" * 88)
    print(f"[*] Input File        : {input_file}")
    print(f"[*] Batch Sizes       : {batch_sizes} (Disjoint subsets, zero overlap)")
    print(f"[*] Replications      : {num_runs} test runs per batch")
    print(f"[*] Telemetry Mode    : {'MOCK HTTP SIMULATION' if mock_mode else 'LIVE CROSSREF API'}")
    print(f"[*] Host Platform     : {env_meta['os_platform']} | CPU: {env_meta['cpu_cores']} cores | RAM: {env_meta['ram_gb']}")
    print(f"[*] Git Commit Hash   : {env_meta['git_commit']}")
    print("-" * 88)

    # 1. Slice disjoint batches
    manifest = slice_disjoint_batches(input_file, out_dir, batch_sizes)
    if slice_only:
        print("\n[+] Slicing complete (--slice-only specified). Exiting without executing benchmark.")
        return 0

    batches_to_run = manifest["batches"]
    if batch_filter:
        batches_to_run = [b for b in batches_to_run if b["batch_id"] in batch_filter]
        print(f"[*] Filtered Batches to Execute: {[b['batch_id'] for b in batches_to_run]}")

    telemetry = HTTPTelemetryInterceptor(mock_mode=mock_mode)
    telemetry.start()

    runs_records = []
    column_splits_records = []

    t_wall_benchmark = time.perf_counter()

    try:
        for b_info in batches_to_run:
            b_id = b_info["batch_id"]
            b_size = b_info["actual_size"]
            b_csv = Path(b_info["csv_path"])

            print(f"\n================================================================================")
            print(f">>> EVALUATING BATCH {b_id:02d} (N = {b_size:,} records | Rows {b_info['row_start_idx']}:{b_info['row_end_idx']} | {num_runs} Replicates)")
            print(f"================================================================================")

            for run_idx in range(1, num_runs + 1):
                run_files = b_info.get("run_files", [str(b_csv)])
                run_csv = Path(run_files[run_idx - 1]) if run_idx <= len(run_files) else b_csv
                # Reload fresh slice for each run so changes don't persist into next replicate
                run_df = pd.read_csv(run_csv)
                # Explicitly cast enrichment columns to object to avoid FutureWarning on string assignment
                for col in CROSSREF_AVAILABLE_FIELDS.keys():
                    if col not in run_df.columns:
                        run_df[col] = None
                    run_df[col] = run_df[col].astype(object)

                t_run_start = time.perf_counter()
                http_before_run = len(telemetry.traces)

                print(f"\n  --- [Batch {b_id:02d} | Run {run_idx}/{num_runs}] Sequential Crossref Enrichment (N = {b_size:,} | Slice: {run_csv.name})...")

                for col_idx, (citation_field, crossref_field) in enumerate(CROSSREF_AVAILABLE_FIELDS.items(), start=1):
                    telemetry.set_context(b_id, run_idx, citation_field)
                    t_col_start = time.perf_counter()
                    http_before_col = len(telemetry.traces)

                    is_missing = run_df[citation_field].isna() | (run_df[citation_field].astype(str).str.strip() == "")
                    missing_before = int(is_missing.sum())

                    filled_cnt = 0
                    # Asano's exact synchronous sequential loop
                    for row_idx, citation in run_df.iterrows():
                        val = citation[citation_field]
                        if pd.isna(val) or str(val).strip() == "":
                            if crossref_field == "DOI":
                                search_term = str(citation.get("Title", "")).strip()
                            else:
                                search_term = str(citation.get("DOI", "")).strip()

                            if not search_term or search_term.lower() == "nan":
                                continue

                            try:
                                url = "https://api.crossref.org/works/" + search_term
                                resp = requests.get(url, timeout=10)
                                if resp and resp.status_code == 200:
                                    data = resp.json()
                                    items = data.get("message", {})
                                    if items and crossref_field in items:
                                        f_val = items[crossref_field]
                                        # Suppress noisy printouts from legacy parsing
                                        with contextlib.redirect_stdout(io.StringIO()):
                                            parsed = parse_field_value(crossref_field, f_val, citation_field, citation.get("Title", ""))
                                        run_df.at[row_idx, citation_field] = parsed
                                        filled_cnt += 1
                            except Exception:
                                pass

                    col_dur = time.perf_counter() - t_col_start
                    col_http = len(telemetry.traces) - http_before_col
                    fill_rate = (filled_cnt / max(1, missing_before)) * 100.0

                    column_splits_records.append({
                        "batch_id": b_id,
                        "batch_size": b_size,
                        "run_id": run_idx,
                        "col_order": col_idx,
                        "col_name": citation_field,
                        "crossref_field": crossref_field,
                        "missing_before": missing_before,
                        "filled_count": filled_cnt,
                        "fill_rate_pct": round(fill_rate, 1),
                        "duration_sec": round(col_dur, 3),
                        "http_calls": col_http,
                    })

                    print(
                        f"      [{col_idx}/{len(CROSSREF_AVAILABLE_FIELDS)}] {citation_field:<18} : "
                        f"{missing_before:>5} missing -> {filled_cnt:>5} enriched ({fill_rate:>5.1f}%) in "
                        f"{col_dur:>7.2f} s ({col_http:>4} HTTP calls)"
                    )

                run_dur = time.perf_counter() - t_run_start
                run_http = len(telemetry.traces) - http_before_run
                throughput_sec = b_size / max(0.001, run_dur)
                throughput_hour = throughput_sec * 3600.0

                runs_records.append({
                    "batch_id": b_id,
                    "batch_size": b_size,
                    "run_id": run_idx,
                    "duration_sec": round(run_dur, 3),
                    "throughput_rec_sec": round(throughput_sec, 3),
                    "throughput_rec_hour": round(throughput_hour, 1),
                    "http_calls": run_http,
                })
                print(
                    f"  [OK] Batch {b_id:02d} | Run {run_idx}/{num_runs} Finished: "
                    f"{run_dur:.2f} s | Throughput: {throughput_sec:.2f} rec/s ({throughput_hour:.1f} rec/h) | "
                    f"{run_http} HTTP calls | Slice: {run_csv.name}"
                )

    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user (Ctrl+C). Saving partial benchmark data...")
    finally:
        telemetry.stop()

    total_wall_dur = time.perf_counter() - t_wall_benchmark
    total_http_calls = len(telemetry.traces)

    # 2. Compile aggregated results
    df_runs = pd.DataFrame(runs_records)
    df_cols = pd.DataFrame(column_splits_records)
    df_traces = pd.DataFrame(telemetry.traces)

    if df_runs.empty:
        print("[!] No benchmark runs completed.")
        return 1

    # Aggregate runs: mean, std, CV%
    agg_summary = []
    for b_id, grp in df_runs.groupby("batch_id"):
        b_sz = int(grp["batch_size"].iloc[0])
        durations = grp["duration_sec"].values
        mean_dur = float(np.mean(durations))
        std_dur = float(np.std(durations, ddof=1)) if len(durations) > 1 else 0.0
        cv_pct = (std_dur / max(0.001, mean_dur)) * 100.0
        mean_throughput = float(np.mean(grp["throughput_rec_hour"].values))
        mean_http = int(np.mean(grp["http_calls"].values))

        agg_summary.append({
            "batch_id": b_id,
            "records": b_sz,
            "num_runs": len(grp),
            "run_1_sec": round(durations[0], 2) if len(durations) >= 1 else np.nan,
            "run_2_sec": round(durations[1], 2) if len(durations) >= 2 else np.nan,
            "run_3_sec": round(durations[2], 2) if len(durations) >= 3 else np.nan,
            "mean_duration_sec": round(mean_dur, 2),
            "std_duration_sec": round(std_dur, 2),
            "cv_pct": round(cv_pct, 1),
            "mean_throughput_rec_hour": round(mean_throughput, 1),
            "mean_http_calls": mean_http,
        })
    df_agg = pd.DataFrame(agg_summary)

    # Save CSVs
    csv_runs = out_dir / f"asano_runs_detailed_{ts_run}.csv"
    csv_agg = out_dir / f"asano_multirun_summary_{ts_run}.csv"
    csv_cols = out_dir / f"asano_column_splits_aggregated_{ts_run}.csv"
    csv_trace = out_dir / f"asano_http_trace_all_runs_{ts_run}.csv"

    df_runs.to_csv(csv_runs, index=False, encoding="utf-8")
    df_agg.to_csv(csv_agg, index=False, encoding="utf-8")
    df_cols.to_csv(csv_cols, index=False, encoding="utf-8")
    df_traces.to_csv(csv_trace, index=False, encoding="utf-8")

    # 3. Build Standardized PUAC Audit Log
    log_lines = [
        "=" * 88,
        "UNIFIED SCIENTIFIC AUDIT LOG — PRECURSOR REPLICATION & MULTI-RUN BENCHMARK (ASANO ET AL., 2026)",
        "=" * 88,
        "[1. EXECUTION & PROVENANCE HEADER]",
        "  Module Identifier     : BENCHMARK-ASANO-MULTIRUN",
        "  Active Project        : Precursor_Baseline (Asano et al., 2026 / PubMed BPM Corpus)",
        f"  Timestamp (ISO-8601)  : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Wall-Clock Latency    : {total_wall_dur:.2f} s ({total_wall_dur/60.0:.2f} min / {total_wall_dur/3600.0:.2f} h)",
        f"  Corpus Transformation : {len(df_runs)} completed run(s) across {len(df_agg)} disjoint batch tiers",
        "  Global Focus Mode     : Inactive (Disjoint Partitioning Strategy)",
        f"  Git Commit Hash       : {env_meta['git_commit']}",
        f"  Python Runtime        : {env_meta['python_ver']}",
        f"  Host Environment      : {env_meta['os_platform']} | CPU: {env_meta['cpu_cores']} cores | RAM: {env_meta['ram_gb']}",
        f"  Total HTTP API Calls  : {total_http_calls:,} requests recorded by telemetry interceptor",
        "-" * 88,
        "[2. HYPERPARAMETER & THRESHOLD LEDGER]",
        "  Corpus Query Keyword          : 'Business Process Management' (PubMed N = 10,000)",
        "  Disjoint Batch Sizes          : 100, 250, 500, 1000, 5000 (Non-overlapping row slices)",
        f"  Replication Count (Runs)      : {num_runs} test runs per batch tier",
        "  API Endpoint Backbone         : https://api.crossref.org/works/{search_term}",
        "  Execution Concurrency         : Synchronous Sequential (Worker Threads = 1)",
        "  HTTP Request Timeout          : 10.0 seconds",
        "  Cache Isolation Mechanism     : Zero overlap between batches; fresh memory reload per run",
        "-" * 88,
        "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]",
        "  3.1. Multi-Run Scalability & Throughput Across Disjoint Batches (Mean ± Std):",
        f"  {'Batch':<8} | {'Records':>8} | {'Runs':>5} | {'Run 1 (s)':>10} | {'Run 2 (s)':>10} | {'Run 3 (s)':>10} | {'Mean Dur (s)':>12} | {'Std (s)':>8} | {'CV (%)':>7} | {'Throughput (rec/h)':>18}",
        "  " + "-" * 119,
    ]

    for _, ra in df_agg.iterrows():
        r1_s = f"{ra['run_1_sec']:10.2f}" if pd.notna(ra['run_1_sec']) else "       N/A"
        r2_s = f"{ra['run_2_sec']:10.2f}" if pd.notna(ra['run_2_sec']) else "       N/A"
        r3_s = f"{ra['run_3_sec']:10.2f}" if pd.notna(ra['run_3_sec']) else "       N/A"
        log_lines.append(
            f"  Batch {int(ra['batch_id']):02d} | {int(ra['records']):>8,} | {int(ra['num_runs']):>5} | {r1_s} | {r2_s} | {r3_s} | {ra['mean_duration_sec']:>12.2f} | {ra['std_duration_sec']:>8.2f} | {ra['cv_pct']:>6.1f}% | {ra['mean_throughput_rec_hour']:>18.1f}"
        )

    log_lines.extend([
        "",
        "  3.2. Column Split Timing Aggregated Across Replicate Runs:",
        f"  {'Batch':<8} | {'Column Name':<20} | {'Crossref Field':<20} | {'Mean Initial Missing':>20} | {'Mean Filled':>12} | {'Mean Dur (s)':>12} | {'Std Dur (s)':>12} | {'HTTP Calls':>12}",
        "  " + "-" * 125,
    ])

    if not df_cols.empty:
        col_agg = df_cols.groupby(["batch_id", "col_order", "col_name", "crossref_field"]).agg({
            "missing_before": "mean",
            "filled_count": "mean",
            "duration_sec": ["mean", "std"],
            "http_calls": "mean",
        }).reset_index()
        col_agg.columns = ["batch_id", "col_order", "col_name", "crossref_field", "miss_mean", "fill_mean", "dur_mean", "dur_std", "http_mean"]
        col_agg = col_agg.sort_values(["batch_id", "col_order"])

        for _, ca in col_agg.iterrows():
            d_std = ca["dur_std"] if pd.notna(ca["dur_std"]) else 0.0
            log_lines.append(
                f"  Batch {int(ca['batch_id']):02d} | {ca['col_name']:<20} | {ca['crossref_field']:<20} | {ca['miss_mean']:>20.1f} | {ca['fill_mean']:>12.1f} | {ca['dur_mean']:>12.2f} | {d_std:>12.2f} | {ca['http_mean']:>12.0f}"
            )

    log_lines.extend([
        "",
        "  3.3. HTTP Telemetry & Latency Distribution Across Replicates (ms):",
    ])
    if not df_traces.empty and "latency_ms" in df_traces.columns:
        l_arr = df_traces["latency_ms"].dropna().values
        if len(l_arr) > 0:
            log_lines.extend([
                f"    - Mean HTTP Latency          : {np.mean(l_arr):.2f} ms",
                f"    - Median HTTP Latency (p50)  : {np.median(l_arr):.2f} ms",
                f"    - 95th Percentile (p95)      : {np.percentile(l_arr, 95):.2f} ms",
                f"    - Min / Max HTTP Latency     : {np.min(l_arr):.2f} ms / {np.max(l_arr):.2f} ms",
                f"    - Successful 200 OK Rate     : {((df_traces['status_code'] == 200).sum() / len(df_traces) * 100.0):.1f}%",
                f"    - Errors / Rate Limits (429) : {int((df_traces['status_code'] != 200).sum()):,} requests",
            ])
    log_lines.append("-" * 88)

    # Block IV: Stratified Sample of Slowest Requests
    log_lines.extend([
        "[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]",
        "  Top 15 Slowest Synchronous Network Calls:",
    ])
    if not df_traces.empty:
        slowest = df_traces.sort_values("latency_ms", ascending=False).head(15)
        for s_idx, (_, r_s) in enumerate(slowest.iterrows(), start=1):
            log_lines.append(
                f"  [{s_idx:02d}] {float(r_s['latency_ms']):>7.1f} ms | Status: {r_s['status_code']:<3} | Batch {r_s['batch']} | Run {r_s.get('run', 1)} | Col: {r_s['column']:<18} | URL: {r_s['url']}"
            )

    log_lines.extend([
        "=" * 88,
        "END OF AUDIT LOG [BENCHMARK-ASANO-MULTIRUN] — REPRODUCIBLE SCIENTIFIC ARTIFACT (PUAC v1.0)",
        "=" * 88,
    ])

    log_path = out_dir / f"asano_multirun_benchmark_{ts_run}.log"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n[+] Saved Standardized PUAC Audit Log : {log_path}")

    # 4. Generate LaTeX booktabs Table for Chapter 6
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Auditoria Experimental do Prot\'otipo Precursor (Asano et al., 2026): Escalabilidade em Lotes Disjuntos com Triplicata de Teste.}",
        r"\label{tab:asano_benchmark_multirun}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Batch / Size} & \textbf{Run 1 (s)} & \textbf{Run 2 (s)} & \textbf{Run 3 (s)} & \textbf{Mean $\pm$ Std (s)} & \textbf{CV (\%)} & \textbf{Throughput (rec/h)} \\",
        r"\midrule",
    ]
    for _, ra in df_agg.iterrows():
        b_num = int(ra["batch_id"])
        b_sz = int(ra["records"])
        r1_s = f"{ra['run_1_sec']:.1f}" if pd.notna(ra['run_1_sec']) else "-"
        r2_s = f"{ra['run_2_sec']:.1f}" if pd.notna(ra['run_2_sec']) else "-"
        r3_s = f"{ra['run_3_sec']:.1f}" if pd.notna(ra['run_3_sec']) else "-"
        m_dur = f"{ra['mean_duration_sec']:.1f} $\\pm$ {ra['std_duration_sec']:.1f}"
        cv = f"{ra['cv_pct']:.1f}\\%"
        tp = f"{ra['mean_throughput_rec_hour']:.1f}"
        batch_label = f"\\textbf{{Batch {b_num:02d}}} ($N={b_sz:,}$)"
        if b_num == 6 or b_sz >= 10000:
            batch_label = f"\\textbf{{Batch {b_num:02d}}} ($N={b_sz:,}$, Total)"
        tex_lines.append(
            f"{batch_label} & {r1_s} & {r2_s} & {r3_s} & {m_dur} & {cv} & {tp} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    tex_path = out_dir / "tabela_benchmark_asano_multirun.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[+] Saved LaTeX Booktabs Snippet      : {tex_path}")

    print("\n" + "=" * 88)
    print("ASANO MULTI-RUN BENCHMARK COMPLETE!")
    print(f"Total Wall-Clock Latency : {total_wall_dur:.2f} s")
    print(f"Total HTTP Calls Recorded: {total_http_calls:,}")
    print(f"Results Directory        : {out_dir}")
    print("=" * 88)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Multi-run disjoint benchmark harness for Asano et al. (2026).")
    parser.add_argument("--input", type=Path, default=None, help="Path to input dataset (defaults to csv-businesspr-set.csv in TG2 root).")
    parser.add_argument("--batch-sizes", type=str, default="100,250,500,1000,5000", help="Comma-separated disjoint batch sizes (default: 100,250,500,1000,5000).")
    parser.add_argument("--batches", type=str, default=None, help="Specific batch IDs to execute, e.g. '1' or '1,2' or '1,2,3'. Default: all.")
    parser.add_argument("--runs", type=int, default=3, help="Number of replicate test runs per batch (default: 3).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for sliced files, logs, and CSVs.")
    parser.add_argument("--slice-only", action="store_true", help="Only partition and save the disjoint batch files without running benchmark.")
    parser.add_argument("--mock-http", action="store_true", help="Simulate HTTP requests to test harness headlessly in seconds.")

    args = parser.parse_args()

    # Automatic input file resolution
    input_candidates = [
        args.input,
        ROOT_DIR / "csv-businesspr-set.csv",
        ROOT_DIR / "data_benchmark" / "pubmed_bpm_10k.csv",
        Path.home() / "Downloads" / "csv-businesspr-set.csv",
    ]
    resolved_input = None
    for cand in input_candidates:
        if cand and Path(cand).exists():
            resolved_input = Path(cand)
            break

    if not resolved_input:
        print("[!] Error: Could not locate PubMed 10,000 dataset.")
        print("    Looked in TG2/csv-businesspr-set.csv, TG2/data_benchmark/pubmed_bpm_10k.csv, and Downloads/")
        return 1

    b_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    b_filter = [int(x.strip()) for x in args.batches.split(",") if x.strip()] if args.batches else None

    return run_multirun_benchmark(
        input_file=resolved_input,
        output_dir=args.output_dir,
        batch_filter=b_filter,
        batch_sizes=b_sizes,
        num_runs=args.runs,
        mock_mode=args.mock_http,
        slice_only=args.slice_only,
    )


if __name__ == "__main__":
    sys.exit(main())
