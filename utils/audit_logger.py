"""
Unified Scientific Audit & Provenance Logging Protocol (PUAC).

Standardizes the 4-block structure of audit logs across all analytical subsystems
of the Unified Decision-Support Platform, ensuring computational reproducibility
(Sandve et al., 2013) and FAIR provenance traceability (Wilkinson et al., 2016):

  Block I   - [1. EXECUTION & PROVENANCE HEADER]
  Block II  - [2. HYPERPARAMETER & THRESHOLD LEDGER]
  Block III - [3. QUANTITATIVE & STATISTICAL KPI SUMMARY]
  Block IV  - [4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]
"""

import os
import sys
import platform
import subprocess
import importlib.metadata
import time
import hashlib
from typing import Dict, List, Optional, Tuple, Any
import streamlit as st
from utils.project_manager import get_active_project_name, save_project_file
from utils.formatters import format_duration


_CACHED_PROVENANCE: Optional[Dict[str, str]] = None


def get_system_provenance() -> Dict[str, str]:
    """
    Capture computational environment and dependency versions for FAIR audit logs
    (Sandve et al., 2013; Wilkinson et al., 2016). Caches results for process lifetime.
    """
    global _CACHED_PROVENANCE
    if _CACHED_PROVENANCE is not None:
        return _CACHED_PROVENANCE

    # 1. Git commit hash
    git_hash = "Unversioned/Clean"
    try:
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        res = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            git_hash = res.stdout.strip()
    except Exception:
        pass

    # 2. Host and hardware info
    py_ver = sys.version.split()[0]
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cpu_cores = os.cpu_count() or 1

    ram_str = "N/A"
    try:
        import psutil
        vmem = psutil.virtual_memory()
        ram_gb = vmem.total / (1024 ** 3)
        ram_avail = vmem.available / (1024 ** 3)
        ram_str = f"{ram_gb:.1f} GB total ({ram_avail:.1f} GB avail)"
    except Exception:
        pass

    # 3. Core dependencies
    tracked_pkgs = ["pandas", "numpy", "streamlit", "scikit-learn", "bertopic", "sentence-transformers"]
    pkg_versions = []
    for pkg in tracked_pkgs:
        try:
            ver = importlib.metadata.version(pkg)
            pkg_versions.append(f"{pkg}=={ver}")
        except Exception:
            pass
    deps_str = ", ".join(pkg_versions) if pkg_versions else "standard"

    _CACHED_PROVENANCE = {
        "git_commit": git_hash,
        "python_ver": py_ver,
        "os_platform": os_info,
        "cpu_cores": str(cpu_cores),
        "ram_gb": ram_str,
        "dependencies": deps_str,
        "embedding_model": "all-MiniLM-L6-v2 (384-dim dense semantic embeddings)",
    }
    return _CACHED_PROVENANCE


def build_audit_header(
    module_title: str,
    module_code: str,
    duration_sec: Optional[float] = None,
    input_rows: Optional[int] = None,
    output_rows: Optional[int] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Build Block I: Standardized Execution & Provenance Header."""
    project_name = get_active_project_name()
    ts_iso = time.strftime("%Y-%m-%d %H:%M:%S")
    focus_topics = st.session_state.get("focus_topics", [])
    focus_str = f"Active (Topics: {focus_topics})" if focus_topics else "Inactive (Full Dataset)"

    from utils.project_manager import is_hide_no_authors_enabled
    hide_no_auth = is_hide_no_authors_enabled()
    no_auth_total = st.session_state.get("no_authors_total_count")
    if no_auth_total is not None:
        no_auth_str = (
            f"Active (Hidden: {no_auth_total:,} no-author records)"
            if hide_no_auth
            else f"Inactive (Showing all {no_auth_total:,} no-author records)"
        )
    else:
        no_auth_str = "Active (Default)" if hide_no_auth else "Inactive"

    lines = [
        "=" * 88,
        f"UNIFIED SCIENTIFIC AUDIT LOG — {module_title.upper()}",
        "=" * 88,
        "[1. EXECUTION & PROVENANCE HEADER]",
        f"  Module Identifier     : {module_code}",
        f"  Active Project        : {project_name} (Projects/{project_name}/)",
        f"  Timestamp (ISO-8601)  : {ts_iso}",
    ]
    if duration_sec is not None:
        lines.append(f"  Wall-Clock Latency    : {format_duration(duration_sec)} ({duration_sec:.3f} s)")
    if input_rows is not None and output_rows is not None:
        delta = output_rows - input_rows
        lines.append(f"  Corpus Transformation : {input_rows:,} in -> {output_rows:,} out (Delta: {delta:+,} records)")
    elif input_rows is not None:
        lines.append(f"  Evaluated Corpus Size : {input_rows:,} records")
    lines.append(f"  Global Focus Mode     : {focus_str}")
    lines.append(f"  No-Author Filter      : {no_auth_str}")

    # Provenance and computational environment
    prov = get_system_provenance()
    lines.append(f"  Git Commit Hash       : {prov['git_commit']}")
    lines.append(f"  Python Runtime        : {prov['python_ver']}")
    lines.append(f"  Host Environment      : {prov['os_platform']} | CPU: {prov['cpu_cores']} cores | RAM: {prov['ram_gb']}")
    lines.append(f"  Core Dependencies     : {prov['dependencies']}")
    lines.append(f"  Deterministic Model   : {prov['embedding_model']}")

    if extra_meta:
        for k, v in extra_meta.items():
            lines.append(f"  {str(k):<22}: {v}")
    lines.append("-" * 88)
    return lines


def build_parameter_ledger(params: Dict[str, Any]) -> List[str]:
    """Build Block II: Standardized Hyperparameter & Threshold Ledger."""
    lines = [
        "[2. HYPERPARAMETER & THRESHOLD LEDGER]",
    ]
    if not params:
        lines.append("  (Default deterministic configuration active)")
    else:
        for k, v in params.items():
            lines.append(f"  {str(k):<32}: {v}")
    lines.append("-" * 88)
    return lines


def build_audit_footer(module_code: str) -> List[str]:
    """Build standardized closing banner."""
    return [
        "=" * 88,
        f"END OF AUDIT LOG [{module_code}] — REPRODUCIBLE SCIENTIFIC ARTIFACT (PUAC v1.0)",
        "=" * 88,
    ]


def save_audit_log(
    filename_prefix: str,
    lines: List[str],
    dedup_signature: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """
    Assemble and persist a timestamped .log artifact to Projects/<Project>/logs/.

    If `dedup_signature` is provided, avoids writing duplicate files across
    passive Streamlit reruns unless the underlying data/parameters changed.
    """
    report_text = "\n".join(lines)
    state_key_sig = f"_audit_sig_{filename_prefix}"
    state_key_path = f"_audit_path_{filename_prefix}"
    state_key_text = f"_audit_text_{filename_prefix}"

    st.session_state[state_key_text] = report_text

    if dedup_signature is not None:
        sig_hash = hashlib.md5(dedup_signature.encode("utf-8", errors="ignore")).hexdigest()
        if st.session_state.get(state_key_sig) == sig_hash and st.session_state.get(state_key_path):
            return st.session_state.get(state_key_path), report_text
        st.session_state[state_key_sig] = sig_hash

    clean_prefix = filename_prefix.replace(".log", "")
    saved_path = save_project_file(
        subfolder="logs",
        filename=f"{clean_prefix}.log",
        content=report_text,
        mode="w",
        add_timestamp=True,
    )
    st.session_state[state_key_path] = saved_path
    return saved_path, report_text
