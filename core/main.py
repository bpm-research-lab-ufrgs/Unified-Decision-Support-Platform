import streamlit as st
import tempfile
import os
import time
import pandas as pd
from core.ingestion import parse_file, TARGET_COLUMNS, deduplicate_and_merge_columns, remove_blank_rows
from core.enrichment import enrich_dataset_openalex, run_enrichment_for_ui, render_enrichment_feedback, render_openalex_keys_expander
from core.export import (
    EXCEL_MAX_ROWS,
    EXCEL_MAX_URLS,
    check_excel_export_limits,
    generate_bib_bytes,
    generate_csv_bytes,
    generate_excel_bytes,
    generate_nbib_bytes,
    generate_ris_bytes,
)
from utils.author_utils import author_has_initials
from dashboard.metrics_general import display_error_info
from utils.formatters import format_duration
from utils.project_manager import (
    set_active_project, 
    get_active_project_name, 
    format_timestamped_filename, 
    save_project_file, 
    get_timestamp_str,
    save_master_dataset,
    load_master_dataset,
    list_saved_projects,
    open_project_folder,
    save_project_prisma_state,
    load_project_prisma_state
)
from utils.exports import render_project_saved_notice, _save_export_lazy
from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer, save_audit_log

MAX_ROWS = 50000
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def _is_non_empty_series(series: pd.Series) -> pd.Series:
    """Return boolean mask of genuinely populated values in a Series."""
    s_str = series.astype(str).str.strip().str.lower()
    invalid = {"", "nan", "none", "null", "<na>", "n/a", "nat"}
    return series.notna() & (~s_str.isin(invalid))


def _write_ingestion_dedup_audit_log(duration_sec: float = None):
    """Generate and persist the 4-block PUAC audit log for Polyglot Ingestion & 4-Stage Deduplication."""
    df = st.session_state.get("master_df")
    if df is None or df.empty:
        return

    raw_total = int(st.session_state.get("prisma_imported_count", len(df)))
    unique_total = len(df)
    dups_list = st.session_state.get("prisma_duplicates", [])
    file_details = st.session_state.get("file_audit_details", {})

    lines = build_audit_header(
        module_title="Polyglot Ingestion & Multi-Stage Deduplication",
        module_code="MOD-01-INGESTION-DEDUP",
        duration_sec=duration_sec,
        input_rows=raw_total,
        output_rows=unique_total,
        extra_meta={
            "Loaded Source Files": len(st.session_state.get("loaded_files", [])),
            "Duplicates Removed": f"{len(dups_list):,} ({len(dups_list)/max(1, raw_total)*100:.1f}%)",
            "Retention Rate": f"{unique_total/max(1, raw_total)*100:.1f}%",
        },
    )

    lines.extend(
        build_parameter_ledger(
            {
                "Canonical Schema Target": f"{len(TARGET_COLUMNS)} standardized columns (TARGET_COLUMNS)",
                "Max Row Memory Guard": f"{MAX_ROWS:,} rows",
                "Encoding Fallback Cascade": "UTF-8-SIG -> UTF-8 -> Latin-1 -> CP1252",
                "Deduplication Stage 1": "Normalized DOI (regex 10.\\d{4,9}/[-._;()/:a-z0-9]+)",
                "Deduplication Stage 2": "Normalized OpenAlex Work ID (W\\d+)",
                "Deduplication Stage 3": "Normalized PubMed ID (PMID numeric)",
                "Deduplication Stage 4": "Normalized Title (>=10 chars) + First Author (non-conflicting IDs)",
                "Survivor Selection Rule": "Information-density maximization (_richness score + longest Abstract)",
            }
        )
    )

    # Block III: Quantitative KPIs
    lines.append("[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]")
    lines.append("  3.1. Per-File / Database Ingestion Breakdown:")
    lines.append(f"  {'Source File':<36} | {'Raw Rows':>8} | {'Valid':>8} | {'Native Cols':>11} | Populated Canonical Fields")
    lines.append("  " + "-" * 105)
    for fname in st.session_state.get("loaded_files", []):
        fmeta = file_details.get(fname, {})
        r_cnt = fmeta.get("raw_rows", st.session_state.get("file_manifest", {}).get(fname, 0))
        v_cnt = fmeta.get("valid_rows", r_cnt)
        pop_cols = fmeta.get("populated_cols", [])
        n_pop = len(pop_cols)
        cols_preview = ", ".join(pop_cols[:8]) + (f" (+{n_pop - 8} more)" if n_pop > 8 else "")
        lines.append(f"  {fname[:36]:<36} | {r_cnt:>8,} | {v_cnt:>8,} | {f'{n_pop}/{len(TARGET_COLUMNS)}':>11} | {cols_preview}")
    lines.append("")

    # Stage breakdown
    stage_counts = {"DOI": 0, "OpenAlex ID": 0, "PMID": 0, "Title + Authors": 0}
    for d in dups_list:
        stg = d.get("stage", "Title + Authors")
        stage_counts[stg] = stage_counts.get(stg, 0) + 1

    lines.append("  3.2. Multi-Stage Deduplication Cascade Breakdown:")
    for stg_idx, (stg_name, stg_cnt) in enumerate(stage_counts.items(), start=1):
        pct_dups = (stg_cnt / len(dups_list) * 100) if dups_list else 0.0
        lines.append(f"    - Stage {stg_idx} ({stg_name:<16}): {stg_cnt:>6,} duplicates consolidated ({pct_dups:>5.1f}% of removals)")
    lines.append(f"    - Total Duplicates Consolidated : {len(dups_list):>6,} records")
    lines.append("")

    # Canonical 25-column completeness snapshot
    lines.append(f"  3.3. Canonical Schema Completeness Snapshot (N = {unique_total:,} unique records):")
    lines.append(f"  {'#':>3} | {'Canonical Column':<30} | {'Populated':>10} | {'Missing':>10} | {'Completeness (%)':>16}")
    lines.append("  " + "-" * 78)
    for idx_c, col_name in enumerate(TARGET_COLUMNS, start=1):
        if col_name in df.columns:
            pop_c = int(_is_non_empty_series(df[col_name]).sum())
        else:
            pop_c = 0
        miss_c = unique_total - pop_c
        pct_c = (pop_c / unique_total * 100) if unique_total > 0 else 0.0
        lines.append(f"  {idx_c:>3} | {col_name:<30} | {pop_c:>10,} | {miss_c:>10,} | {pct_c:>15.1f}%")
    lines.append("-" * 88)

    # Block IV: Stratified Sample of Consolidated Duplicates
    lines.append("[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]")
    if not dups_list:
        lines.append("  No duplicate records detected across the ingested files.")
    else:
        sample_dups = dups_list[:30]
        lines.append(f"  Showing {len(sample_dups)} of {len(dups_list):,} consolidated duplicate pairs:")
        for idx_d, d_item in enumerate(sample_dups, start=1):
            stg = d_item.get("stage", "Unknown")
            kept_r = d_item.get("kept", {})
            rem_r = d_item.get("removed", {})
            k_title = str(kept_r.get("Title", "Untitled"))[:65]
            k_src = str(kept_r.get("Source File", "Unknown"))
            r_src = str(rem_r.get("Source File", "Unknown"))
            k_doi = str(kept_r.get("DOI", "N/A"))
            lines.append(
                f"  [{idx_d:02d}] Stage: {stg:<15} | DOI: {k_doi:<24} | Kept ({k_src}) vs. Merged ({r_src}) | Title: \"{k_title}\""
            )
    lines.extend(build_audit_footer("MOD-01-INGESTION-DEDUP"))

    sig = f"{raw_total}_{unique_total}_{len(dups_list)}_{len(st.session_state.get('loaded_files', []))}"
    saved_path, report_text = save_audit_log("ingestion_deduplication", lines, dedup_signature=sig)
    st.session_state.last_ingestion_report = report_text
    st.session_state.last_ingestion_log_path = saved_path


# --- CALLBACK FUNCTIONS ---
def _get_uploaded_file_size_bytes(uploaded_file) -> int:
    """Safely determines uploaded file size in bytes without reading full contents when possible."""
    size = getattr(uploaded_file, "size", None)
    if size is not None:
        return int(size)
    try:
        return int(uploaded_file.getbuffer().nbytes)
    except Exception:
        return len(uploaded_file.getvalue())


def add_to_memory(new_df, filename):
    """Appends new data to the master dataframe safely and records file provenance."""
    t0 = time.time()
    raw_new_count = len(new_df)
    cleaned_new_df = remove_blank_rows(deduplicate_and_merge_columns(new_df))

    # Inspect native canonical columns populated in this specific file before merging
    populated_cols = [
        c for c in TARGET_COLUMNS if c in cleaned_new_df.columns and _is_non_empty_series(cleaned_new_df[c]).any()
    ]

    # Tag rows with Source File metadata if not present
    if 'Source File' not in cleaned_new_df.columns:
        cleaned_new_df['Source File'] = filename

    existing_master = st.session_state.master_df
    if existing_master is None:
        candidate_df = cleaned_new_df
    else:
        candidate_df = pd.concat([existing_master, cleaned_new_df], ignore_index=True)
        candidate_df = remove_blank_rows(deduplicate_and_merge_columns(candidate_df))

    # Robust hierarchical deduplication across DOI, OpenAlex ID, PMID, and normalized Title
    from core.deduplication import deduplicate_dataset
    candidate_df, dups_removed, new_dups = deduplicate_dataset(candidate_df, return_duplicates=True)

    if 'prisma_imported_count' not in st.session_state:
        st.session_state.prisma_imported_count = 0
    st.session_state.prisma_imported_count += raw_new_count

    if "file_audit_details" not in st.session_state:
        st.session_state.file_audit_details = {}
    st.session_state.file_audit_details[filename] = {
        "raw_rows": raw_new_count,
        "valid_rows": len(cleaned_new_df),
        "populated_cols": populated_cols,
    }

    st.session_state.master_df = candidate_df
    if 'prisma_duplicates' not in st.session_state:
        st.session_state.prisma_duplicates = []
    st.session_state.prisma_duplicates.extend(new_dups)

    # Save a backup of the full deduplicated dataset before any PRISMA exclusions
    st.session_state.raw_df_backup = st.session_state.master_df.copy()

    if 'file_manifest' not in st.session_state:
        st.session_state.file_manifest = {}
    st.session_state.file_manifest[filename] = len(cleaned_new_df)

    if filename not in st.session_state.loaded_files:
        st.session_state.loaded_files.append(filename)

    # Auto-save master dataset into active project
    save_master_dataset(st.session_state.master_df)

    # Auto-save PRISMA state with duplicates and raw file manifest so audit provenance is never lost
    from utils.project_manager import get_active_project_name
    active_proj = get_active_project_name()
    if 'prisma_state' in st.session_state and st.session_state.prisma_state:
        st.session_state.prisma_state['loaded_files'] = list(st.session_state.loaded_files)
        st.session_state.prisma_state['file_manifest'] = dict(st.session_state.file_manifest)
        st.session_state.prisma_state['prisma_imported_count'] = st.session_state.prisma_imported_count
        save_project_prisma_state(st.session_state.prisma_state, prisma_duplicates=st.session_state.prisma_duplicates, project_name=active_proj)
    else:
        init_state = {
            'project_name': active_proj,
            'loaded_files': list(st.session_state.loaded_files),
            'file_manifest': dict(st.session_state.file_manifest),
            'prisma_imported_count': st.session_state.prisma_imported_count,
            'screening_queue': list(st.session_state.master_df.index) if ('master_df' in st.session_state and st.session_state.master_df is not None) else []
        }
        save_project_prisma_state(init_state, prisma_duplicates=st.session_state.prisma_duplicates, project_name=active_proj)

    dedup_msg = f" (removed {dups_removed} duplicates)" if dups_removed > 0 else ""
    st.session_state.execution_logs.append(f"Auto-committed '{filename}' ({len(cleaned_new_df)} valid rows out of {raw_new_count} raw){dedup_msg}. Total records in memory: {len(st.session_state.master_df)}")
    _write_ingestion_dedup_audit_log(duration_sec=time.time() - t0)


def _ingest_uploaded_files(uploaded_files):
    """Warns on large files (> MAX_FILE_SIZE_MB) or large datasets (> MAX_ROWS), while allowing ingestion with live progress."""
    if not uploaded_files:
        return

    if "upload_advisory_warnings" not in st.session_state:
        st.session_state.upload_advisory_warnings = {}

    current_selected_names = {f.name for f in uploaded_files}
    for old_name in list(st.session_state.upload_advisory_warnings.keys()):
        if old_name not in current_selected_names:
            st.session_state.upload_advisory_warnings.pop(old_name, None)

    pending_files = []
    for u_file in uploaded_files:
        if u_file.name in st.session_state.loaded_files:
            if u_file.name in st.session_state.upload_advisory_warnings:
                st.warning(st.session_state.upload_advisory_warnings[u_file.name], icon=":material/warning:")
        else:
            pending_files.append(u_file)

    if not pending_files:
        return

    total_pending = len(pending_files)
    committed_count = 0
    with st.status(f"Uploading & committing {total_pending} file(s)...", expanded=True) as status:
        progress_bar = st.progress(0.0, text=f"Starting ingestion of {total_pending} file(s)...")
        for idx, u_file in enumerate(pending_files):
            file_size_bytes = _get_uploaded_file_size_bytes(u_file)
            file_size_mb = file_size_bytes / (1024 * 1024)
            advisory_parts = []
            if file_size_bytes > MAX_FILE_SIZE_BYTES:
                advisory_parts.append(
                    f"File `{u_file.name}` ({file_size_mb:.1f} MB) exceeds the recommended {MAX_FILE_SIZE_MB} MB threshold."
                )

            status.update(label=f"Processing file {idx + 1}/{total_pending}: {u_file.name}...", state="running")
            progress_bar.progress(
                idx / total_pending,
                text=f"[{idx + 1}/{total_pending}] Parsing `{u_file.name}` ({file_size_mb:.1f} MB)...",
            )

            try:
                start_time = time.time()
                parsed_df = parse_file(u_file)
                if len(parsed_df) > MAX_ROWS:
                    advisory_parts.append(
                        f"File `{u_file.name}` contains {len(parsed_df):,} rows (above the recommended {MAX_ROWS:,}-row threshold)."
                    )

                progress_bar.progress(
                    (idx + 0.5) / total_pending,
                    text=f"[{idx + 1}/{total_pending}] Deduplicating & saving `{u_file.name}` ({len(parsed_df):,} rows)...",
                )
                add_to_memory(parsed_df, u_file.name)
                committed_count += 1
                duration = time.time() - start_time

                total_rows = len(st.session_state.master_df) if st.session_state.master_df is not None else 0
                if total_rows > MAX_ROWS:
                    advisory_parts.append(
                        f"Combined cluster now holds {total_rows:,} records (above {MAX_ROWS:,}); processing and exports may take longer."
                    )

                st.write(f"Committed `{u_file.name}` ({len(parsed_df):,} rows) in {format_duration(duration)}")
                if advisory_parts:
                    msg = " ".join(advisory_parts) + " All records were still loaded."
                    st.session_state.upload_advisory_warnings[u_file.name] = msg
                    st.warning(msg, icon=":material/warning:")

                st.toast(f"Auto-committed `{u_file.name}` ({len(parsed_df)} rows) in {format_duration(duration)}!", icon=":material/folder_open:")
            except Exception as e:
                st.write(f"Failed `{u_file.name}`: {e}")
                st.error(f"Error parsing `{u_file.name}`: {e}")

        final_rows = len(st.session_state.master_df) if st.session_state.master_df is not None else 0
        progress_bar.progress(1.0, text=f"Finished {committed_count}/{total_pending} file(s).")
        status.update(
            label=f"Committed {committed_count}/{total_pending} file(s) ({final_rows:,} total records in cluster)",
            state="complete" if committed_count == total_pending else "error",
            expanded=(committed_count < total_pending),
        )

def inject_cluster_fields(fields, widget_key):
    """Callback: Forces the cluster fields into the multiselect's session state."""
    if widget_key not in st.session_state:
        st.session_state[widget_key] = []
    current_selection = set(st.session_state[widget_key])
    current_selection.update(fields)
    st.session_state[widget_key] = list(current_selection)

def clear_selection(widget_key):
    """Callback: Wipes the multiselect clean."""
    st.session_state[widget_key] = []


import base64

@st.cache_data(show_spinner=False)
def _load_base64_asset(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@st.cache_data(max_entries=10, show_spinner=False)
def _compute_enrich_field_stats(df_subset: pd.DataFrame, all_fields: tuple, total_rows: int) -> dict:
    stats = {}
    for field in all_fields:
        if field in df_subset.columns:
            col_s = df_subset[field]
            is_nan = col_s.isna()
            is_empty = col_s.astype(str).str.strip().eq("") if col_s.dtype == object else False
            if field == "Author":
                has_inits = col_s.apply(
                    lambda x: author_has_initials(x) if (pd.notna(x) and str(x).strip()) else False
                )
                missing_count = int((is_nan | is_empty | has_inits).sum())
            else:
                missing_count = int((is_nan | is_empty).sum())
        else:
            missing_count = total_rows
        if missing_count > 0:
            stats[field] = {
                "count": missing_count,
                "pct": (missing_count / total_rows) * 100 if total_rows > 0 else 0,
            }
    return stats


def _set_multi_fields(multi_key: str, fields: list):
    st.session_state[multi_key] = list(fields)


def _add_multi_fields(multi_key: str, fields: list):
    existing = st.session_state.get(multi_key, [])
    st.session_state[multi_key] = list(set(existing + list(fields)))


def show(is_sidebar=False):
    if not is_sidebar:
        logo_path = os.path.join("utils", "cropped-logo-300x86.png")
        logo2_path = os.path.join("utils", "Logo_UFRGS.png")
        if os.path.exists(logo_path):
            logo1, logo2 = st.columns(2)

            with logo1:
                encoded_logo = _load_base64_asset(logo_path)
                st.markdown(
                    f'''
                    <div style="display: flex; justify-content: center; align-items: center; height: 90px; margin-bottom: 15px; padding-top: 5px;">
                        <a href="https://www.ufrgs.br/bpmlab/" target="_blank" rel="noopener noreferrer" style="display: flex; align-items: center;">
                            <img src="data:image/png;base64,{encoded_logo}" alt="BPM Research Lab Logo" style="max-height: 50px; width: auto; object-fit: contain; transition: transform 0.2s;" onmouseover="this.style.transform='scale(1.03)'" onmouseout="this.style.transform='scale(1.0)'" />
                        </a>
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            with logo2:
                encoded_logo2 = _load_base64_asset(logo2_path)
                st.markdown(
                    f'''
                    <div style="display: flex; justify-content: center; align-items: center; height: 90px; margin-bottom: 15px; padding-top: 5px;">
                        <a href="https://www.ufrgs.br/site/" target="_blank" rel="noopener noreferrer" style="display: flex; align-items: center;">
                            <img src="data:image/png;base64,{encoded_logo2}" alt="UFRGS Logo" style="max-height: 75px; width: auto; object-fit: contain; transition: transform 0.2s;" onmouseover="this.style.transform='scale(1.03)'" onmouseout="this.style.transform='scale(1.0)'" />
                        </a>
                    </div>
                    ''',
                    unsafe_allow_html=True
                )

            st.title("Bibliometric Decision Support System")
        st.markdown("<h2 style='font-size: 24px; font-weight: 700; color: #1E293B;'><i class='bi bi-database-gear' style='color: #697aa2;'></i> Data Preparation & Management</h2>", unsafe_allow_html=True)
    else:
        st.markdown("<h4 style='font-size: 17px; font-weight: 700; color: #1E293B;'><i class='bi bi-cloud-arrow-up-fill' style='color: #697aa2;'></i> Upload & Enrich</h4>", unsafe_allow_html=True)

    if "execution_logs" not in st.session_state: st.session_state.execution_logs = []
    if "loaded_files" not in st.session_state: st.session_state.loaded_files = []
    if "master_df" not in st.session_state: st.session_state.master_df = None
    if "file_manifest" not in st.session_state: st.session_state.file_manifest = {}

    # --- PROJECT INTAKE DIALOGS & ACTION HANDLERS ---
    saved_projects = [p for p in list_saved_projects() if p["has_dataset"]] if not is_sidebar else []

    if hasattr(st, "dialog"):
        @st.dialog("Name Your Project Workspace")
        def prompt_project_name_modal():
            st.markdown("""
            Give your project a descriptive title. A dedicated directory will be created under `Projects/<Project_Name>/` with separate subfolders for:
            - `logs/`: Enrichment, Stratification, and Gender audit reports.
            - `exports/`: Timestamped datasets and visual exports.
            - `sessions/`: Serialized flow models and progress checkpoints.
            """)
            
            # Initialize default project name in session_state if not present
            if "modal_project_name_input" not in st.session_state:
                current_active = st.session_state.get("active_project_name", "")
                if not current_active or current_active == "Default_Project":
                    st.session_state.modal_project_name_input = f"Review_{get_timestamp_str()}"
                else:
                    st.session_state.modal_project_name_input = current_active
                
            st.text_input("Project Workspace Name:", key="modal_project_name_input", placeholder="e.g. Healthcare_AI_Review")
            
            b_c1, b_c2 = st.columns(2)
            with b_c1:
                if st.button("Create & Enter Workspace", type="primary", width="stretch", icon=":material/rocket_launch:"):
                    user_name = st.session_state.get("modal_project_name_input", "").strip()
                    if not user_name:
                        user_name = f"Review_{get_timestamp_str()}"
                    
                    old_project = st.session_state.get("active_project_name", "Default_Project")
                    clean_name = set_active_project(user_name, migrate_from=old_project)
                    save_master_dataset(st.session_state.master_df, clean_name)
                    if 'prisma_state' in st.session_state and st.session_state.prisma_state:
                        st.session_state.prisma_state['project_name'] = clean_name
                        save_project_prisma_state(st.session_state.prisma_state, project_name=clean_name)
                    st.session_state.fullscreen_core = False
                    st.session_state.last_enrich_completed = False
                    st.rerun()
            with b_c2:
                if st.button("Use Default Name", width="stretch", icon=":material/check:"):
                    def_name = f"Review_{get_timestamp_str()}"
                    old_project = st.session_state.get("active_project_name", "Default_Project")
                    clean_name = set_active_project(def_name, migrate_from=old_project)
                    save_master_dataset(st.session_state.master_df, clean_name)
                    if 'prisma_state' in st.session_state and st.session_state.prisma_state:
                        st.session_state.prisma_state['project_name'] = clean_name
                        save_project_prisma_state(st.session_state.prisma_state, project_name=clean_name)
                    st.session_state.fullscreen_core = False
                    st.session_state.last_enrich_completed = False
                    st.rerun()

        @st.dialog("Resume Saved Project")
        def prompt_resume_project_modal():
            st.markdown("""
            Select an existing project workspace from `Projects/` to restore its enriched dataset and jump directly into the analysis workspace.
            """)
            if not saved_projects:
                st.info("No saved projects found in `Projects/`.")
                return

            proj_labels = [
                f"{p['name']} ({p['row_count']:,} records · {p['file_size_mb']:.1f} MB · modified {p['modified_str']})"
                for p in saved_projects
            ]
            selected_idx = st.selectbox(
                "Select a saved project:",
                options=range(len(saved_projects)),
                format_func=lambda i: proj_labels[i],
                key="resume_proj_modal_selector"
            )

            m_b1, m_b2 = st.columns(2)
            with m_b1:
                if st.button("Resume Project", type="primary", icon=":material/folder_open:", width="stretch", key="modal_resume_btn"):
                    target_proj = saved_projects[selected_idx]
                    proj_name = target_proj["name"]
                    loaded_df = load_master_dataset(proj_name)
                    if loaded_df is not None and not loaded_df.empty:
                        st.session_state.master_df = loaded_df
                        st.session_state.raw_df_backup = loaded_df.copy()
                        set_active_project(proj_name, migrate_from=None)
                        st.session_state.pop("hide_no_author_articles", None)
                        st.session_state.pop("author_standardization_dismissed", None)
                        st.session_state.pop("prisma_raw_df", None)
                        for _ts_key in (
                            "ts_df", "topic_mapping", "topic_names", "topic_names_by_provider",
                            "bert_words", "gsdmm_words", "bert_topics", "gsdmm_topics",
                            "ts_benchmark_summary", "bert_word_weights", "gsdmm_word_weights",
                            "ts_medoid_indices", "ts_global_theme_query", "focus_topics",
                        ):
                            st.session_state.pop(_ts_key, None)
                        
                        # Restore saved PRISMA / SLR protocol & progress if present
                        saved_prisma = load_project_prisma_state(proj_name, valid_indices=loaded_df.index)
                        if saved_prisma:
                            saved_prisma['project_name'] = proj_name
                            st.session_state.prisma_state = saved_prisma
                            if 'file_manifest' in saved_prisma and saved_prisma['file_manifest']:
                                st.session_state.file_manifest = saved_prisma['file_manifest']
                            if 'loaded_files' in saved_prisma and saved_prisma['loaded_files']:
                                st.session_state.loaded_files = saved_prisma['loaded_files']
                            if 'prisma_imported_count' in saved_prisma and saved_prisma['prisma_imported_count']:
                                st.session_state.prisma_imported_count = saved_prisma['prisma_imported_count']
                        else:
                            st.session_state.prisma_state = None

                        # Fallback provenance only if not restored from saved_prisma
                        if not st.session_state.get('loaded_files'):
                            if 'Source File' in loaded_df.columns:
                                src_counts = loaded_df['Source File'].value_counts().to_dict()
                                st.session_state.file_manifest = src_counts
                                st.session_state.loaded_files = list(src_counts.keys())
                            else:
                                st.session_state.file_manifest = {f"{proj_name}_master": len(loaded_df)}
                                st.session_state.loaded_files = [f"{proj_name}_master"]
                            
                        st.session_state.fullscreen_core = False
                        st.session_state.last_enrich_completed = False
                        st.toast(f"Workspace '{proj_name}' resumed successfully with {len(loaded_df):,} records!", icon=":material/rocket_launch:")
                        st.rerun()
                    else:
                        st.error(f"Could not load valid dataset for '{proj_name}'.")
            with m_b2:
                if st.button("Cancel", width="stretch", icon=":material/close:"):
                    st.rerun()
    else:
        def prompt_project_name_modal():
            old_project = st.session_state.get("active_project_name", "Default_Project")
            clean_name = set_active_project(old_project)
            save_master_dataset(st.session_state.master_df, clean_name)
            st.session_state.fullscreen_core = False
            st.rerun()

        def prompt_resume_project_modal():
            st.info("Dialogs not supported in this Streamlit version.")

    def handle_proceed_to_workspace():
        """Proceeds directly if project is already named and configured, else asks for project name."""
        current_active = st.session_state.get("active_project_name", "")
        # If project is already set and not the initial un-named placeholder
        if current_active and current_active != "Default_Project":
            save_master_dataset(st.session_state.master_df, current_active)
            if 'prisma_state' in st.session_state and st.session_state.prisma_state:
                st.session_state.prisma_state['project_name'] = current_active
                save_project_prisma_state(st.session_state.prisma_state, project_name=current_active)
            st.session_state.fullscreen_core = False
            st.session_state.last_enrich_completed = False
            st.rerun()
        else:
            prompt_project_name_modal()

    # --- TWO-COLUMN DATA INTAKE HEADER (Clean, Professional, Cohesive) ---
    if not is_sidebar:
        intake_col1, intake_col2 = st.columns([1.3, 0.7], gap="large")
        with intake_col1:
            st.markdown("<h5 style='font-size: 15px; font-weight: 700; color: #1E293B; margin-bottom: 2px;'><i class='bi bi-file-earmark-arrow-up' style='color: #697aa2;'></i> Add Dataset Files</h5>", unsafe_allow_html=True)
            st.caption(f"Upload one or multiple raw database exports to build or expand your memory cluster (recommended ≤ {MAX_FILE_SIZE_MB} MB per file · ≤ {MAX_ROWS:,} records; larger datasets are allowed with a warning).")
            uploaded_files = st.file_uploader(
                "Upload dataset file(s) (CSV, Excel, RIS, BibTeX, NBIB):",
                type=["csv", "xls", "xlsx", "bib", "ris", "nbib"],
                accept_multiple_files=True,
                key="uploader_main"
            )
        with intake_col2:
            st.markdown("<h5 style='font-size: 15px; font-weight: 700; color: #1E293B; margin-bottom: 2px;'><i class='bi bi-folder2-open' style='color: #697aa2;'></i> Resume Project</h5>", unsafe_allow_html=True)
            st.caption("Re-open an existing project from `Projects/` to restore previous enrichments.")
            
            num_saved = len(saved_projects)
            st.markdown(
                f'<div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #697aa2; padding: 12px 14px; border-radius: 6px; margin-bottom: 12px;">'
                f'<div style="font-size: 13px; color: #475569;">'
                f'<strong>{num_saved}</strong> saved project{"s" if num_saved != 1 else ""} available on disk.'
                f'</div></div>',
                unsafe_allow_html=True
            )
            
            if st.button("Browse & Resume Saved Project", type="secondary", icon=":material/folder_open:", width="stretch", key="btn_open_resume_modal", disabled=(num_saved == 0)):
                prompt_resume_project_modal()
    else:
        uploaded_files = st.file_uploader(
            f"Add dataset file(s) (recommended ≤ {MAX_FILE_SIZE_MB} MB/file):",
            type=["csv", "xls", "xlsx", "bib", "ris", "nbib"],
            accept_multiple_files=True,
            key="uploader_sidebar"
        )

    _ingest_uploaded_files(uploaded_files)

    master_df = st.session_state.master_df
    num_loaded_files = len(st.session_state.loaded_files)
    num_master_rows = len(master_df) if master_df is not None else 0

    if master_df is None or num_master_rows == 0:
        st.info("Please upload one or more dataset files above or resume a saved project to continue.")
        return

    # Prominent Proceed to Analysis Button for users who don't want to enrich
    if not is_sidebar:
        current_active = st.session_state.get("active_project_name", "")
        is_already_named = bool(current_active and current_active != "Default_Project")
        btn_label = f"Return to Analysis Workspace ({current_active})" if is_already_named else "Proceed Directly to Analysis Workspace (Skip Enrichment)"
        
        info_txt = f"Active project workspace: <b>{current_active}</b>. You can return directly to your interactive analysis tools." if is_already_named else "You can proceed directly into the interactive analysis workspace (Dashboards, Science Mapping, Stratification) without running enrichment."
        st.markdown(
            f'<div style="background-color: rgba(105, 122, 162, 0.06); border: 1px solid rgba(105, 122, 162, 0.2); border-left: 5px solid #697aa2; padding: 14px 18px; border-radius: 8px; margin-top: 10px; margin-bottom: 14px;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">'
            f'<div>'
            f'<strong style="color: #1E293B; font-size: 15px;"><i class="bi bi-check-circle-fill" style="color: #697aa2;"></i> Dataset Loaded & Memory Cluster Active!</strong>'
            f'<div style="color: #475569; font-size: 13.5px; margin-top: 2px;">{info_txt}</div>'
            f'</div></div></div>',
            unsafe_allow_html=True
        )

        if st.button(btn_label, type="primary", width="stretch", key="proceed_main_btn", icon=":material/arrow_forward:"):
            handle_proceed_to_workspace()
        st.divider()

    # 2. STREAMLIT TABS LAYOUT (De-cluttered UI)
    tab_diag, tab_memory = st.tabs(["Diagnostics & Smart Enrich", "Data Memory & Exports"], on_change="rerun")

    if tab_diag.open:
        with tab_diag:
            st.caption(f"Target Context: Combined Cluster ({num_master_rows} total records across {num_loaded_files} files)")
        
            # Post-enrichment Success Banner (if just completed)
            if st.session_state.get('last_enrich_completed', False):
                doi_summary_badge = ""
                if st.session_state.get('last_doi_summary_line'):
                    doi_summary_badge = (
                        f'<div style="background-color: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 6px; padding: 6px 12px; margin-top: 8px; font-size: 13px; color: #065f46; font-weight: 600;">'
                        f'<i class="bi bi-fingerprint"></i> {st.session_state["last_doi_summary_line"]}'
                        f'</div>'
                    )
                banner_html = (
                    f'<div style="background-color: rgba(34, 197, 94, 0.08); border: 1px solid rgba(34, 197, 94, 0.3); border-left: 5px solid #22c55e; padding: 14px 18px; border-radius: 8px; margin-bottom: 15px;">'
                    f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">'
                    f'<div>'
                    f'<strong style="color: #166534; font-size: 15px;"><i class="bi bi-check-circle-fill" style="color: #22c55e;"></i> Data Enrichment Succeeded!</strong>'
                    f'<div style="color: #15803d; font-size: 13.5px; margin-top: 2px;">Your dataset was enhanced across all 5 tiers. You can inspect updated columns below or proceed to the analysis workspace.</div>'
                    f'{doi_summary_badge}'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(banner_html, unsafe_allow_html=True)
                p_col1, p_col2 = st.columns([1, 3])
                with p_col1:
                    if st.button("Proceed to Analysis Workspace", type="primary", icon=":material/arrow_forward:", key="proceed_after_enrich"):
                        handle_proceed_to_workspace()
                with p_col2:
                    if st.button("Dismiss Banner & Stay in Data Prep", icon=":material/close:", key="dismiss_enrich_banner"):
                        st.session_state.last_enrich_completed = False
                        st.rerun()
                st.divider()

            # Comprehensive Guide & Instructions Panel
            with st.expander("Guide: How Data Enrichment & Multi-Tier Fallbacks Work", icon=":material/menu_book:", expanded=False):
                st.markdown(r"""
                ### What is Bibliographic Data Enrichment?
                When bibliographies are exported from academic databases (Scopus, Web of Science, PubMed, Google Scholar, etc.), records often have incomplete data: missing DOIs, missing abstracts, incomplete affiliations, outdated citation counts, or unindexed keywords.
                The **Multi-Tier Enrichment Engine** connects to scientific open-access registries to automatically populate these gaps without manual work.

                ---
                ### The Multi-Tier Fallback Hierarchy
                When enrichment runs, each record traverses an intelligent multi-stage cascade:
                0. **Phase 0 (Concurrent Multi-Engine DOI Discovery):** For records missing DOIs, the engine concurrently queries **Crossref Works Search**, **OpenAlex BM25 Search**, **PubMed eSearch**, and **Semantic Scholar Match**. Candidates are verified with a triangulated confidence score (Title similarity $\ge 82\%$, Author surname match, and Year tolerance) to safely discover canonical DOIs before querying metadata tiers.
                1. **Tier 1 (OpenAlex Batch API):** Fast bulk queries via DOIs that resolve author affiliations, publication years, fresh citation counts, abstracts, journal names, and concept maps in batches of 50.
                2. **Tier 2 (Crossref REST API):** Official DOI registration agency fallback to recover official publisher names, container journal titles, dates, volumes, document types, funding, open access status, and references whenever OpenAlex has gaps.
                3. **Tier 3 (PubMed / NLM eUtils):** Biomedical authority fallback using PMIDs to fetch authoritative MeSH terms and clinical abstracts.
                4. **Tier 4 (Semantic Scholar API):** AI-powered scholarly index fallback for retrieving missing paper abstracts and TLDR summaries.
                5. **Tier 5 (Residual Non-DOI Fallback):** For unindexed local papers that lack DOIs anywhere, applies candidate metadata retrieved from title search.

                ---
                ### 1-Click Multi-Tier Profiles
                - **Smart Enrich (X Missing):** Dynamically inspects your current dataset and only queries the APIs for the specific columns that have empty/missing values in memory.
                - **Basic Enrich:** Quickly enriches foundational bibliographic publishing data (`Author`, `Publication Year`, `Times Cited`, `Publisher`, `Journal`, `Article References`).
                - **Smart + Basic Enrich:** Merges detected missing fields with the core publishing metadata.
                - **Smart + All (Ultimate Enrich):** The **ultimate button**. Evaluates all records across all tiers for all 20+ fields (including resolving missing DOIs, live citation updates, full abstracts, author addresses, conference locations, and funding).

                *Note: All API queries are cached locally, so re-running enrichment on the same dataset is instantaneous.*
                """)

            render_openalex_keys_expander(is_sidebar=is_sidebar)

            # Categorized Core Diagnostics (Only shows on fullscreen core screen, skipped in compact sidebar)
            if not is_sidebar:
                display_error_info(master_df, key_prefix="prep_diag_main", is_core_screen=True, is_sidebar=False)
        
            st.divider()

            # Missing Fields Auto-detection across all possible fields
            all_possible_enrich_fields = [
                'Title', 'Author', 'Publication Year', 'Times Cited', 'Publisher', 'Journal',
                'Article References', 'Affiliations', 'Country', 'Address', 'Location',
                'Abstract', 'Keywords', 'Concepts', 'Document Type', 'Language', 'Open Access',
                'Funding', 'DOI', 'PMID', 'OpenAlex ID', 'ISSN'
            ]
            basic_fields = ['Author', 'Publication Year', 'Times Cited', 'Publisher', 'Journal', 'Article References']
        
            cols_present = [c for c in all_possible_enrich_fields if c in master_df.columns]
            field_stats = _compute_enrich_field_stats(
                master_df[cols_present], tuple(all_possible_enrich_fields), num_master_rows
            )
            missing_fields = list(field_stats.keys())

            # Live Smart Enrich Pre-Flight Card (Transparent Before-You-Click breakdown)
            st.markdown("<h3 style='font-size: 19px; font-weight: 700; color: #1E293B; margin-top: 10px;'><i class='bi bi-rocket-takeoff-fill' style='color: #697aa2;'></i> 1-Click Multi-Tier Enrichment Hub</h3>", unsafe_allow_html=True)
        
            with st.container():
                st.markdown(
                    f'<div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #697aa2; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px;">'
                    f'<div style="font-weight: 700; color: #1E293B; font-size: 13.5px; margin-bottom: 4px;">'
                    f'<i class="bi bi-search" style="color: #697aa2;"></i> Live Smart Enrich Pre-Flight Plan'
                    f'</div>'
                    f'<div style="color: #475569; font-size: 12.5px;">'
                    f'Scanning current dataset detected <b>{len(missing_fields)} fields</b> with incomplete or missing records.'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

                if missing_fields:
                    badges_html = []
                    for f in missing_fields:
                        pct = field_stats[f]['pct']
                        cnt = field_stats[f]['count']
                        # Color coding based on severity of missingness
                        if pct >= 70:
                            # Red: High missingness (kept original)
                            bg_col = "#FEE2E2"
                            text_col = "#991B1B"
                            border_col = "#FCA5A5"
                        elif pct >= 10:
                            # Gray: Regular values (10% to 69.9%)
                            bg_col = "#F3F4F6"
                            text_col = "#374151"
                            border_col = "#E5E7EB"
                        else:
                            # Green: Excellent data density (0% to less than 10%)
                            bg_col = "#DCFCE7"
                            text_col = "#166534"
                            border_col = "#BBF7D0"

                        badges_html.append(
                            f"<div style='display: inline-flex; align-items: center; background: {bg_col}; border: 1px solid {border_col}; "
                            f"border-radius: 6px; padding: 4px 8px; margin: 3px; font-size: 12px; color: {text_col};'>"
                            f"<strong style='margin-right: 4px;'>{f}</strong>"
                            f"<span style='opacity: 0.85;'>({pct:.0f}% • {cnt} missing)</span>"
                            f"</div>"
                        )

                    st.markdown(
                        "<div style='margin-bottom: 12px;'>"
                        "<div style='font-size: 13px; font-weight: 700; color: #334155; margin-bottom: 6px;'><i class='bi bi-bullseye' style='color:#697aa2;'></i> Smart Enrich Will Target:</div>"
                        f"<div style='display: flex; flex-wrap: wrap; gap: 4px;'>{''.join(badges_html)}</div>"
                        "</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.success("All 20+ schema fields are currently 100% populated in memory!", icon=":material/check_circle:")

            enrich_target_fields = None
            is_ultimate_run = False
        
            # Primary Action Buttons: Stacked in sidebar, 5 columns in fullscreen
            if is_sidebar:
                b_c1, b_c2 = st.columns(2, gap="small")
                with b_c1:
                    if st.button(f"Smart Enrich ({len(missing_fields)})", icon=":material/auto_fix_high:", width="stretch", type="primary", disabled=len(missing_fields) == 0, key="btn_side_smart", help="Targets only missing fields."):
                        enrich_target_fields = missing_fields.copy()
                        is_ultimate_run = False
                    if st.button("Smart + Basic", icon=":material/auto_awesome:", width="stretch", key="btn_side_smart_basic", help="Missing fields + Basic 6."):
                        enrich_target_fields = list(set(missing_fields + basic_fields))
                        is_ultimate_run = False
                    if st.button("Authors Only", icon=":material/person_search:", width="stretch", key="btn_side_authors_only", help="Disambiguates and expands author initials (e.g. 'Kihlberg J' -> 'Jan Kihlberg') into full names via OpenAlex."):
                        enrich_target_fields = ['Author']
                        is_ultimate_run = False
                with b_c2:
                    if st.button("Basic (Core 6)", icon=":material/bolt:", width="stretch", key="btn_side_basic", help="Author, Year, Citations, Publisher, Journal, References."):
                        enrich_target_fields = basic_fields.copy()
                        is_ultimate_run = False
                    if st.button("Ultimate (All 21)", icon=":material/done_all:", width="stretch", key="btn_side_ultimate", help="Targets all fields across all 5 tiers."):
                        enrich_target_fields = all_possible_enrich_fields.copy()
                        is_ultimate_run = True
            else:
                c1, c2, c3, c4, c5 = st.columns(5, gap="small")
                with c1:
                    if st.button(f"Smart Enrich ({len(missing_fields)} Missing)", icon=":material/auto_fix_high:", width="stretch", type="primary", disabled=len(missing_fields) == 0, key="btn_main_smart", help="Targets only the fields detected as missing in the pre-flight plan above."):
                        enrich_target_fields = missing_fields.copy()
                        is_ultimate_run = False

                with c2:
                    if st.button("Basic Enrich (Core 6)", icon=":material/bolt:", width="stretch", key="btn_main_basic", help="Enriches foundational publishing metadata: Author, Year, Times Cited, Publisher, Journal, and References."):
                        enrich_target_fields = basic_fields.copy()
                        is_ultimate_run = False

                with c3:
                    smart_basic_combined = list(set(missing_fields + basic_fields))
                    if st.button("Smart + Basic Enrich", icon=":material/auto_awesome:", width="stretch", key="btn_main_smart_basic", help="Combines your detected missing fields with core publishing metadata."):
                        enrich_target_fields = smart_basic_combined
                        is_ultimate_run = False

                with c4:
                    if st.button("Authors Only (Full Names)", icon=":material/person_search:", width="stretch", key="btn_main_authors_only", help="Disambiguates and expands author initials (e.g. 'Kihlberg J' -> 'Jan Kihlberg') into full names via OpenAlex without modifying other metadata."):
                        enrich_target_fields = ['Author']
                        is_ultimate_run = False

                with c5:
                    if st.button("Smart + All (Ultimate)", icon=":material/done_all:", width="stretch", key="btn_main_ultimate", help="The ultimate button: targets all 21 fields across all 5 tiers, refreshes live citation counts, and resolves missing DOIs."):
                        enrich_target_fields = all_possible_enrich_fields.copy()
                        is_ultimate_run = True

            # Feature Clusters & Custom Selection
            st.markdown("<h4 style='font-size: 16px; font-weight: 700; color: #1E293B; margin-top: 20px;'><i class='bi bi-grid-3x3-gap-fill' style='color: #697aa2;'></i> Feature Clusters & Custom Field Selection</h4>", unsafe_allow_html=True)
            clusters = {
                "Identifier Discovery": ['DOI', 'OpenAlex ID', 'PMID'],
                "Author Disambiguation": ['Author'],
                "Basic Metadata": basic_fields,
                "English Normalization": ['Title', 'Abstract', 'Keywords', 'Concepts'],
                "Author Demographics": ['Affiliations', 'Country', 'Address'],
                "Conference & Venue": ['Location'],
                "Semantic Data": ['Abstract', 'Keywords', 'Concepts'],
                "Filters & Access": ['Document Type', 'Language', 'Open Access', 'ISSN'],
                "Funding Context": ['Funding']
            }
        
            multi_key = f"multi_{'side' if is_sidebar else 'main'}"
            if multi_key not in st.session_state:
                st.session_state[multi_key] = missing_fields.copy()

            # Quick cluster toggle buttons (responsive for sidebar vs fullscreen)
            if is_sidebar:
                st.caption("Quick Cluster Presets:")
                sb_r1_c1, sb_r1_c2 = st.columns(2, gap="small")
                with sb_r1_c1:
                    st.button("Select All", icon=":material/done_all:", width="stretch", key="sq_all", on_click=_set_multi_fields, args=(multi_key, all_possible_enrich_fields))
                    st.button("Authors (Full)", icon=":material/person_search:", width="stretch", key="sq_auth", on_click=_add_multi_fields, args=(multi_key, ['Author']))
                    st.button("Basic Metadata", icon=":material/add_circle:", width="stretch", key="sq_bas", on_click=_add_multi_fields, args=(multi_key, clusters["Basic Metadata"]))
                    st.button("Demographics", icon=":material/person_pin_circle:", width="stretch", key="sq_demo", help="Affiliations, Country, Address", on_click=_add_multi_fields, args=(multi_key, clusters["Author Demographics"]))
                    st.button("Semantic NLP", icon=":material/psychology:", width="stretch", key="sq_sem", on_click=_add_multi_fields, args=(multi_key, clusters["Semantic Data"]))

                with sb_r1_c2:
                    st.button("Clear All", icon=":material/delete_sweep:", width="stretch", key="sq_clr", on_click=_set_multi_fields, args=(multi_key, []))
                    st.button("English Texts", icon=":material/translate:", width="stretch", key="sq_eng", on_click=_add_multi_fields, args=(multi_key, clusters["English Normalization"]))
                    st.button("Conference Venue", icon=":material/place:", width="stretch", key="sq_venue", help="Location", on_click=_add_multi_fields, args=(multi_key, clusters["Conference & Venue"]))
                    st.button("Funding Context", icon=":material/payments:", width="stretch", key="sq_fund", on_click=_add_multi_fields, args=(multi_key, clusters["Funding Context"]))
            else:
                cl_cols = st.columns(9, gap="small")
                cl_cols[0].button("+ All", icon=":material/done_all:", width="stretch", key="mq_all", on_click=_set_multi_fields, args=(multi_key, all_possible_enrich_fields))
                cl_cols[1].button("+ Authors", icon=":material/person_search:", width="stretch", key="mq_auth", on_click=_add_multi_fields, args=(multi_key, ['Author']))
                cl_cols[2].button("+ English", icon=":material/translate:", width="stretch", key="mq_eng", on_click=_add_multi_fields, args=(multi_key, clusters["English Normalization"]))
                cl_cols[3].button("+ Basic", icon=":material/add:", width="stretch", key="mq_bas", on_click=_add_multi_fields, args=(multi_key, clusters["Basic Metadata"]))
                cl_cols[4].button("+ Demographics", icon=":material/person_pin_circle:", width="stretch", key="mq_demo", help="Author Demographics (Affiliations, Country, Address)", on_click=_add_multi_fields, args=(multi_key, clusters["Author Demographics"]))
                cl_cols[5].button("+ Venue", icon=":material/place:", width="stretch", key="mq_venue", help="Conference & Venue Location", on_click=_add_multi_fields, args=(multi_key, clusters["Conference & Venue"]))
                cl_cols[6].button("+ Semantic", icon=":material/psychology:", width="stretch", key="mq_sem", on_click=_add_multi_fields, args=(multi_key, clusters["Semantic Data"]))
                cl_cols[7].button("+ Funding", icon=":material/payments:", width="stretch", key="mq_fund", on_click=_add_multi_fields, args=(multi_key, clusters["Funding Context"]))
                cl_cols[8].button("Clear", icon=":material/delete_sweep:", width="stretch", key="mq_clr", on_click=_set_multi_fields, args=(multi_key, []))

            all_available_fields = list(set([field for sublist in clusters.values() for field in sublist]))
            fields_custom = st.multiselect("Selected fields to enrich:", options=all_available_fields, key=multi_key)
        
            if st.button("Run Selected Custom Clusters", icon=":material/play_arrow:", width="stretch", disabled=len(fields_custom) == 0, key=f"run_clusters_{'side' if is_sidebar else 'main'}"):
                enrich_target_fields = fields_custom
                is_ultimate_run = False

            # Full-width Execution Container below buttons & custom cluster selector
            render_enrichment_feedback()
            if enrich_target_fields is not None:
                st.markdown("<hr style='margin: 15px 0; border-color: #E2E8F0;'>", unsafe_allow_html=True)
                with st.spinner("Executing 5-Tier Multi-Tier Data Enrichment Engine..."):
                    df_processed, enrich_warnings, enrich_err = run_enrichment_for_ui(
                        master_df,
                        enrich_target_fields,
                        st.session_state.execution_logs,
                        file_manifest=st.session_state.file_manifest,
                        is_ultimate=is_ultimate_run,
                    )
                    if enrich_err:
                        render_enrichment_feedback()
                    elif enrich_warnings:
                        st.session_state.last_enrich_completed = True
                        st.toast("Enrichment saved with partial OpenAlex quota (fallbacks preserved).", icon=":material/warning:")
                        st.rerun()
                    else:
                        st.session_state.last_enrich_completed = True
                        st.toast("Multi-Tier Data Enrichment Complete!", icon=":material/check_circle:")
                        st.rerun()

    if tab_memory.open:
        with tab_memory:
            st.markdown("<h3 style='font-size: 19px; font-weight: 700; color: #1E293B;'><i class='bi bi-hdd-network-fill' style='color: #697aa2;'></i> Memory & Export Hub</h3>", unsafe_allow_html=True)
        
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Total Articles in Cluster", f"{num_master_rows:,}")
            m_col2.metric("Files Uploaded", num_loaded_files)
            m_col3.metric("Capacity Used", f"{(num_master_rows / MAX_ROWS):.1%}")

            if st.session_state.master_df is not None:
                # Display uploaded files log breakdown
                if st.session_state.file_manifest:
                    st.markdown("<div style='font-weight:700; margin-top:10px;'><i class='bi bi-folder-fill' style='color:#697aa2;'></i> Uploaded Files Log</div>", unsafe_allow_html=True)
                    manifest_df = pd.DataFrame([
                        {"File Name": fname, "Rows Contributed": rcount}
                        for fname, rcount in st.session_state.file_manifest.items()
                    ])
                    st.dataframe(manifest_df, width="stretch", hide_index=True, height=140)

                st.caption("Combined Dataset Preview:")
                from utils.formatters import sanitize_df_for_streamlit
                st.dataframe(sanitize_df_for_streamlit(st.session_state.master_df.head(5)), width="stretch", height=180)

                # Dataset Integrity & Deduplication Action
                d_col1, d_col2 = st.columns([0.7, 0.3], vertical_alignment="center")
                with d_col1:
                    st.markdown("<div style='font-weight:700; margin-top:10px;'><i class='bi bi-funnel-fill' style='color:#697aa2;'></i> Dataset Deduplication & Integrity</div>", unsafe_allow_html=True)
                    st.caption("Scan memory dataset for duplicate entries across DOIs, OpenAlex IDs, PMIDs, and normalized titles.")
                with d_col2:
                    if st.button("Deduplicate Dataset", icon=":material/cleaning_services:", width="stretch", key="btn_manual_dedup"):
                        t_dedup0 = time.time()
                        from core.deduplication import deduplicate_dataset
                        st.session_state.master_df, n_dups, new_dups = deduplicate_dataset(st.session_state.master_df, return_duplicates=True)
                        if 'prisma_duplicates' not in st.session_state:
                            st.session_state.prisma_duplicates = []
                        st.session_state.prisma_duplicates.extend(new_dups)
                        save_master_dataset(st.session_state.master_df)
                        _write_ingestion_dedup_audit_log(duration_sec=time.time() - t_dedup0)
                        if n_dups > 0:
                            st.success(f"Successfully consolidated and removed {n_dups} duplicate records!")
                        else:
                            st.info("No duplicate records found in the current dataset.")
                        st.rerun()

                st.divider()

                st.markdown("<div style='font-weight:700; margin-top:10px;'><i class='bi bi-download' style='color:#697aa2;'></i> Export Combined Cluster & Archive</div>", unsafe_allow_html=True)
                render_project_saved_notice("exports", "All file formats are automatically exported and archived into your active project folder on disk.")
            
                df_export = st.session_state.master_df
                excel_limits = check_excel_export_limits(df_export)
                if excel_limits["exceeds_max_rows"]:
                    st.warning(
                        f"Dataset has {excel_limits['row_count']:,} rows, exceeding Excel's limit of {EXCEL_MAX_ROWS:,} rows per worksheet. "
                        f"Excel (.xlsx) export is disabled; please use CSV export instead.",
                        icon=":material/warning:",
                    )
                elif excel_limits["exceeds_max_urls"]:
                    st.warning(
                        f"Dataset contains more than {EXCEL_MAX_URLS:,} URLs (exceeding Excel's {EXCEL_MAX_URLS:,} hyperlinks per worksheet limit). "
                        f"Excel (.xlsx) export will store URLs as plain text so the export completes smoothly without errors.",
                        icon=":material/warning:",
                    )

                ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6, gap="small")
            
                fn_csv = format_timestamped_filename("exported_data.csv")
                with ec1:
                    st.download_button(
                        "CSV", 
                        data=lambda df=df_export: generate_csv_bytes(df), 
                        file_name=fn_csv, 
                        mime="text/csv",
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_lazy,
                        args=("exports", "exported_data.csv", generate_csv_bytes, df_export),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )
            
                fn_xlsx = format_timestamped_filename("exported_data.xlsx")
                with ec2:
                    st.download_button(
                        "Excel", 
                        data=lambda df=df_export: generate_excel_bytes(df), 
                        file_name=fn_xlsx, 
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/download:", 
                        width="stretch",
                        disabled=excel_limits["exceeds_max_rows"],
                        on_click=_save_export_lazy,
                        args=("exports", "exported_data.xlsx", generate_excel_bytes, df_export),
                        help=(
                            f"Disabled: exceeds Excel's {EXCEL_MAX_ROWS:,} row limit"
                            if excel_limits["exceeds_max_rows"]
                            else f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                        ),
                    )
            
                fn_ris = format_timestamped_filename("exported_data.ris")
                with ec3:
                    st.download_button(
                        "RIS", 
                        data=lambda df=df_export: generate_ris_bytes(df), 
                        file_name=fn_ris, 
                        mime="application/x-research-info-systems",
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_lazy,
                        args=("exports", "exported_data.ris", generate_ris_bytes, df_export),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )
            
                fn_bib = format_timestamped_filename("exported_data.bib")
                with ec4:
                    st.download_button(
                        "BibTeX", 
                        data=lambda df=df_export: generate_bib_bytes(df), 
                        file_name=fn_bib, 
                        mime="text/plain",
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_lazy,
                        args=("exports", "exported_data.bib", generate_bib_bytes, df_export),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )
            
                fn_nbib = format_timestamped_filename("exported_data.nbib")
                with ec5:
                    st.download_button(
                        "NBIB", 
                        data=lambda df=df_export: generate_nbib_bytes(df), 
                        file_name=fn_nbib, 
                        mime="text/plain",
                        icon=":material/download:", 
                        width="stretch",
                        on_click=_save_export_lazy,
                        args=("exports", "exported_data.nbib", generate_nbib_bytes, df_export),
                        help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                    )

                with ec6:
                    if st.button("Open Folder", icon=":material/folder_open:", width="stretch", key="btn_open_core_export_folder", help="Opens active project exports folder"):
                        open_project_folder("exports")

                if st.button("Wipe Memory / Clear All Files", icon=":material/delete_forever:", type="primary", width="stretch"):
                    st.session_state.clear()
                    st.session_state.master_df = None
                    st.session_state.fullscreen_core = True
                    st.session_state.active_project_name = "Default_Project"
                    st.session_state.loaded_files = []
                    st.session_state.file_manifest = {}
                    st.toast("Memory wiped & project workspace closed. Session restarted cleanly.", icon=":material/cleaning_services:")
                    st.rerun()

            st.divider()
            exp_audit = st.expander("Detailed Ingestion, Deduplication & Enrichment Audit Logs", expanded=False, on_change="rerun")
            if exp_audit.open:
                with exp_audit:
                    if st.session_state.get("last_ingestion_report"):
                        fn_ing_audit = format_timestamped_filename("ingestion_deduplication.log")
                        st.download_button(
                            "Download Ingestion & 4-Stage Deduplication Audit Log (.log)",
                            data=st.session_state.last_ingestion_report,
                            file_name=fn_ing_audit,
                            mime="text/plain",
                            width="stretch",
                            key="btn_dl_ing_dedup_log",
                        )
                        exp_ing_prev = st.expander("Preview Ingestion & Deduplication Audit Log", expanded=False, on_change="rerun")
                        if exp_ing_prev.open:
                            with exp_ing_prev:
                                st.code(st.session_state.last_ingestion_report, language="text")

                    if st.session_state.get('last_doi_summary_line'):
                        st.markdown(
                            f'<div style="background-color: #F0FDF4; border: 1px solid #BBF7D0; border-left: 4px solid #16A34A; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 13.5px; color: #166534; font-weight: 600;">'
                            f'<i class="bi bi-fingerprint" style="margin-right: 4px;"></i> {st.session_state["last_doi_summary_line"]}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                    if "last_enrichment_report" in st.session_state and st.session_state.last_enrichment_report:
                        st.info(
                            "💡 **API & Work Verification Guide:**\n"
                            "- **OpenAlex Work IDs** (`W...`): Open `https://openalex.org/works/<ID>` directly in your browser. (Searching raw 'W...' in openalex.org search box only searches article title text, not the ID database).\n"
                            "- **Crossref Works**: Crossref uses DOIs as primary identifiers. You can inspect Crossref's raw JSON response at `https://api.crossref.org/works/<DOI>` or the paper via `https://doi.org/<DOI>`."
                        )
                        fn_audit = format_timestamped_filename("enrichment_audit.log")
                        st.download_button(
                            "Download Full Enrichment Audit Log (.log)",
                            data=st.session_state.last_enrichment_report,
                            file_name=fn_audit,
                            mime="text/plain",
                            width="stretch"
                        )
                        st.code(st.session_state.last_enrichment_report, language="text")

                    # Granular per-record events log
                    exec_logs = st.session_state.get('execution_logs', [])
                    if exec_logs:
                        non_audit_logs = [l for l in exec_logs if not (isinstance(l, str) and "======" in l)]
                        if non_audit_logs:
                            exp_events = st.expander(f"Granular Step-by-Step Event Log ({len(non_audit_logs):,} events)", expanded=False, on_change="rerun")
                            if exp_events.open:
                                with exp_events:
                                    for log in non_audit_logs:
                                        st.markdown(f"**>** `{log}`")
                    elif not st.session_state.get('last_enrichment_report') and not st.session_state.get('last_ingestion_report'):
                        st.caption("No execution logs recorded yet.")