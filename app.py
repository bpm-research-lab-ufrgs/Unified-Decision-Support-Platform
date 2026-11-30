import os
# Suppress noisy ML backend warnings (oneDNN floating-point notices, TF C++ logs, HF Hub warnings)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*google.generativeai.*")
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")
warnings.filterwarnings("ignore", message=".*tf.reset_default_graph.*")
warnings.filterwarnings("ignore", message=".*oneDNN.*")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import streamlit as st
import pandas as pd
import base64

from core.main import show as show_data_prep
from dashboard.main import show as show_dashboard
from utils.style import apply_custom_css

st.set_page_config(page_title="Editorial Decision Support", layout="wide", initial_sidebar_state="expanded")
apply_custom_css()

@st.cache_data(show_spinner=False)
def get_sidebar_logo_html():
    logo_path = os.path.join("utils", "cropped-logo-300x86.png")
    logo2_path = os.path.join("utils", "Logo_UFRGS.png")
    
    encoded_bpm = ""
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            encoded_bpm = base64.b64encode(f.read()).decode("utf-8")
            
    encoded_ufrgs = ""
    if os.path.exists(logo2_path):
        with open(logo2_path, "rb") as f:
            encoded_ufrgs = base64.b64encode(f.read()).decode("utf-8")
            
    if encoded_bpm and encoded_ufrgs:
        return f'''
        <div style="display: flex; justify-content: center; align-items: center; gap: 20px; padding: 10px 0 16px 0;">
            <a href="https://www.ufrgs.br/bpmlab/" target="_blank" rel="noopener noreferrer" style="display: flex; align-items: center; justify-content: center; text-decoration: none;">
                <img src="data:image/png;base64,{encoded_bpm}" alt="BPM Research Lab Logo" style="max-height: 54px; max-width: 190px; width: auto; object-fit: contain; cursor: pointer; transition: transform 0.2s ease-in-out;" onmouseover="this.style.transform='scale(1.05)'" onmouseout="this.style.transform='scale(1.0)'" />
            </a>
            <a href="https://www.ufrgs.br/site/" target="_blank" rel="noopener noreferrer" style="display: flex; align-items: center; justify-content: center; text-decoration: none;">
                <img src="data:image/png;base64,{encoded_ufrgs}" alt="UFRGS Logo" style="max-height: 94px; max-width: 125px; width: auto; object-fit: contain; cursor: pointer; transition: transform 0.2s ease-in-out;" onmouseover="this.style.transform='scale(1.05)'" onmouseout="this.style.transform='scale(1.0)'" />
            </a>
        </div>
        '''
    elif encoded_bpm:
        return f'''
        <div style="text-align: center; padding: 5px 0 12px 0;">
            <a href="https://www.ufrgs.br/bpmlab/" target="_blank" rel="noopener noreferrer" style="text-decoration: none; display: inline-block;">
                <img src="data:image/png;base64,{encoded_bpm}" alt="BPM Research Lab Logo" style="max-width: 230px; width: 85%; height: auto; cursor: pointer; transition: transform 0.2s ease-in-out;" onmouseover="this.style.transform='scale(1.04)'" onmouseout="this.style.transform='scale(1.0)'" />
            </a>
        </div>
        '''
    return '''
    <div style="text-align: center; padding: 5px 0 12px 0;">
        <a href="https://www.ufrgs.br/bpmlab/" target="_blank" rel="noopener noreferrer" style="text-decoration: none; font-size: 18px; font-weight: 700; color: #697aa2;">
            ⚙️ BPM Research Lab
        </a>
    </div>
    '''

# --- STATE MANAGEMENT ---
if 'master_df' not in st.session_state:
    st.session_state.master_df = None
if 'fullscreen_core' not in st.session_state:
    st.session_state.fullscreen_core = True

has_data = st.session_state.master_df is not None

# --- ROUTING LOGIC ---
if not has_data or st.session_state.fullscreen_core:
    # 1. INITIAL STATE: Fullscreen Data Prep
    if has_data:
        # If they have data but forced fullscreen, let them return
        if st.button("Return to Analysis Workspace", icon=":material/arrow_back:"):
            st.session_state.fullscreen_core = False
            st.rerun()
            
    show_data_prep(is_sidebar=False)

else:
    # 2. LOADED STATE: Unified Professional Sidebar
    with st.sidebar:
        # --- RESEARCH GROUP LOGO ---
        st.markdown(get_sidebar_logo_html(), unsafe_allow_html=True)
        
        # --- ACTIVE PROJECT WORKSPACE BADGE ---
        from utils.project_manager import get_active_project_name, open_project_folder
        current_proj = get_active_project_name()
        st.markdown(f"""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #697aa2; border-radius: 6px; padding: 8px 12px; margin-bottom: 8px;">
            <div style="font-size: 10.5px; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px;">Active Project</div>
            <div style="font-size: 13.5px; font-weight: 700; color: #1E293B; margin-top: 1px; word-break: break-all;">📁 {current_proj}</div>
            <div style="font-size: 10.5px; color: #94A3B8; margin-top: 1px;">Projects/{current_proj}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Active Project Quick Actions
        p_act1, p_act2 = st.columns(2, gap="small")
        with p_act1:
            if st.button("Open Folder", icon=":material/folder:", width="stretch", key="sidebar_open_proj_folder_btn", help="Opens the project folder in your local file explorer"):
                open_project_folder()
        with p_act2:
            if st.button("Close Project", icon=":material/logout:", width="stretch", key="sidebar_close_proj_btn", help="Closes current project and returns to Data Prep to start or resume another"):
                st.session_state.clear()
                st.session_state.master_df = None
                st.session_state.fullscreen_core = True
                st.session_state.active_project_name = "Default_Project"
                st.toast("Project closed. Returned to Data Prep workspace.", icon="🚪")
                st.rerun()
        st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

        # --- PROFILE MODE BUTTONS ---
        st.markdown('<div style="font-size:12px; color:#64748B; font-weight:600; margin-bottom:6px;"><i class="bi bi-person-badge"></i> PROFILE CONTEXT</div>', unsafe_allow_html=True)
        if "profile" not in st.session_state:
            st.session_state.profile = "ALL"
            
        p_c1, p_c2, p_c3 = st.columns(3, gap="small")
        if p_c1.button("All", icon=":material/public:", type="primary" if st.session_state.profile == "ALL" else "secondary", width="stretch"):
            st.session_state.profile = "ALL"
            st.rerun()
        if p_c2.button("Research", icon=":material/science:", type="primary" if st.session_state.profile == "RESEARCHER" else "secondary", width="stretch"):
            st.session_state.profile = "RESEARCHER"
            st.rerun()
        if p_c3.button("Editorial", icon=":material/newspaper:", type="primary" if st.session_state.profile == "EDITORIAL" else "secondary", width="stretch"):
            st.session_state.profile = "EDITORIAL"
            st.rerun()

        profile = st.session_state.profile
        st.divider()

        # --- 2-COLUMN NAVIGATION GRID ---
        st.markdown('<div style="font-size:12px; color:#64748B; font-weight:600; margin-bottom:6px;"><i class="bi bi-compass"></i> NAVIGATION MENU</div>', unsafe_allow_html=True)
        if "current_page" not in st.session_state: 
            st.session_state.current_page = "Articles Explorer"

        # Collect all valid pages based on user profile permissions
        all_allowed_pages = ["Articles Explorer", "Main Dashboard"]

        if profile in ["ALL", "RESEARCHER"]:
            all_allowed_pages.extend(["Co-citation Networks", "PRISMA Assistant"])

        all_allowed_pages.extend([
            "Thematic Stratification", 
            "Thematic Flow", 
            "Demographics", 
            "Gender Mapping"
        ])

        # Mathematically split the list exactly in half
        midpoint = (len_pages := len(all_allowed_pages)) // 2 + (len_pages % 2)

        pages_left = all_allowed_pages[:midpoint]
        pages_right = all_allowed_pages[midpoint:]

        n_col1, n_col2 = st.columns(2, gap="small")
        with n_col1:
            for p_name in pages_left:
                is_active = st.session_state.current_page == p_name
                if st.button(
                    p_name, 
                    key=f"nav_l_{p_name}", 
                    type="primary" if is_active else "secondary", 
                    width="stretch"
                ):
                    st.session_state.current_page = p_name
                    st.rerun()

        with n_col2:
            for p_name in pages_right:
                is_active = st.session_state.current_page == p_name
                if st.button(
                    p_name, 
                    key=f"nav_r_{p_name}", 
                    type="primary" if is_active else "secondary", 
                    width="stretch"
                ):
                    st.session_state.current_page = p_name
                    st.rerun()

        page = st.session_state.current_page
        st.divider()

        # --- CORE DATA PREP & CLUSTER HUB ---
        with st.expander("Core Data Prep & Cluster Memory", expanded=False, icon=":material/database:"):
            if st.checkbox("Activate Sidebar Data Prep", value=False, key="load_sidebar_prep", help="Load file intake & cluster memory tools in the sidebar"):
                show_data_prep(is_sidebar=True)
            else:
                st.caption("Data Prep tools are paused to maximize analysis performance.")
                if st.button("Open Fullscreen Data Prep", icon=":material/fullscreen:", width="stretch", key="btn_open_fs_prep"):
                    st.session_state.fullscreen_core = True
                    st.rerun()

        st.divider()

        # --- FULLSCREEN BUTTON AT THE VERY END ---
        if st.button("Expand Data Prep Fullscreen", icon=":material/fullscreen:", width="stretch", key="btn_expand_dp_fullscreen"):
            st.session_state.fullscreen_core = True
            st.rerun()

    # --- NO-AUTHOR ARTICLES & FOCUS MODE DATA INTERCEPTION ---
    if 'focus_topics' not in st.session_state:
        st.session_state.focus_topics = []

    import importlib
    import utils.author_utils as _au
    if not hasattr(_au, "has_no_authors") or not hasattr(_au, "get_no_authors_mask"):
        _au = importlib.reload(_au)
    author_has_initials = _au.author_has_initials
    has_no_authors = _au.has_no_authors
    get_no_authors_mask = _au.get_no_authors_mask

    import utils.project_manager as pm
    if not hasattr(pm, "is_hide_no_authors_enabled"):
        pm = importlib.reload(pm)

    @st.cache_data(max_entries=5, show_spinner=False)
    def _cached_no_authors_mask(df_subset: pd.DataFrame) -> pd.Series:
        return get_no_authors_mask(df_subset)

    master_df_ref = st.session_state.master_df
    author_slice = master_df_ref[["Author"]] if "Author" in master_df_ref.columns else master_df_ref
    no_auth_mask = _cached_no_authors_mask(author_slice)
    st.session_state.no_authors_total_count = int(no_auth_mask.sum())

    working_df = master_df_ref
    if pm.is_hide_no_authors_enabled() and st.session_state.no_authors_total_count > 0:
        working_df = working_df.loc[~no_auth_mask.reindex(working_df.index, fill_value=False)]

    is_focused = len(st.session_state.focus_topics) > 0

    if is_focused and 'unified_topic' in working_df.columns:
        working_df = working_df[working_df['unified_topic'].isin(st.session_state.focus_topics)]

    # Make working_df available in session state for modules that hardcode session_state calls
    st.session_state.working_df = working_df

    # --- FOCUS MODE UI BANNER ---
    if is_focused:
        with st.sidebar:
            st.error("GLOBAL FOCUS MODE ACTIVE")
            
            # Fetch AI Names for the banner
            topic_names = []
            for t in st.session_state.focus_topics:
                name = st.session_state.topic_names.get(t, {}).get('name', f'Topic {t}') if 'topic_names' in st.session_state else f'Topic {t}'
                topic_names.append(name)
                
            st.caption(f"Isolating analysis to: **{', '.join(topic_names)}**")
            if st.button("Clear Focus (Return to Full Data)", icon=":material/close:", width="stretch", type="primary"):
                st.session_state.focus_topics = []
                st.rerun()

    # --- UNSTANDARDIZED AUTHORS SIDEBAR ADVISORY ---
    if 'Author' in working_df.columns:
        is_author_standardization_dismissed = pm.is_author_standardization_dismissed
        set_author_standardization_dismissed = pm.set_author_standardization_dismissed
        
        dismissed = is_author_standardization_dismissed()
        if not dismissed:
            # Fast cached check in session state so we don't re-iterate on every rerun
            if 'has_unstandardized_authors' not in st.session_state or st.session_state.get('last_master_df_len') != len(working_df):
                sample_series = working_df['Author'].dropna()
                has_inits = any((not has_no_authors(a)) and author_has_initials(str(a)) for a in sample_series.head(40))
                st.session_state.has_unstandardized_authors = has_inits
                st.session_state.last_master_df_len = len(working_df)
            
            if st.session_state.get('has_unstandardized_authors', False):
                with st.sidebar:
                    st.markdown("""
                    <div style="background-color: #FEF3C7; border: 1px solid #FDE68A; border-left: 4px solid #D97706; padding: 10px 12px; border-radius: 6px; margin-top: 10px; margin-bottom: 8px; font-size: 12px; color: #92400E;">
                        <b>⚠️ Author Initials / Non-Latin Scripts:</b><br>
                        Authors formatted with initials or non-Latin scripts can be standardized to Western full names via OpenAlex.
                    </div>
                    """, unsafe_allow_html=True)
                    col_sb_std, col_sb_dis = st.columns([3, 2])
                    with col_sb_std:
                        if st.button("Standardize", icon=":material/person_search:", width="stretch", key="sb_btn_standardize_authors", help="Expands author initials into full names across the dataset via OpenAlex."):
                            from core.enrichment import run_enrichment_for_ui
                            with st.spinner("Standardizing author names with OpenAlex..."):
                                proc_df, enrich_warnings, enrich_err = run_enrichment_for_ui(
                                    st.session_state.master_df,
                                    ['Author'],
                                    st.session_state.get('execution_logs', []),
                                    file_manifest=st.session_state.get('file_manifest', {}),
                                    is_ultimate=False,
                                )
                                if enrich_err:
                                    st.sidebar.error(f"Author standardization failed: {enrich_err}")
                                else:
                                    if not enrich_warnings:
                                        st.session_state.has_unstandardized_authors = False
                                        set_author_standardization_dismissed(True)
                                        st.toast("Author names standardized to full names!", icon="🎉")
                                    else:
                                        st.toast("Partial author standardization saved (OpenAlex quota reached).", icon="⚠️")
                                    st.rerun()
                    with col_sb_dis:
                        if st.button("Dismiss", icon=":material/close:", width="stretch", key="sb_btn_dismiss_authors", help="Dismiss this warning for this project."):
                            set_author_standardization_dismissed(True)
                            st.session_state.has_unstandardized_authors = False
                            st.rerun()

    def _import_if_stale(module_name: str):
        _mod = importlib.import_module(module_name)
        _path = getattr(_mod, "__file__", None)
        if _path and os.path.exists(_path):
            _mtime = os.path.getmtime(_path)
            if getattr(_mod, "_loaded_mtime", None) != _mtime:
                _mod = importlib.reload(_mod)
                _mod._loaded_mtime = _mtime
        return _mod

    def _import_fresh_topic_module(module_name: str):
        for _sub_name in (
            "lib.topic_modeling.ensemble",
            "lib.topic_modeling.alignment",
            "lib.topic_modeling.metrics",
            "lib.topic_modeling.genai",
            "lib.topic_modeling",
            module_name,
        ):
            _mod = importlib.import_module(_sub_name)
            importlib.reload(_mod)
        return importlib.import_module(module_name)

    # --- MAIN WORKSPACE CONTENT ROUTING ---
    if page == "Articles Explorer":
        _import_if_stale("dashboard.articles_explorer").show(working_df)
    elif page == "Main Dashboard":
        show_dashboard(profile)
    elif page == "Co-citation Networks":
        _import_if_stale("features.network_topology").show(working_df)
    elif page == "Thematic Stratification":
        _import_fresh_topic_module("features.thematic_stratification").show(working_df)
    elif page == "Thematic Flow":
        _import_fresh_topic_module("features.thematic_flow").show(working_df)
    elif page == "PRISMA Assistant":
        _import_if_stale("features.prisma_assistant").show(working_df)
    elif page == "Demographics":
        _import_if_stale("features.demographics").show(working_df)
    elif page == "Gender Mapping":
        _import_if_stale("features.gender").show(working_df)
    else:
        st.info(f"🏗️ The module for **{page}** is currently under construction.")
        
        # Add Placeholder Mathematical Foundation Expanders
        with st.expander("📐 Mathematical & Methodological Foundation"):
            if page == "Endogeneity Index":
                st.markdown("""
                **Endogeneity in Bibliometric Citations**
                Measures systemic bias (e.g., self-citation cartels, institutional incest).
                *   Utilizes econometric techniques like **Instrumental Variables (IV)** or **Two-Stage Least Squares (2SLS)**.
                *   $$ Y_i = \\beta_0 + \\beta_1 X_i + \\beta_2 W_i + u_i $$ where $X_i$ is potentially endogenous.
                """)
            elif page in ["Geographic Mapping", "Gender Mapping"]:
                st.markdown("""
                **Spatial Autocorrelation & Demographic Inference**
                *   **Moran's I** for spatial clustering: $$ I = \\frac{N}{W} \\frac{\\sum_i \\sum_j w_{ij}(x_i - \\bar{x})(x_j - \\bar{x})}{\\sum_i (x_i - \\bar{x})^2} $$
                *   **Gender Inference Confidence Scoring**: Probabilistic name matching algorithms (e.g. naive Bayes on historical census data).
                """)
            elif page == "PRISMA Assistant":
                st.markdown("""
                **Vector Space Matching**
                Uses **Cosine Similarity** on TF-IDF or BM25 vector representations to match abstracts with appropriate peer reviewers or to automate PRISMA screening steps.
                *   $$ \\text{sim}(A, B) = \\cos(\\theta) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|} $$
                """)
            else:
                st.markdown("Mathematical specifications for this module are still being formalized.")