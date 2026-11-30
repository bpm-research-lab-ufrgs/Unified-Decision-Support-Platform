import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import nltk
from nltk.corpus import stopwords
import string
from lib.topic_modeling.ensemble import parse_boolean_theme_query
from lib.topic_modeling.alignment import calculate_inclusion_index, calculate_weighted_lexical_similarity

def preprocess_text(texts, extra_stopwords=None):
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        
    stop_words = set(stopwords.words("english")).union(set(stopwords.words("portuguese")))
    custom_stopwords = {"sobre", "estudo", "uso", "artigo", "paper", "study", "using", "results", "analysis"}
    stop_words = stop_words.union(custom_stopwords)
    if extra_stopwords:
        for sw in extra_stopwords:
            for tok in str(sw).lower().split():
                stop_words.add(tok.strip())
    
    processed = []
    for text in texts:
        if pd.isna(text):
            processed.append("")
            continue
        text = str(text).lower().translate(str.maketrans('', '', string.punctuation))
        tokens = [w for w in text.split() if w.isalpha() and w not in stop_words and len(w) > 2]
        processed.append(" ".join(tokens))
    return processed

def run_nmf(docs, n_topics=5, n_top_words=25, random_state=42, titles=None):
    """
    Extracts period-specific topics via Non-Negative Matrix Factorization (Lee & Seung, 1999)
    using deterministic Nonnegative Double Singular Value Decomposition with average fill
    (init='nndsvda', Boutsidis & Gallopoulos, 2008, Pattern Recognition) to eliminate
    random initialization variance and accelerate convergence on sparse TF-IDF matrices.
    Also extracts normalized basis keyword weights and top-3 medoid paper titles per topic.
    """
    min_df = 2 if len(docs) > 2 else 1
    max_df = 0.95 if len(docs) > 5 else 1.0
    vectorizer = TfidfVectorizer(max_df=max_df, min_df=min_df, ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(docs)
    
    nmf = NMF(n_components=n_topics, random_state=int(random_state), init='nndsvda', max_iter=200)
    nmf.fit(tfidf)
    
    feature_names = vectorizer.get_feature_names_out()
    
    topics_words = []
    topics_weighted_words = []
    for topic_idx, topic in enumerate(nmf.components_):
        top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
        top_features = [str(feature_names[i]) for i in top_features_ind]
        max_w = float(topic[top_features_ind[0]]) if len(top_features_ind) > 0 and topic[top_features_ind[0]] > 0 else 1.0
        weighted_pairs = [
            (str(feature_names[i]), round(float(topic[i]) / max_w, 4))
            for i in top_features_ind
        ]
        topics_words.append(top_features)
        topics_weighted_words.append(weighted_pairs)
        
    # Get document assignments, volumes, and top-3 medoid titles per topic
    doc_topic_matrix = nmf.transform(tfidf)
    doc_assignments = doc_topic_matrix.argmax(axis=1)
    
    topic_volumes = [0] * n_topics
    for t in doc_assignments:
        topic_volumes[t] += 1

    topic_medoids = []
    for t_idx in range(n_topics):
        if titles is not None and len(titles) == len(docs):
            col_scores = doc_topic_matrix[:, t_idx]
            assigned_mask = np.where(doc_assignments == t_idx)[0]
            cand_idx = assigned_mask if len(assigned_mask) > 0 else np.arange(len(docs))
            top_doc_idx = cand_idx[np.argsort(col_scores[cand_idx])[::-1][:3]]
            med_list = [str(titles[i]).strip() for i in top_doc_idx if str(titles[i]).strip() and str(titles[i]).lower() != 'nan']
            topic_medoids.append(med_list)
        else:
            topic_medoids.append([])
        
    return topics_words, topic_volumes, topics_weighted_words, topic_medoids

def calculate_jaccard(list1, list2):
    set1, set2 = set(list1), set(list2)
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def calculate_evolution_similarity(words1, words2, weights1=None, weights2=None, metric_mode="hybrid"):
    """
    Computes longitudinal topic continuity between Era T and Era T+1 grounded in:
      - Cobo et al. (2011, Journal of Informetrics, Eq. 4): Inclusion Index
      - Greene, O'Callaghan, & Cunningham (2014, ECML-PKDD): top-term Jaccard overlap for topic matching
      - Webber et al. (2010): rank/weight-aware overlap
    """
    if metric_mode == "jaccard":
        return calculate_jaccard(words1, words2)
    elif metric_mode == "inclusion":
        return calculate_inclusion_index(words1, words2)
    else:
        return calculate_weighted_lexical_similarity(words1, words2, weights1, weights2)

from lib.topic_modeling.genai import (
    generate_batch_topic_names,
    get_last_genai_error,
    clear_last_genai_error,
    render_genai_error_card
)
from utils.exports import _download_button, render_project_saved_notice, _save_export_on_click
from utils.project_manager import format_timestamped_filename, save_project_file, open_project_folder, get_active_project_name

def show(df):
    st.markdown("<h2 style='font-size: 24px; font-weight: 700; color: #1E293B;'><i class='bi bi-bezier2' style='color: #697aa2;'></i> Thematic Flow (Trend Spotting)</h2>", unsafe_allow_html=True)
    st.markdown("Map how topics are born, merge, split, or decline across specific time eras using a Sankey diagram.")

    # Display the mathematical foundation
    with st.expander("📐 Mathematical & Methodological Foundation"):
        st.markdown("""
        **Thematic Evolution (Sankey Diagram)**
        This module tracks the evolution of topics across temporal eras by performing independent clustering on temporal slices of the corpus.
        
        *   **Time Slicing & Clustering**: The corpus is divided into sequential periods based on user-defined cutoff years. Within each period, **Non-Negative Matrix Factorization (NMF)** is applied to the TF-IDF representation of the documents to extract a fixed number of topics. NMF is highly efficient and naturally extracts parts-based semantic representations.
        *   **Evolution Tracking (Links)**: To map how topics split, merge, or continue, we compare the top weighted keywords (up to 25, from the NMF basis matrix $H$) of every topic in Era $T$ and Era $T+1$ with a hybrid score: 55% relevance-weighted Jaccard and 45% Inclusion Index (Cobo et al., 2011).
        $$ S_{flow}(A, B) = 0.55\\,J_w(A, B) + 0.45\\,\\frac{|A \\cap B|}{\\min(|A|, |B|)} $$
        If the score reaches the user-defined threshold (default 0.12, an engineering choice), a directed link is drawn. The thickness of the link is proportional to the similarity multiplied by the document volume of the source topic.
        *   **Interpretation**: 
            *   **Merges**: Multiple topics in Era $T$ linking to a single topic in Era $T+1$.
            *   **Splits**: A single topic in Era $T$ linking to multiple topics in Era $T+1$.
            *   **Declines**: A topic in Era $T$ with no links to Era $T+1$ (dies out).
        """)

    if df is None or df.empty:
        st.warning("Please load data in the Core Data Prep hub first.")
        return
        
    if "Publication Year" not in df.columns:
        st.error("Missing 'Publication Year' column required for temporal analysis.")
        return

    # --- Flow Resume / Upload Section ---
    with st.expander("📂 Resume Work: Upload Saved Flow Project (.json)", expanded=False):
        uploaded_flow_file = st.file_uploader(
            "Upload a previously exported Flow Project JSON file", 
            type=["json"], 
            key="upload_thematic_flow_json",
            help="Restores eras, topics, keywords, connection links, and GenAI labels without needing to re-run clustering."
        )
        if uploaded_flow_file is not None:
            file_id = f"{uploaded_flow_file.name}_{uploaded_flow_file.size}"
            if st.session_state.get("_last_restored_flow_file") != file_id:
                try:
                    flow_payload = json.loads(uploaded_flow_file.read().decode("utf-8"))
                    required_keys = ['nodes', 'links_source', 'links_target', 'links_value', 'links_color', 'links_records']
                    if all(k in flow_payload for k in required_keys):
                        colors = ['#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']
                        if 'node_colors' not in flow_payload or not flow_payload['node_colors']:
                            flow_payload['node_colors'] = [colors[i % len(colors)] for i in range(len(flow_payload['nodes']))]
                        if 'genai_labels' not in flow_payload:
                            flow_payload['genai_labels'] = {}

                        st.session_state.thematic_flow_data = flow_payload
                        st.session_state._last_restored_flow_file = file_id
                        st.toast(f"Restored flow project with {len(flow_payload['nodes'])} topics!", icon="🎉")
                        st.rerun()
                    else:
                        st.error("Invalid Flow Project JSON: missing required node/link structures.")
                except Exception as e:
                    st.error(f"Error parsing Flow Project file: {e}")
            else:
                flow_nodes = st.session_state.get('thematic_flow_data', {}).get('nodes', [])
                num_eras = len(set(n['era_name'] for n in flow_nodes)) if flow_nodes else 0
                st.success(f"Flow project loaded from `{uploaded_flow_file.name}` ({len(flow_nodes)} topics across {num_eras} eras).")
        else:
            st.session_state.pop("_last_restored_flow_file", None)
        
    df = df.copy()
    # Extract 4-digit year starting with 18, 19, or 20 from strings like "20260721" or "2026-07-21"
    df["Publication Year"] = df["Publication Year"].astype(str).str.extract(r'((?:18|19|20)\d{2})')[0]
    df["Publication Year"] = pd.to_numeric(df["Publication Year"], errors="coerce")
    df = df.dropna(subset=["Publication Year"])
    
    if df.empty:
        st.error("No valid publication years found in dataset.")
        return
        
    min_year = int(df["Publication Year"].min())
    max_year = int(df["Publication Year"].max())

    potential_cols = ["Title", "Abstract", "Keywords", "Concepts"]
    extra_candidates = [
        c for c in df.columns 
        if c not in potential_cols and any(k in c.lower() for k in ['abstract', 'keyword', 'summary', 'resumo', 'description', 'concept'])
    ]
    all_candidate_cols = potential_cols + extra_candidates
    available_cols = [c for c in all_candidate_cols if c in df.columns]

    # Find which columns are actually populated
    populated_cols = [
        c for c in available_cols
        if df[c].apply(lambda x: pd.notna(x) and str(x).strip() != '' and str(x).strip().lower() not in ('nan', '<na>', 'none', 'null')).sum() > 0
    ]

    with st.expander("⚙️ Configuration", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            default_candidates = [c for c in available_cols if c in populated_cols]
            if not default_candidates:
                default_candidates = available_cols
            text_cols = st.multiselect(
                "Text Fields to Analyze",
                available_cols,
                default=default_candidates,
                help="Select text fields to analyze. All detected fields (Title, Abstract, Keywords, Concepts) are enabled by default and can be toggled."
            )
            
            topic_strategy = st.radio(
                "Number of Topics per Era", 
                ["Automatic (Based on volume)", "Fixed Number"]
            )
            
            if topic_strategy == "Fixed Number":
                n_topics_fixed = st.slider("Topics per Era", 3, 20, 5)
            else:
                n_topics_fixed = "auto"
                st.caption("Automatically determines the optimal number of topics based on the density and volume of documents in each era.")
        with col2:
            st.write(f"Data spans **{min_year}** to **{max_year}**.")
            slicing_strategy = st.radio(
                "Time Slicing Strategy", 
                ["Automatic (Balanced Document Volume)", "Automatic (Equal Time Intervals)", "Custom Cutoffs"]
            )
            
            if slicing_strategy == "Custom Cutoffs":
                default_cutoff = str(min_year + (max_year - min_year) // 2) if max_year > min_year else ""
                cutoffs_str = st.text_input("Enter Cutoff Years (comma-separated)", value=default_cutoff, help="Example: 1970, 1980 will create 3 eras")
            else:
                era_strategy = st.radio("Number of Eras", ["Automatic (Based on timespan)", "Fixed Number"])
                if era_strategy == "Fixed Number":
                    n_eras_fixed = st.slider("Number of Eras", 2, 10, 3)
                else:
                    n_eras_fixed = "auto"
                    st.caption("Automatically determines the optimal number of eras based on the total timespan of the dataset.")
                
            similarity_threshold = st.slider(
                "Link Similarity Threshold",
                0.0, 1.0, 0.12, 0.01,
                help="Minimum weighted lexical/inclusion similarity required to draw a longitudinal link between eras (overlap measures per Cobo et al., 2011 and Greene et al., 2014). The 0.12 default is an engineering choice, not a literature value. Default: 0.12."
            )

        with st.expander("🔬 Advanced Flow & Global Theme Settings (Optional)", expanded=False):
            f_adv1, f_adv2 = st.columns(2)
            with f_adv1:
                flow_random_seed = st.number_input(
                    "NMF Random Seed (Reproducibility)",
                    min_value=0, max_value=999999, value=42, step=1,
                    help="Fixed seed for NMF matrix factorization alongside deterministic nndsvda initialization."
                )
                flow_sim_metric_label = st.selectbox(
                    "Longitudinal Similarity Metric",
                    [
                        "Hybrid Weighted Jaccard + Inclusion Index (Recommended - Cobo et al., 2011)",
                        "Inclusion Index Only (Szymkiewicz-Simpson)",
                        "Classical Unweighted Jaccard"
                    ],
                    index=0
                )
                if flow_sim_metric_label.startswith("Inclusion"):
                    flow_metric_mode = "inclusion"
                elif flow_sim_metric_label.startswith("Classical"):
                    flow_metric_mode = "jaccard"
                else:
                    flow_metric_mode = "hybrid"
            with f_adv2:
                flow_top_n_words = st.slider(
                    "Weighted Basis Keywords per Era Topic",
                    min_value=15, max_value=40, value=25, step=5,
                    help="Number of weighted NMF basis terms extracted per era topic for similarity computation and GenAI labeling."
                )
                flow_global_theme = st.text_input(
                    "Global Corpus Theme / Boolean Query (Optional)",
                    value=st.session_state.get("ts_global_theme_query", ""),
                    placeholder='e.g. "artificial intelligence" AND ("BPM" OR "process mining") NOT "robotics"',
                    help="Neutralizes ubiquitous macro-theme search terms across all eras so NMF tracks specific sub-theme evolution."
                )
            
        run_btn = st.button("Generate Thematic Flow", type="primary", icon=":material/play_arrow:")
        
    if run_btn:
        if not text_cols:
            st.error("Select text columns.")
            return
            
        eras = []
        if slicing_strategy != "Custom Cutoffs":
            if n_eras_fixed == "auto":
                span = max_year - min_year
                if span <= 5: n_eras = 2
                elif span <= 15: n_eras = 3
                elif span <= 30: n_eras = 4
                else: n_eras = 5
            else:
                n_eras = n_eras_fixed
                
        if slicing_strategy == "Custom Cutoffs":
            try:
                cutoffs = []
                if cutoffs_str.strip():
                    cutoffs = sorted([int(x.strip()) for x in cutoffs_str.split(",") if x.strip()])
                cutoffs = [y for y in cutoffs if min_year <= y < max_year]
            except:
                st.error("Invalid cutoff years. Please enter numbers separated by commas.")
                return
                
            start = min_year
            for c in cutoffs:
                eras.append((start, c))
                start = c + 1
            eras.append((start, max_year))
            
        elif slicing_strategy == "Automatic (Equal Time Intervals)":
            interval = (max_year - min_year + 1) / n_eras
            start = min_year
            for i in range(n_eras - 1):
                end = int(start + interval - 1)
                eras.append((start, end))
                start = end + 1
            eras.append((start, max_year))
            
        elif slicing_strategy == "Automatic (Balanced Document Volume)":
            df_sorted = df[["Publication Year"]].copy().sort_values("Publication Year")
            df_sorted["era_bin"] = pd.qcut(np.arange(len(df_sorted)), q=n_eras, labels=False)
            
            start = min_year
            for i in range(n_eras):
                era_data = df_sorted[df_sorted["era_bin"] == i]
                if not era_data.empty:
                    e_max = int(era_data["Publication Year"].max())
                    if i == n_eras - 1:
                        e_max = max_year
                    if start <= e_max:
                        eras.append((start, e_max))
                        start = e_max + 1
            if start <= max_year and eras:
                last = eras.pop()
                eras.append((last[0], max_year))
        
        era_topics = []
        nodes = []
        node_colors = []
        
        colors = ['#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']
        
        parsed_flow_theme = parse_boolean_theme_query(flow_global_theme) if flow_global_theme.strip() else {}
        extra_flow_stops = parsed_flow_theme.get("neutralization_terms", []) if parsed_flow_theme else []

        with st.spinner("Processing Time Eras..."):
            docs = df[text_cols].fillna("").agg(" ".join, axis=1)
            df['combined_text'] = preprocess_text(docs, extra_stopwords=extra_flow_stops)
            
            for era_idx, (start_y, end_y) in enumerate(eras):
                mask = (df["Publication Year"] >= start_y) & (df["Publication Year"] <= end_y)
                era_df = df[mask]
                
                era_name = f"{start_y}-{end_y}"
                if start_y == end_y:
                    era_name = f"{start_y}"
                    
                if len(era_df) < 1:
                    st.warning(f"Era {era_name} has 0 documents. Skipping.")
                    era_topics.append({"words": [], "weighted_words": [], "medoids": [], "vols": [], "name": era_name, "node_start_idx": len(nodes), "num_topics": 0})
                    continue
                    
                if n_topics_fixed == "auto":
                    current_n_topics = max(3, min(12, len(era_df) // 35))
                else:
                    current_n_topics = n_topics_fixed
                    
                current_n_topics = min(current_n_topics, len(era_df))
                if current_n_topics < 1:
                    current_n_topics = 1
                
                era_titles = era_df["Title"].tolist() if "Title" in era_df.columns else None
                t_words, t_vols, t_weighted, t_medoids = run_nmf(
                    era_df['combined_text'].tolist(),
                    n_topics=current_n_topics,
                    n_top_words=int(flow_top_n_words),
                    random_state=int(flow_random_seed),
                    titles=era_titles
                )
                
                era_node_start = len(nodes)
                for i in range(current_n_topics):
                    node_id = f"E{era_idx+1}_T{i+1}"
                    nodes.append({
                        "id": node_id,
                        "global_idx": len(nodes),
                        "era_idx": era_idx,
                        "era_name": era_name,
                        "topic_idx": i,
                        "words": t_words[i],
                        "weighted_words": t_weighted[i],
                        "medoid_titles": t_medoids[i],
                        "vol": t_vols[i],
                        "default_label": f"{era_name}: T{i+1}"
                    })
                    node_colors.append(colors[i % len(colors)])
                    
                era_topics.append({
                    "words": t_words,
                    "weighted_words": t_weighted,
                    "medoids": t_medoids,
                    "vols": t_vols, 
                    "name": era_name, 
                    "node_start_idx": era_node_start,
                    "num_topics": current_n_topics
                })
                
        if len([e for e in era_topics if e["num_topics"] > 0]) < 2:
            st.error("Need at least 2 valid eras with data to show flow.")
            return
            
        with st.spinner("Calculating Flows..."):
            links_source = []
            links_target = []
            links_value = []
            links_color = []
            links_records = []
            
            for e in range(len(eras) - 1):
                era1 = era_topics[e]
                era2 = era_topics[e+1]
                
                if era1["num_topics"] == 0 or era2["num_topics"] == 0: continue
                
                start_idx_1 = era1["node_start_idx"]
                start_idx_2 = era2["node_start_idx"]
                
                for t1 in range(era1["num_topics"]):
                    for t2 in range(era2["num_topics"]):
                        w1 = era1["words"][t1]
                        w2 = era2["words"][t2]
                        wt1 = era1.get("weighted_words", [[]])[t1] if era1.get("weighted_words") else None
                        wt2 = era2.get("weighted_words", [[]])[t2] if era2.get("weighted_words") else None
                        sim = calculate_evolution_similarity(w1, w2, wt1, wt2, metric_mode=flow_metric_mode)
                        
                        if sim >= similarity_threshold:
                            s_idx = start_idx_1 + t1
                            t_idx = start_idx_2 + t2
                            val = max(1, int(sim * era1["vols"][t1] * 10))
                            links_source.append(s_idx)
                            links_target.append(t_idx)
                            links_value.append(val)
                            
                            base_color = node_colors[s_idx]
                            h = base_color.lstrip('#')
                            rgb = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
                            links_color.append(f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.4)")

                            links_records.append({
                                "Source Era": era1["name"],
                                "Source Topic": f"Topic {t1+1}",
                                "Source Node ID": f"E{e+1}_T{t1+1}",
                                "Target Era": era2["name"],
                                "Target Topic": f"Topic {t2+1}",
                                "Target Node ID": f"E{e+2}_T{t2+1}",
                                "Jaccard Similarity": round(sim, 4),
                                "Flow Weight": val
                            })
                            
        if not links_source:
            st.warning("No connections found between eras at this similarity threshold. Try lowering the threshold or changing the cutoff years.")
            return

        st.session_state.thematic_flow_data = {
            'nodes': nodes,
            'node_colors': node_colors,
            'links_source': links_source,
            'links_target': links_target,
            'links_value': links_value,
            'links_color': links_color,
            'links_records': links_records,
            'genai_labels': {},
            'global_theme_query': flow_global_theme.strip(),
            'metric_mode': flow_metric_mode
        }

    # Render Diagram & GenAI Controls if flow data exists in memory
    if 'thematic_flow_data' in st.session_state:
        @st.fragment
        def _render_flow_results_fragment(df, similarity_threshold):
            flow_data = st.session_state.thematic_flow_data
            colors_palette = ['#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5']
            nodes = flow_data.get('nodes', [])
            node_colors = flow_data.get('node_colors') or [colors_palette[i % len(colors_palette)] for i in range(len(nodes))]
            links_source = flow_data.get('links_source', [])
            links_target = flow_data.get('links_target', [])
            links_value = flow_data.get('links_value', [])
            links_color = flow_data.get('links_color', [])
            links_records = flow_data.get('links_records', [])
            genai_labels = flow_data.get('genai_labels', {})

            # --- GenAI Naming Expander ---
            has_flow_err = bool(st.session_state.get('flow_genai_error'))
            with st.expander("✨ GenAI Era Topic Naming (Weighted Basis Keywords + Medoid Titles)", expanded=has_flow_err):
                st.markdown("""
                Automatically name every topic across all eras using an LLM grounded in **normalized NMF basis weights** and **representative medoid paper titles**. 
                To strictly protect your quota and avoid prompt overflow, all topics are batched in a single efficient JSON call (chunked at 25 topics max).
                The generated names are embedded directly into the Sankey diagram node labels!
                """)

                if has_flow_err:
                    render_genai_error_card(st.session_state['flow_genai_error'])
            
                g_col1, g_col2, g_col3 = st.columns([1.2, 2, 1.2])
                with g_col1:
                    genai_provider = st.selectbox(
                        "LLM Provider", 
                        ["Gemini", "Groq (LLaMA 3)", "Anthropic (Claude)", "OpenAI", "Ollama (Local)"],
                        key="flow_genai_provider"
                    )
                with g_col2:
                    genai_api_key = st.text_input(
                        "API Key", 
                        type="password", 
                        placeholder="Enter API key...",
                        key="flow_genai_key"
                    )
                with g_col3:
                    st.write("")
                    st.write("")
                    run_genai_naming = st.button("Label All Eras with AI", type="primary", icon=":material/auto_awesome:", width="stretch")

                if run_genai_naming:
                    if not genai_api_key and genai_provider != "Ollama (Local)":
                        st.warning("Please provide an API Key.")
                    else:
                        with st.spinner(f"Batch labeling {len(nodes)} era topics with weighted keywords & medoid titles..."):
                            clear_last_genai_error()
                            batch_dict = {
                                n["id"]: {
                                    "weighted_words": n.get("weighted_words") or n.get("words", []),
                                    "words": n.get("words", []),
                                    "medoid_titles": n.get("medoid_titles", []),
                                    "doc_count": n.get("vol", 0)
                                }
                                for n in nodes
                            }
                            res_labels = generate_batch_topic_names(
                                api_key=genai_api_key,
                                provider=genai_provider,
                                topics_dict=batch_dict,
                                chunk_size=25,
                                global_theme_query=flow_data.get("global_theme_query") or st.session_state.get("ts_global_theme_query", "")
                            )
                            last_err = get_last_genai_error()
                            failed_count = sum(
                                1 for v in res_labels.values()
                                if isinstance(v, dict) and (v.get("name", "").lower().startswith("error") or "error_info" in v)
                            )
                            if failed_count > 0:
                                st.session_state.flow_genai_error = last_err or {
                                    "code": "ERR",
                                    "category": "Topic Naming Incomplete",
                                    "message": f"{failed_count} of {len(nodes)} topics could not be named.",
                                    "advice": "Check your API key and provider quota."
                                }
                            else:
                                st.session_state.pop('flow_genai_error', None)

                            st.session_state.thematic_flow_data['genai_labels'] = res_labels
                            if failed_count == 0:
                                st.toast(f"Labeled {len(res_labels)} topics across all eras!", icon="🎉")
                            st.rerun()

            # Build dynamic node labels, hover texts, and Evolutionary Event Taxonomy (Palla et al., 2007; Cobo et al., 2011)
            node_labels = []
            node_customdata = []
            node_rows_for_export = []

            out_degree = {}
            in_degree = {}
            for s_i, t_i in zip(links_source, links_target):
                out_degree[s_i] = out_degree.get(s_i, 0) + 1
                in_degree[t_i] = in_degree.get(t_i, 0) + 1

            max_era_idx = max((n.get("era_idx", 0) for n in nodes), default=0)

            for idx_n, n in enumerate(nodes):
                n_id = n["id"]
                g_idx = n.get("global_idx", idx_n)
                e_idx = n.get("era_idx", 0)
                in_d = in_degree.get(g_idx, 0)
                out_d = out_degree.get(g_idx, 0)

                # Classify evolutionary event following Palla et al. (2007) & Cobo et al. (2011)
                events = []
                if e_idx > 0:
                    if in_d == 0:
                        events.append("Emergence (Born)")
                    elif in_d == 1:
                        events.append("Continuation")
                    else:
                        events.append(f"Convergence / Merge ({in_d}→1)")
                else:
                    events.append("Foundational Era")

                if e_idx < max_era_idx:
                    if out_d == 0:
                        events.append("Dissolution / Decline")
                    elif out_d == 1 and "Continuation" not in events:
                        events.append("Single Lineage Forward")
                    elif out_d > 1:
                        events.append(f"Divergence / Split (1→{out_d})")
                evol_status = " • ".join(events)

                ai_info = genai_labels.get(n_id, {})
                ai_name = ai_info.get("name") if isinstance(ai_info, dict) else None

                era_bold = f"<b>{n['era_name']}</b>"
                is_valid_ai_name = (
                    ai_name 
                    and ai_name.strip() 
                    and not ai_name.startswith("Topic E") 
                    and not ai_name.lower().startswith("error")
                    and "error naming topic" not in ai_name.lower()
                )
                if is_valid_ai_name:
                    display_label = f"{era_bold}: {ai_name.strip()}"
                    plain_label = f"{n['era_name']}: {ai_name.strip()}"
                else:
                    display_label = f"{era_bold}: T{n['topic_idx']+1}"
                    plain_label = f"{n['era_name']}: T{n['topic_idx']+1}"

                node_labels.append(display_label)
            
                wt_list = n.get("weighted_words", [])
                if wt_list and isinstance(wt_list[0], (list, tuple)):
                    kw_list = ", ".join([f"{w} ({wt:.2f})" for w, wt in wt_list[:8]])
                else:
                    kw_list = ", ".join(n["words"][:8])

                hover = (
                    f"{display_label}<br>"
                    f"Era: {n['era_name']} | Event: {evol_status}<br>"
                    f"Documents: {n['vol']}<br><br>"
                    f"<b>Weighted Basis Keywords:</b><br>{kw_list}"
                )
                node_customdata.append(hover)

                node_rows_for_export.append({
                    "Node ID": n["id"],
                    "Era": n["era_name"],
                    "Topic Index": n["topic_idx"] + 1,
                    "Display Label": plain_label,
                    "GenAI Name": ai_name or "",
                    "Evolutionary Event": evol_status,
                    "In-Links": in_d,
                    "Out-Links": out_d,
                    "Document Count": n["vol"],
                    "Top Keywords": ", ".join(n["words"])
                })

            # Inject CSS override to eliminate Plotly Sankey text shadow and enhance readability
            st.markdown("""
            <style>
            .sankey-node text, text.node-label {
                text-shadow: none !important;
                fill: #111827 !important;
                font-weight: 500 !important;
            }
            </style>
            """, unsafe_allow_html=True)

            # Render Interactive Sankey Diagram
            fig = go.Figure(data=[go.Sankey(
                arrangement="snap",
                textfont=dict(
                    color="#111827",
                    size=12,
                    family="Source Sans Pro, sans-serif",
                    shadow="none"
                ),
                node=dict(
                    pad=24,
                    thickness=28,
                    line=dict(color="black", width=0.5),
                    label=node_labels,
                    color=node_colors,
                    customdata=node_customdata,
                    hovertemplate="%{customdata}<extra></extra>"
                ),
                link=dict(
                    source=links_source,
                    target=links_target,
                    value=links_value,
                    color=links_color
                )
            )])
        
            fig.update_layout(
                title_text="Thematic Flow Across Eras",
                font=dict(size=12, color="#111827"),
                height=750,
                margin=dict(l=20, r=40, t=50, b=25)
            )
        
            st.plotly_chart(fig, width="stretch")

            with st.expander("🧭 Longitudinal Evolutionary Event Taxonomy (Palla et al., 2007; Cobo et al., 2011)", expanded=False):
                st.caption("Classifies every era node into canonical dynamic events: **Foundational**, **Continuation**, **Divergence / Split (1→M)**, **Convergence / Merge (M→1)**, **Emergence**, and **Dissolution / Decline**.")
                st.dataframe(
                    pd.DataFrame(node_rows_for_export)[[
                        "Node ID", "Era", "Display Label", "Document Count",
                        "Evolutionary Event", "In-Links", "Out-Links", "Top Keywords"
                    ]],
                    width="stretch",
                    hide_index=True
                )

            # --- Export Hub ---
            st.markdown("<h4 style='font-size: 16px; font-weight: 700; color: #1E293B; margin-top: 15px;'><i class='bi bi-download' style='color: #697aa2;'></i> Export & Project Archive</h4>", unsafe_allow_html=True)
            render_project_saved_notice("exports", "Datasets, HTML chart, and flow session state are automatically archived into your active project workspace.")
        
            exp_c1, exp_c2, exp_c3, exp_c4, exp_c5 = st.columns([1, 1, 1, 1, 1], gap="small")
        
            nodes_export_df = pd.DataFrame(node_rows_for_export)
            links_export_df = pd.DataFrame(links_records)
        
            with exp_c1:
                _download_button(
                    nodes_export_df,
                    label="Download Nodes (CSV)",
                    file_name="thematic_flow_nodes.csv",
                    key="dl_flow_nodes"
                )
            with exp_c2:
                _download_button(
                    links_export_df,
                    label="Download Links (CSV)",
                    file_name="thematic_flow_links.csv",
                    key="dl_flow_links"
                )
            with exp_c3:
                if "last_flow_html_bytes" not in st.session_state or st.session_state.get("flow_fig_id") != id(fig):
                    raw_html = fig.to_html(include_plotlyjs="cdn")
                    clean_html = raw_html.replace(
                        "</head>",
                        "<style>.sankey-node text, text.node-label { text-shadow: none !important; fill: #111827 !important; font-weight: 500 !important; }</style></head>"
                    )
                    st.session_state.last_flow_html_bytes = clean_html.encode("utf-8")
                    st.session_state.flow_fig_id = id(fig)
            
                html_encoded = st.session_state.last_flow_html_bytes
                fn_flow_html = format_timestamped_filename("thematic_flow_sankey.html")
            
                st.download_button(
                    label="Download HTML Chart",
                    data=html_encoded,
                    file_name=fn_flow_html,
                    mime="text/html",
                    key="dl_flow_html",
                    on_click=_save_export_on_click,
                    args=("exports", "thematic_flow_sankey.html", html_encoded, "wb"),
                    help=f"Saves directly to Projects/{get_active_project_name()}/exports/ and downloads"
                )
            with exp_c4:
                flow_export_json = json.dumps(st.session_state.thematic_flow_data, indent=2).encode("utf-8")
                fn_flow_proj = format_timestamped_filename("thematic_flow_project.json")

                st.download_button(
                    label="Save Flow Project (.json)",
                    data=flow_export_json,
                    file_name=fn_flow_proj,
                    mime="application/json",
                    key="dl_flow_project_json",
                    on_click=_save_export_on_click,
                    args=("sessions", "thematic_flow_project.json", flow_export_json, "wb"),
                    help=f"Saves directly to Projects/{get_active_project_name()}/sessions/ and downloads state"
                )
            with exp_c5:
                if st.button("Open Project Folder", icon=":material/folder_open:", width="stretch", key="btn_open_flow_folder", help="Open project folder on disk to view all saved files"):
                    open_project_folder("exports")

            # --- Unified Scientific Audit Log Generation (MOD-05-THEMATIC-FLOW) ---
            from utils.audit_logger import build_audit_header, build_parameter_ledger, build_audit_footer, save_audit_log

            eras_seen = list(dict.fromkeys([r["Era"] for r in node_rows_for_export]))
            tot_flow_docs = sum(int(r["Document Count"]) for r in node_rows_for_export)
            jacc_vals = [float(l["Jaccard Similarity"]) for l in links_records] if links_records else [0.0]

            flow_log_lines = build_audit_header(
                module_title="Longitudinal Thematic Flow & NMF Evolution DAG",
                module_code="MOD-05-THEMATIC-FLOW",
                input_rows=len(df),
                output_rows=tot_flow_docs,
                extra_meta={
                    "Temporal Eras Partitioned": f"{len(eras_seen)} eras ({', '.join(eras_seen)})",
                    "Total NMF Topic Nodes": f"{len(node_rows_for_export)} nodes across {len(eras_seen)} eras",
                    "Active Evolutionary Links": f"{len(links_records)} directed transitions (Mean Sim={np.mean(jacc_vals):.4f}, Max={np.max(jacc_vals):.4f})",
                    "GenAI Node Labels Active": f"{len(genai_labels)} labeled nodes",
                },
            )
            flow_log_lines.extend(
                build_parameter_ledger(
                    {
                        "Sub-Topic Matrix Factorization": "NMF init=nndsvda, max_iter=200, random_state=42 (Boutsidis & Gallopoulos, 2008)",
                        "TF-IDF Representation": "max_df=0.95 (if N_era>5), min_df=2 (if N_era>2); (1,2) n-grams; normalized basis weights",
                        "Adaptive Era Topic Count K(N)": "K = max(3, min(12, floor(N_era/35)))",
                        "Top Lexical Descriptor Set": "Top-25 weighted NMF basis words + Top-3 medoid titles per era sub-topic",
                        "Longitudinal Continuity Metric": f"Hybrid Weighted Jaccard + Inclusion Index >= {similarity_threshold:.2f} (Cobo et al., 2011; Greene et al., 2014; engineering threshold)",
                    }
                )
            )
            flow_log_lines.append("[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]")
            flow_log_lines.append("  3.1. Temporal Era & NMF Sub-Topic Node Inventory (with Evolutionary Event Classification):")
            flow_log_lines.append(f"  {'Node ID':<9} | {'Era Window':<11} | {'Docs':>5} | {'Evolutionary Event':<26} | {'Display Label / AI Name':<32} | Top-5 NMF Keywords")
            flow_log_lines.append("  " + "-" * 118)
            for nr in node_rows_for_export:
                top5_kw = ", ".join(str(nr["Top Keywords"]).split(", ")[:5])
                flow_log_lines.append(
                    f"  {str(nr['Node ID']):<9} | {str(nr['Era']):<11} | {int(nr['Document Count']):>5,} | "
                    f"{str(nr.get('Evolutionary Event', ''))[:26]:<26} | {str(nr['Display Label'])[:32]:<32} | {top5_kw}"
                )
            flow_log_lines.append("-" * 88)

            flow_log_lines.append("[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]")
            sorted_links = sorted(links_records, key=lambda x: x["Jaccard Similarity"], reverse=True)[:25]
            flow_log_lines.append(f"  Top-{len(sorted_links)} Strongest Longitudinal Thematic Lineages (by Hybrid Similarity):")
            for idx_l, lk in enumerate(sorted_links, start=1):
                flow_log_lines.append(
                    f"  [{idx_l:02d}] {lk['Source Era']} ({lk['Source Topic']}) --> {lk['Target Era']} ({lk['Target Topic']}) | Sim = {lk['Jaccard Similarity']:.4f} | Weight = {lk['Flow Weight']}"
                )
            flow_log_lines.extend(build_audit_footer("MOD-05-THEMATIC-FLOW"))

            flow_sig = f"{len(node_rows_for_export)}_{len(links_records)}_{similarity_threshold}_{len(genai_labels)}"
            _, flow_report_txt = save_audit_log("thematic_flow", flow_log_lines, dedup_signature=flow_sig)

            fn_flow_log = format_timestamped_filename("thematic_flow_audit.log")
            st.download_button(
                label="Download Longitudinal Flow Audit Log (.log)",
                data=flow_report_txt,
                file_name=fn_flow_log,
                mime="text/plain",
                icon=":material/receipt_long:",
                width="stretch",
                key="dl_flow_audit_log_btn",
            )
        
        _render_flow_results_fragment(df, similarity_threshold)
