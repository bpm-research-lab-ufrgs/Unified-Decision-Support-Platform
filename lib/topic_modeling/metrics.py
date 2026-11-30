import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression

def calculate_callon_metrics(
    df,
    topic_col='unified_topic',
    terms_col='tokens',
    topic_mapping=None,
    bert_words=None,
    gsdmm_words=None,
    top_n_words=15
):
    """
    Calculates Callon's Centrality and Density for the Strategic Map
    strictly following the bibliometric co-word formulation of
    Callon et al. (1991) and Cobo et al. (2011, Journal of Informetrics, Eq. 1-3):
      - Equivalence Index: e_ij = (c_ij^2) / (c_i * c_j)
      - Callon Centrality: C_k = 10 * sum_{i in W_k, j in W_{-k}} e_ij
      - Callon Density:    D_k = 100 * (sum_{i,j in W_k, i < j} e_ij) / |W_k|
    """
    valid_df = df[df[topic_col].notna() & (df[topic_col] != -1)].copy()
    if valid_df.empty:
        return pd.DataFrame()

    topics = sorted(valid_df[topic_col].unique())

    # 1. Construct corpus text series for document-term co-occurrence matrix
    if 'cleaned_text' in df.columns and df['cleaned_text'].notna().any():
        corpus_series = df['cleaned_text'].fillna('').astype(str).str.lower()
    elif terms_col in df.columns and df[terms_col].notna().any():
        corpus_series = df[terms_col].apply(
            lambda x: ' '.join(map(str, x)) if isinstance(x, (list, tuple)) else str(x if pd.notna(x) else '')
        ).str.lower()
    else:
        text_cols = [c for c in ['Title', 'Abstract', 'Author Keywords', 'Keywords'] if c in df.columns]
        if text_cols:
            corpus_series = df[text_cols].fillna('').astype(str).agg(' '.join, axis=1).str.lower()
        else:
            corpus_series = pd.Series([''] * len(df), index=df.index)

    # 2. Extract characteristic keyword sets W_k for each topic k
    topic_keywords = {}
    if topic_mapping and (bert_words or gsdmm_words):
        for t in topics:
            m_info = topic_mapping.get(t, topic_mapping.get(int(t) if isinstance(t, (int, np.integer)) else t, {}))
            if not isinstance(m_info, dict):
                m_info = {}
            b_id = m_info.get('bertopic_id')
            g_ids = m_info.get('gsdmm_ids', [])
            if not g_ids and m_info.get('gsdmm_id') is not None:
                g_ids = [m_info['gsdmm_id']]

            words = []
            if b_id is not None and bert_words:
                words.extend(bert_words.get(b_id, bert_words.get(str(b_id), [])))
            if gsdmm_words:
                for g_id in g_ids:
                    words.extend(gsdmm_words.get(g_id, gsdmm_words.get(str(g_id), [])))

            seen = set()
            clean_w = []
            for w in words:
                w_norm = str(w).strip().lower()
                if w_norm and w_norm not in seen:
                    seen.add(w_norm)
                    clean_w.append(w_norm)
            if clean_w:
                topic_keywords[t] = clean_w[:top_n_words]

    # Fallback / supplement via class-based TF-IDF (c-TF-IDF, Grootendorst 2022) if keywords not provided
    missing_topics = [t for t in topics if len(topic_keywords.get(t, [])) < 3]
    if missing_topics and corpus_series.str.strip().any():
        try:
            vec = CountVectorizer(stop_words='english', min_df=1, max_features=3000, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b')
            X_all = vec.fit_transform(corpus_series)
            vocab = np.array(vec.get_feature_names_out())
            tf_all = np.asarray(X_all.sum(axis=0)).ravel()
            avg_words = max(1.0, float(tf_all.sum()) / max(1, len(topics)))

            for t in missing_topics:
                t_mask = (df[topic_col] == t).values
                if not np.any(t_mask):
                    continue
                tf_c = np.asarray(X_all[t_mask].sum(axis=0)).ravel()
                c_tfidf = tf_c * np.log(1.0 + (avg_words / np.maximum(1.0, tf_all)))
                top_idx = np.argsort(c_tfidf)[::-1][:top_n_words]
                extracted = [vocab[idx] for idx in top_idx if tf_c[idx] > 0]
                existing = topic_keywords.get(t, [])
                combined = list(dict.fromkeys(existing + extracted))[:top_n_words]
                topic_keywords[t] = combined
        except Exception:
            pass

    # 3. Build binary document-term incidence matrix over the union of topic keywords V
    all_terms = sorted(set(w for kws in topic_keywords.values() for w in kws if w))
    if not all_terms:
        metrics = []
        for t in topics:
            n_docs = int((valid_df[topic_col] == t).sum())
            metrics.append({'topic': t, 'n_docs': n_docs, 'centrality': 0.0, 'density': 0.0})
        return pd.DataFrame(metrics)

    term_to_idx = {w: i for i, w in enumerate(all_terms)}
    vec_exact = CountVectorizer(vocabulary=term_to_idx, binary=True, token_pattern=r'(?u)\b\w[\w-]*\b', ngram_range=(1, 3))
    X_bin = vec_exact.fit_transform(corpus_series).astype(np.float64)

    # Co-occurrence matrix C = X_bin^T @ X_bin (shape: |V| x |V|)
    cooc = (X_bin.T @ X_bin).toarray()
    doc_freq = np.diag(cooc).copy()  # c_i

    # Equivalence index matrix: e_ij = (c_ij^2) / (c_i * c_j) for i != j
    denom = np.outer(doc_freq, doc_freq)
    with np.errstate(divide='ignore', invalid='ignore'):
        equiv_matrix = np.where(denom > 0, (cooc ** 2) / denom, 0.0)
    np.fill_diagonal(equiv_matrix, 0.0)

    all_active_indices = set(np.where(doc_freq > 0)[0])

    metrics = []
    for t in topics:
        t_docs = valid_df[valid_df[topic_col] == t]
        n_docs = len(t_docs)
        kws = topic_keywords.get(t, [])
        w_indices = [term_to_idx[w] for w in kws if w in term_to_idx and doc_freq[term_to_idx[w]] > 0]
        w_k = len(w_indices)

        if w_k > 0:
            ext_indices = list(all_active_indices - set(w_indices))
            # Callon Centrality: C_k = 10 * sum_{i in W_k, j in W_{-k}} e_ij
            if ext_indices:
                centrality = float(10.0 * equiv_matrix[np.ix_(w_indices, ext_indices)].sum())
            else:
                centrality = 0.0

            # Callon Density: D_k = 100 * (sum_{i < j in W_k} e_ij) / w_k
            if w_k > 1:
                internal_sub = equiv_matrix[np.ix_(w_indices, w_indices)]
                internal_sum = float(np.triu(internal_sub, k=1).sum())
                density = float(100.0 * (internal_sum / w_k))
            else:
                density = 0.0
        else:
            centrality = 0.0
            density = 0.0

        metrics.append({
            'topic': t,
            'n_docs': n_docs,
            'centrality': round(centrality, 4),
            'density': round(density, 4)
        })

    return pd.DataFrame(metrics)

def calculate_temporal_trends(df, topic_col='unified_topic', year_col='year'):
    """
    Calculate topic prevalence over time and fit a linear regression 
    to determine the trend (Emerging, Declining, Stable).
    """
    if year_col not in df.columns:
        return pd.DataFrame()
        
    topics = df[topic_col].unique()
    topics = [t for t in topics if t != -1]
    
    # Calculate yearly prevalence (proportion of articles in that topic per year)
    yearly_counts = df.groupby([year_col, topic_col]).size().unstack(fill_value=0)
    yearly_totals = df.groupby(year_col).size()
    prevalence = yearly_counts.div(yearly_totals, axis=0)
    
    trends = []
    
    for topic in topics:
        if topic in prevalence.columns:
            y = prevalence[topic].values.reshape(-1, 1)
            X = np.array(prevalence.index).reshape(-1, 1)
            
            if len(X) > 1:
                model = LinearRegression()
                model.fit(X, y)
                coef = model.coef_[0][0]
                
                # Simple classification
                if coef > 0.01:
                    status = "Emerging"
                elif coef < -0.01:
                    status = "Declining"
                else:
                    status = "Stable"
            else:
                coef = 0
                status = "Unknown"
                
            trends.append({
                'topic': topic,
                'growth_coefficient': coef,
                'trend_status': status
            })
            
    return pd.DataFrame(trends)

def calculate_cluster_quality_metrics(df, topic_mapping, bert_words, gsdmm_words, topic_col='unified_topic', conf_col='topic_confidence'):
    """
    Computes per-cluster statistical audit metrics:
    - Document count and corpus share (%)
    - Mean confidence, min confidence, max confidence, std confidence
    - Full consensus rate (conf == 1.0)
    - Conflict rate (conf == 0.5)
    - Single model assignment rate (conf == 0.8)
    - Alignment mapping details (BERTopic leader and GSDMM followers)
    - Keyword coherence proxy
    """
    if df is None or df.empty or topic_col not in df.columns:
        return pd.DataFrame()

    total_docs = len(df)
    clusters = sorted([t for t in df[topic_col].unique() if t != -1])
    metrics_list = []

    for u_id in clusters:
        cluster_df = df[df[topic_col] == u_id]
        n_docs = len(cluster_df)
        pct_corpus = (n_docs / total_docs * 100) if total_docs > 0 else 0.0

        confs = cluster_df[conf_col].dropna() if conf_col in cluster_df.columns else pd.Series([0.0])
        mean_conf = float(confs.mean()) if not confs.empty else 0.0
        min_conf = float(confs.min()) if not confs.empty else 0.0
        max_conf = float(confs.max()) if not confs.empty else 0.0
        std_conf = float(confs.std()) if len(confs) > 1 else 0.0

        consensus_count = int((confs == 1.0).sum())
        if 'is_consensus' in cluster_df.columns:
            consensus_count = int(cluster_df['is_consensus'].fillna(False).astype(bool).sum())
        if 'secondary_topic' in cluster_df.columns:
            conflict_count = int(cluster_df['secondary_topic'].notna().sum())
        else:
            conflict_count = int(((confs > 0.0) & (confs < 0.72)).sum())
        single_model_count = max(0, n_docs - consensus_count - conflict_count)
        consensus_rate = (consensus_count / n_docs * 100) if n_docs > 0 else 0.0

        mapping_info = topic_mapping.get(u_id, {}) if topic_mapping else {}
        b_id = mapping_info.get('bertopic_id')
        g_ids = mapping_info.get('gsdmm_ids', [])
        if not g_ids and mapping_info.get('gsdmm_id') is not None:
            g_ids = [mapping_info['gsdmm_id']]

        b_words_list = bert_words.get(b_id, []) if b_id is not None and bert_words else []
        g_words_list = []
        if gsdmm_words:
            for g_id in g_ids:
                g_words_list.extend(gsdmm_words.get(g_id, []))
        seen_g = set()
        dedup_g_words = [w for w in g_words_list if not (w in seen_g or seen_g.add(w))]

        # Unigram-aware lexical overlap between BERTopic and GSDMM keywords for this cluster
        if b_words_list and dedup_g_words:
            from .alignment import calculate_weighted_lexical_similarity
            lexical_jaccard = calculate_weighted_lexical_similarity(b_words_list[:15], dedup_g_words[:15])
        else:
            lexical_jaccard = 1.0 if not b_words_list and not dedup_g_words else 0.0

        metrics_list.append({
            'topic': u_id,
            'doc_count': n_docs,
            'corpus_share_pct': pct_corpus,
            'mean_confidence': mean_conf,
            'min_confidence': min_conf,
            'max_confidence': max_conf,
            'std_confidence': std_conf,
            'consensus_rate_pct': consensus_rate,
            'consensus_count': consensus_count,
            'conflict_count': conflict_count,
            'single_model_count': single_model_count,
            'bertopic_id': b_id,
            'gsdmm_ids': g_ids,
            'keyword_overlap_jaccard': lexical_jaccard,
            'bertopic_keywords': ", ".join(b_words_list[:7]) if b_words_list else "None",
            'gsdmm_keywords': ", ".join(dedup_g_words[:7]) if dedup_g_words else "None"
        })

    return pd.DataFrame(metrics_list)


def _compute_rbo_pair(list1: list[str], list2: list[str], p: float = 0.9) -> float:
    """
    Computes Rank-Biased Overlap (RBO, Webber et al., 2010, ACM TOIS) at persistence p=0.9.
    """
    if not list1 or not list2:
        return 0.0
    k = min(len(list1), len(list2), 15)
    if k == 0:
        return 0.0
    s1, s2 = set(), set()
    weight_sum = 0.0
    rbo_val = 0.0
    for d in range(1, k + 1):
        s1.add(str(list1[d - 1]).lower())
        s2.add(str(list2[d - 1]).lower())
        overlap_d = len(s1.intersection(s2)) / float(d)
        w_d = (1.0 - p) * (p ** (d - 1))
        rbo_val += w_d * overlap_d
        weight_sum += w_d
    return float(rbo_val / weight_sum) if weight_sum > 0 else 0.0


def calculate_academic_benchmark_metrics(
    tokenized_docs: list[list[str]],
    bert_topics: list[int],
    gsdmm_topics: list[int],
    unified_topics: list[int],
    bert_words: dict,
    gsdmm_words: dict,
    topic_mapping: dict,
    top_n: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes rigorous academic topic modeling evaluation metrics (in English) comparing:
      1. BERTopic (Isolated Semantic Model)
      2. GSDMM (Isolated Probabilistic Lexical Model)
      3. Unified Ensemble (Hybrid Consensus + Centroid Refinement)

    Metrics Grounded in Literature:
      - Coherence NPMI (Normalized Pointwise Mutual Information; Bouma, 2009; Röder et al., 2015, WSDM)
      - Coherence C_UMass (Asymmetric log-conditional probability; Mimno et al., 2011, EMNLP)
      - Topic Diversity / PUW (Proportion of Unique Words; Dieng et al., 2020, TACL)
      - Inverted RBO (1 - Rank-Biased Overlap at p=0.9; Webber et al., 2010; Bianchi et al., 2021, ACL)
      - Normalized Size Entropy H_norm (Shannon cluster balance in [0, 1]; Banerjee & Ghosh, 2006)
      - Max Cluster Share (%) (Audits mega-cluster concentration)

    Returns:
      (model_comparison_df, per_topic_coherence_df)
    """
    n_docs = max(1, len(tokenized_docs))
    doc_word_sets = [set(str(w).lower() for w in doc) for doc in tokenized_docs if doc]
    n_valid_corpus = max(1, len(doc_word_sets))

    # Precompute document frequencies for candidate unigrams
    df_counts = {}
    for ws in doc_word_sets:
        for w in ws:
            df_counts[w] = df_counts.get(w, 0) + 1

    def _to_unigram_top_list(word_list, limit=top_n):
        res = []
        seen = set()
        for item in word_list:
            w_str = item[0] if isinstance(item, (list, tuple)) else str(item)
            for tok in str(w_str).lower().split():
                if len(tok) > 2 and tok not in seen and tok in df_counts:
                    seen.add(tok)
                    res.append(tok)
                    if len(res) >= limit:
                        return res
        return res

    def _score_topic_words(words_top):
        u_words = _to_unigram_top_list(words_top, limit=top_n)
        if len(u_words) < 2:
            return 0.0, -5.0
        npmi_vals = []
        umass_vals = []
        eps = 1e-12
        for i in range(1, len(u_words)):
            w_i = u_words[i]
            df_i = df_counts.get(w_i, 0)
            p_i = max(eps, df_i / float(n_valid_corpus))
            for j in range(i):
                w_j = u_words[j]
                df_j = df_counts.get(w_j, 0)
                p_j = max(eps, df_j / float(n_valid_corpus))
                co_df = sum(1 for ws in doc_word_sets if (w_i in ws and w_j in ws))
                p_ij = co_df / float(n_valid_corpus)
                if p_ij > 0:
                    pmi = np.log(p_ij / (p_i * p_j))
                    npmi = pmi / (-np.log(p_ij))
                else:
                    # Smoothed Laplace floor so rare pairs don't collapse to -1
                    p_ij_smooth = (0.5 / float(n_valid_corpus))
                    pmi = np.log(p_ij_smooth / (p_i * p_j))
                    npmi = max(-0.5, pmi / (-np.log(p_ij_smooth)))
                npmi_vals.append(float(npmi))
                umass_vals.append(float(np.log((co_df + 1.0) / max(1.0, float(df_j)))))
        return (
            float(np.mean(npmi_vals)) if npmi_vals else 0.0,
            float(np.mean(umass_vals)) if umass_vals else -5.0
        )

    def _evaluate_model_partition(model_name: str, assignments: list[int], topic_kw_map: dict):
        active_ids = sorted([t for t in set(assignments) if t != -1 and t in topic_kw_map])
        if not active_ids:
            active_ids = sorted([t for t in set(assignments) if t != -1])
        k_active = len(active_ids)
        assigned_count = sum(1 for t in assignments if t != -1)
        coverage_pct = (assigned_count / float(n_docs)) * 100.0

        # Cluster size distribution & Normalized Shannon Entropy H_norm
        counts = [sum(1 for t in assignments if t == tid) for tid in active_ids]
        counts = [c for c in counts if c > 0]
        total_in_clusters = max(1, sum(counts))
        shares = [c / float(total_in_clusters) for c in counts]
        max_share_pct = (max(counts) / float(n_docs) * 100.0) if counts else 0.0

        if len(shares) > 1:
            shannon_h = -sum(p * np.log(max(1e-12, p)) for p in shares)
            h_norm = float(shannon_h / np.log(len(shares)))
        else:
            h_norm = 0.0

        # Coherence, Diversity (PUW), and Inverted RBO
        npmi_list = []
        umass_list = []
        top_lists = []
        per_topic_rows = []
        for tid in active_ids:
            kws = topic_kw_map.get(tid, [])
            u_kws = _to_unigram_top_list(kws, limit=top_n)
            if u_kws:
                top_lists.append(u_kws)
            npmi_t, umass_t = _score_topic_words(kws)
            npmi_list.append(npmi_t)
            umass_list.append(umass_t)
            per_topic_rows.append({
                "Model": model_name,
                "Topic ID": tid,
                "Documents": sum(1 for t in assignments if t == tid),
                "Coherence (NPMI)": round(npmi_t, 4),
                "Coherence (C_UMass)": round(umass_t, 4),
                "Top Evaluated Unigrams": ", ".join(u_kws[:8])
            })

        mean_npmi = float(np.mean(npmi_list)) if npmi_list else 0.0
        mean_umass = float(np.mean(umass_list)) if umass_list else -5.0

        # Topic Diversity (Dieng et al., 2020)
        flat_words = [w for lst in top_lists for w in lst[:top_n]]
        td_puw = (len(set(flat_words)) / float(len(flat_words))) if flat_words else 0.0

        # Inverted RBO (Webber et al., 2010; Bianchi et al., 2021)
        if len(top_lists) > 1:
            rbo_pairs = []
            for i in range(len(top_lists)):
                for j in range(i + 1, len(top_lists)):
                    rbo_pairs.append(_compute_rbo_pair(top_lists[i], top_lists[j], p=0.9))
            irbo = 1.0 - float(np.mean(rbo_pairs)) if rbo_pairs else 1.0
        else:
            irbo = 0.0

        # Composite Topic Quality Index: rescaled NPMI in [0,1] * Diversity * Size Balance
        npmi_01 = max(0.0, min(1.0, (mean_npmi + 0.5) / 1.0))
        tqi = float(npmi_01 * td_puw * max(0.1, h_norm))

        summary_row = {
            "Model Architecture": model_name,
            "Active Topics (K)": k_active,
            "Corpus Coverage (%)": round(coverage_pct, 1),
            "Coherence (NPMI)": round(mean_npmi, 4),
            "Coherence (C_UMass)": round(mean_umass, 4),
            "Topic Diversity (PUW)": round(td_puw, 4),
            "Inverted RBO (1-RBO)": round(irbo, 4),
            "Size Balance (H_norm)": round(h_norm, 4),
            "Max Cluster Share (%)": round(max_share_pct, 1),
            "Composite Quality (TQI)": round(tqi, 4),
        }
        return summary_row, per_topic_rows

    # Build unified keyword dictionary combining top BERTopic and GSDMM descriptors per unified cluster
    unified_kw_map = {}
    if topic_mapping:
        for u_id, m_info in topic_mapping.items():
            b_id = m_info.get("bertopic_id")
            g_ids = m_info.get("gsdmm_ids", [])
            if not g_ids and m_info.get("gsdmm_id") is not None:
                g_ids = [m_info["gsdmm_id"]]
            b_w = bert_words.get(b_id, []) if b_id is not None and bert_words else []
            g_w = []
            if gsdmm_words:
                for gid in g_ids:
                    g_w.extend(gsdmm_words.get(gid, []))
            # Interleave top BERTopic and GSDMM words so consensus words rise to the top
            interleaved = []
            max_len = max(len(b_w), len(g_w))
            for idx in range(max_len):
                if idx < len(b_w):
                    interleaved.append(b_w[idx])
                if idx < len(g_w):
                    interleaved.append(g_w[idx])
            unified_kw_map[u_id] = interleaved

    row_b, pt_b = _evaluate_model_partition("1. BERTopic (Isolated Semantic)", bert_topics or [], bert_words or {})
    row_g, pt_g = _evaluate_model_partition("2. GSDMM (Isolated Probabilistic)", gsdmm_topics or [], gsdmm_words or {})
    row_u, pt_u = _evaluate_model_partition("3. Unified Ensemble (Consensus + Pass 2)", unified_topics or [], unified_kw_map)

    return pd.DataFrame([row_b, row_g, row_u]), pd.DataFrame(pt_u + pt_b + pt_g)


def generate_intrusion_audit_tasks(
    df: pd.DataFrame,
    topic_mapping: dict,
    bert_words: dict,
    gsdmm_words: dict,
    bert_word_weights: dict = None,
    gsdmm_word_weights: dict = None,
    medoid_indices: dict = None,
    random_state: int = 42
) -> dict:
    """
    Constructs deterministic Word Intrusion and Document Intrusion audit tasks (in English)
    following Chang et al. (2009, NeurIPS - "Reading Tea Leaves: How Humans Interpret Topic Models").

    For each active unified topic u_id:
      - Selects 5 high-weight native keywords from u_id
      - Selects 1 low-overlap intruder keyword from the most lexically distant topic u_other
      - Shuffles the 6 candidate words deterministically using random_state
      - Extracts top-3 Consensus Core Medoid Titles + 2 Boundary Titles + 1 Intruder Title from u_other
    Returns: {u_id: dict}
    """
    rng = np.random.default_rng(random_state if random_state is not None else 42)
    active_u_ids = sorted([int(u) for u in topic_mapping.keys() if int(u) != -1])
    if not active_u_ids:
        return {}

    # Gather native words and weights per unified topic
    topic_lexicons = {}
    for u_id in active_u_ids:
        m_info = topic_mapping.get(u_id, topic_mapping.get(str(u_id), {}))
        b_id = m_info.get("bertopic_id")
        g_ids = m_info.get("gsdmm_ids", [])
        if not g_ids and m_info.get("gsdmm_id") is not None:
            g_ids = [m_info["gsdmm_id"]]

        b_w = bert_words.get(b_id, []) if b_id is not None and bert_words else []
        g_w = []
        for gid in g_ids:
            g_w.extend(gsdmm_words.get(gid, []))

        b_wt = (bert_word_weights.get(b_id) if isinstance(bert_word_weights, dict) and b_id is not None else None) or [
            (w, round(1.0 / (1.0 + 0.12 * idx), 2)) for idx, w in enumerate(b_w)
        ]
        g_wt = []
        if isinstance(gsdmm_word_weights, dict):
            for gid in g_ids:
                g_wt.extend(gsdmm_word_weights.get(gid, []))
        if not g_wt:
            g_wt = [(w, round(1.0 / (1.0 + 0.12 * idx), 2)) for idx, w in enumerate(dict.fromkeys(g_w))]

        # Deduplicate preserving order
        native_ordered = list(dict.fromkeys([str(w).strip() for w in (b_w[:10] + g_w[:10]) if str(w).strip()]))
        topic_lexicons[u_id] = {
            "native_words": native_ordered,
            "native_set": set(w.lower() for w in native_ordered),
            "bert_weighted": b_wt[:25],
            "gsdmm_weighted": g_wt[:25],
        }

    tasks = {}
    for u_id in active_u_ids:
        lex = topic_lexicons[u_id]
        native_5 = lex["native_words"][:5]

        # Find most distant topic to draw an unambiguous intruder word & intruder document
        distant_u = None
        min_overlap = 999
        for other_u in active_u_ids:
            if other_u == u_id:
                continue
            ov = len(lex["native_set"].intersection(topic_lexicons[other_u]["native_set"]))
            if ov < min_overlap:
                min_overlap = ov
                distant_u = other_u

        intruder_word = "outlier_noise"
        if distant_u is not None:
            for cand_w in topic_lexicons[distant_u]["native_words"]:
                if cand_w.lower() not in lex["native_set"]:
                    intruder_word = cand_w
                    break

        candidates = list(native_5) + [intruder_word]
        rng.shuffle(candidates)

        # Extract medoid titles and boundary titles from df
        medoid_titles = []
        boundary_titles = []
        intruder_title = "N/A"
        if df is not None and not df.empty and "unified_topic" in df.columns:
            c_df = df[df["unified_topic"] == u_id]
            if medoid_indices and u_id in medoid_indices:
                for doc_idx in medoid_indices[u_id][:4]:
                    if 0 <= doc_idx < len(df):
                        t_val = str(df.iloc[doc_idx].get("Title", "Untitled")).strip()
                        if t_val and t_val not in medoid_titles:
                            medoid_titles.append(t_val)
            if not medoid_titles and not c_df.empty:
                cons_df = c_df[c_df.get("is_consensus", False) == True] if "is_consensus" in c_df.columns else c_df
                source_df = cons_df if not cons_df.empty else c_df
                medoid_titles = [str(t).strip() for t in source_df.get("Title", pd.Series()).dropna().head(4).tolist()]

            if not c_df.empty:
                b_df = c_df[c_df.get("is_consensus", True) == False] if "is_consensus" in c_df.columns else pd.DataFrame()
                if not b_df.empty:
                    boundary_titles = [str(t).strip() for t in b_df.sort_values(by="topic_confidence", ascending=True).get("Title", pd.Series()).dropna().head(3).tolist()]

            if distant_u is not None:
                other_df = df[df["unified_topic"] == distant_u]
                if not other_df.empty and "Title" in other_df.columns:
                    titles_other = other_df["Title"].dropna().tolist()
                    if titles_other:
                        intruder_title = str(titles_other[0]).strip()

        doc_candidates = list(medoid_titles[:3])
        if intruder_title != "N/A":
            doc_candidates.append(intruder_title)
            rng.shuffle(doc_candidates)

        tasks[u_id] = {
            "u_id": u_id,
            "native_words": native_5,
            "expected_intruder": intruder_word,
            "intrusion_candidates": candidates,
            "source_intruder_topic": distant_u,
            "bert_weighted": lex["bert_weighted"],
            "gsdmm_weighted": lex["gsdmm_weighted"],
            "medoid_titles": medoid_titles,
            "boundary_titles": boundary_titles,
            "doc_intrusion_candidates": doc_candidates,
            "expected_doc_intruder": intruder_title,
        }

    return tasks


