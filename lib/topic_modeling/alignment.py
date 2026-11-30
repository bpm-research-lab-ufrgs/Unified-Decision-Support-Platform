import numpy as np

def calculate_jaccard(list1, list2):
    """Calculate Jaccard similarity between two lists of elements."""
    set1, set2 = set(list1), set(list2)
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0


def calculate_inclusion_index(list1, list2):
    """
    Calculate the Szymkiewicz-Simpson Overlap / Inclusion Index (Cobo et al., 2011, Eq. 4):
      Inc(A, B) = |A n B| / min(|A|, |B|)
    Measures asymmetric containment when a fine-grained sub-cluster is nested within a macro-topic.
    """
    set1, set2 = set(list1), set(list2)
    min_len = min(len(set1), len(set2))
    if min_len == 0:
        return 0.0
    return len(set1.intersection(set2)) / float(min_len)


def calculate_weighted_lexical_similarity(words1, words2, weights1=None, weights2=None):
    """
    Computes a hybrid lexical similarity combining:
      1. Rank/Weight-aware generalized Jaccard (Webber et al., 2010; Greene et al., 2014)
      2. Unigram-decomposed Inclusion Index (Cobo et al., 2011) so BERTopic (1,2)-grams
         and GSDMM unigrams are compared on a common morphological basis.
    Returns a float in [0.0, 1.0].
    """
    if not words1 or not words2:
        return 0.0

    # Build unigram weight maps (using explicit weights if provided, else harmonic rank decay 1/(r+1))
    def _build_weight_map(w_list, w_pairs):
        w_map = {}
        if w_pairs:
            for item in w_pairs:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    term, wt = str(item[0]).lower().strip(), float(item[1])
                else:
                    term, wt = str(item).lower().strip(), 0.5
                for tok in term.split():
                    if len(tok) > 2:
                        w_map[tok] = max(w_map.get(tok, 0.0), max(0.05, wt))
        else:
            for rank, term in enumerate(w_list):
                wt = 1.0 / (1.0 + 0.15 * rank)
                for tok in str(term).lower().strip().split():
                    if len(tok) > 2:
                        w_map[tok] = max(w_map.get(tok, 0.0), wt)
        return w_map

    map1 = _build_weight_map(words1, weights1)
    map2 = _build_weight_map(words2, weights2)
    if not map1 or not map2:
        return 0.0

    all_keys = set(map1.keys()).union(set(map2.keys()))
    min_sum = sum(min(map1.get(k, 0.0), map2.get(k, 0.0)) for k in all_keys)
    max_sum = sum(max(map1.get(k, 0.0), map2.get(k, 0.0)) for k in all_keys)
    weighted_jacc = (min_sum / max_sum) if max_sum > 0 else 0.0

    inc_idx = calculate_inclusion_index(list(map1.keys()), list(map2.keys()))
    return float(0.55 * weighted_jacc + 0.45 * inc_idx)


def align_topics(
    doc_bert_topics,
    doc_gsdmm_topics,
    bertopic_words,
    gsdmm_words,
    similarity_threshold=0.30,
    min_topic_size=2,
    bert_word_weights=None,
    gsdmm_word_weights=None
):
    """
    Align topics using a Consensus-Centric Many-to-One architecture where BERTopic is the leader,
    governed by a minimum hybrid similarity threshold. Top-term overlap as the basis for matching topics
    follows Greene et al. (2014) and Cobo et al. (2011). The cut-off itself (default 0.30) is an engineering
    choice: the literature does not prescribe a universal value, so it is exposed for sensitivity analysis.

    For each candidate pair (B_i, G_j):
      - S_doc = 0.50 * Jaccard(D_Bi, D_Gj) + 0.50 * Inclusion(D_Bi, D_Gj)
      - S_lex = WeightedLexicalSimilarity(W_Bi, W_Gj)
      - S_align = 0.60 * S_doc + 0.40 * S_lex

    A GSDMM topic G_j is merged into its best BERTopic leader B_i ONLY if S_align >= similarity_threshold.
    GSDMM clusters falling below similarity_threshold are rejected from forced lexical fusion
    (mapped to -1 in gsdmm_to_unified so their documents are resolved cleanly by Pass 2 semantic
    centroid inference without polluting the leader topic's vocabulary).
    """
    bert_ids = list(bertopic_words.keys())
    gsdmm_ids = list(gsdmm_words.keys())
    
    # Map topics to sets of document indices for overlap calculation
    bert_docs = {b_id: set() for b_id in bert_ids}
    gsdmm_docs = {g_id: set() for g_id in gsdmm_ids}
    
    for idx, b_topic in enumerate(doc_bert_topics):
        if b_topic in bert_docs:
            bert_docs[b_topic].add(idx)
            
    for idx, g_topic in enumerate(doc_gsdmm_topics):
        if g_topic in gsdmm_docs:
            gsdmm_docs[g_topic].add(idx)
            
    unified_mapping = {}
    bert_to_unified = {}
    gsdmm_to_unified = {}
    
    unified_id = 0
    
    # Step 1: Every valid BERTopic cluster becomes a unified macro-topic (Leader)
    for b_id in bert_ids:
        bert_to_unified[b_id] = unified_id
        unified_mapping[unified_id] = {
            'bertopic_id': b_id,
            'gsdmm_ids': [],
            'gsdmm_id': None,
            'similarities': [],
            'rejected_gsdmm_candidates': []
        }
        unified_id += 1
        
    # Step 2: Evaluate every GSDMM cluster against BERTopic leaders and enforce similarity_threshold
    eff_threshold = float(similarity_threshold) if similarity_threshold is not None else 0.0
    for g_id in gsdmm_ids:
        best_b_id = None
        best_sim = -1.0
        
        g_w = gsdmm_words.get(g_id, [])
        g_wt = gsdmm_word_weights.get(g_id) if isinstance(gsdmm_word_weights, dict) else None
        g_doc_list = list(gsdmm_docs[g_id])
        
        for b_id in bert_ids:
            b_doc_list = list(bert_docs[b_id])
            doc_jacc = calculate_jaccard(b_doc_list, g_doc_list)
            doc_inc = calculate_inclusion_index(b_doc_list, g_doc_list)
            doc_sim = 0.50 * doc_jacc + 0.50 * doc_inc

            b_w = bertopic_words.get(b_id, [])
            b_wt = bert_word_weights.get(b_id) if isinstance(bert_word_weights, dict) else None
            word_sim = calculate_weighted_lexical_similarity(b_w, g_w, b_wt, g_wt)

            combined_sim = 0.60 * doc_sim + 0.40 * word_sim
            
            if combined_sim > best_sim:
                best_sim = combined_sim
                best_b_id = b_id
                
        # Enforce minimum alignment threshold (engineering default; see align_topics docstring)
        if best_b_id is not None and best_sim >= eff_threshold:
            u_id = bert_to_unified[best_b_id]
            gsdmm_to_unified[g_id] = u_id
            unified_mapping[u_id]['gsdmm_ids'].append(g_id)
            if unified_mapping[u_id].get('gsdmm_id') is None:
                unified_mapping[u_id]['gsdmm_id'] = g_id
            unified_mapping[u_id]['similarities'].append(round(max(0.0, float(best_sim)), 4))
        else:
            # Reject spurious low-similarity merge; documents will be resolved via Pass 2 centroids
            gsdmm_to_unified[g_id] = -1
            if best_b_id is not None:
                u_id = bert_to_unified[best_b_id]
                unified_mapping[u_id]['rejected_gsdmm_candidates'].append(
                    {'gsdmm_id': g_id, 'similarity': round(max(0.0, float(best_sim)), 4)}
                )
            
    return bert_to_unified, gsdmm_to_unified, unified_mapping


def assign_unified_topics(
    doc_bert_topics, 
    doc_gsdmm_topics, 
    bert_to_unified, 
    gsdmm_to_unified, 
    unified_mapping=None, 
    doc_embeddings=None, 
    min_confidence=0.50, 
    min_topic_size=2,
    size_balance_penalty=0.08,
    negative_contamination=None
):
    """
    Two-Pass Consensus-Driven Topic Assignment & Refinement Pipeline:
      Pass 1: Detects pure Consensus Core documents (both models agree on an aligned macro-theme).
      Pass 2: Constructs high-purity topic centroids from consensus cores and uses
              size-regularized cosine similarity (Banerjee & Ghosh, 2006) to resolve
              boundary, single-model, and unaligned-GSDMM documents without mega-cluster attraction bias.
    Returns: (unified_topics, confidences, secondary_topics, is_consensus_list)
    """
    n_docs = len(doc_bert_topics)
    unified_topics = [-1] * n_docs
    confidences = [0.0] * n_docs
    secondary_topics = [None] * n_docs
    is_consensus = [False] * n_docs
    
    # --- PASS 1: Identify Consensus Cores & Initial Assignments ---
    for i in range(n_docs):
        b_topic = doc_bert_topics[i]
        g_topic = doc_gsdmm_topics[i]
        b_uni = bert_to_unified.get(b_topic, -1)
        g_uni = gsdmm_to_unified.get(g_topic, -1)
        
        if b_uni == g_uni and b_uni != -1:
            # Full Consensus: Both models agree on this macro-theme
            unified_topics[i] = b_uni
            confidences[i] = 1.0
            secondary_topics[i] = None
            is_consensus[i] = True
        elif b_uni != -1 and g_uni != -1:
            # Divergence: Models placed document in different aligned clusters
            unified_topics[i] = b_uni
            confidences[i] = 0.65
            secondary_topics[i] = g_uni
            is_consensus[i] = False
        elif b_uni != -1:
            # BERTopic-only valid (or GSDMM cluster was rejected below similarity_threshold)
            unified_topics[i] = b_uni
            confidences[i] = 0.82
            secondary_topics[i] = None
            is_consensus[i] = False
        elif g_uni != -1:
            # GSDMM-only valid (BERTopic flagged as -1 outlier, but GSDMM matched an aligned cluster)
            unified_topics[i] = g_uni
            confidences[i] = 0.75
            secondary_topics[i] = None
            is_consensus[i] = False
        else:
            unified_topics[i] = -1
            confidences[i] = 0.0
            secondary_topics[i] = None
            is_consensus[i] = False

    # --- PASS 2: Size-Regularized Centroid Inference for Boundary & Ambiguous Documents ---
    if doc_embeddings is not None and len(doc_embeddings) == n_docs:
        embeddings = np.array(doc_embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_embeddings = embeddings / norms
        
        active_u_ids = sorted(list(set(t for t in unified_topics if t != -1)))
        
        # Build consensus centroid for each active topic
        centroids = {}
        cluster_counts = {}
        for u_id in active_u_ids:
            all_indices = [idx for idx in range(n_docs) if unified_topics[idx] == u_id]
            cluster_counts[u_id] = len(all_indices)
            core_indices = [idx for idx in range(n_docs) if is_consensus[idx] and unified_topics[idx] == u_id]
            if len(core_indices) >= 2:
                cent = np.mean(norm_embeddings[core_indices], axis=0)
            else:
                cent = np.mean(norm_embeddings[all_indices], axis=0) if all_indices else None
                
            if cent is not None:
                c_norm = np.linalg.norm(cent)
                if c_norm > 0:
                    centroids[u_id] = cent / c_norm
                    
        # Re-evaluate all non-consensus documents against consensus centroids
        if centroids:
            c_keys = list(centroids.keys())
            c_matrix = np.array([centroids[k] for k in c_keys], dtype=np.float32)  # (K, dim)
            total_active_docs = max(1, sum(cluster_counts.values()))
            ideal_share = 1.0 / max(1, len(c_keys))
            gamma = float(size_balance_penalty) if size_balance_penalty is not None else 0.08

            # Size-balance regularization vector (Banerjee & Ghosh, 2006):
            # penalizes oversized clusters from absorbing ambiguous boundary documents
            size_penalties = np.array([
                gamma * max(0.0, (cluster_counts.get(k, 0) / total_active_docs) - ideal_share)
                for k in c_keys
            ], dtype=np.float32)
            
            for idx in range(n_docs):
                if not is_consensus[idx]:
                    doc_vec = norm_embeddings[idx]  # (dim,)
                    raw_sims = np.dot(c_matrix, doc_vec)  # (K,)
                    reg_sims = raw_sims - size_penalties
                    
                    best_k_idx = int(np.argmax(reg_sims))
                    best_raw_sim = float(raw_sims[best_k_idx])
                    best_reg_sim = float(reg_sims[best_k_idx])
                    best_target_u_id = c_keys[best_k_idx]
                    
                    cur_u_id = unified_topics[idx]
                    if cur_u_id == -1:
                        # Rescue outlier if it has strong semantic affinity with a consensus centroid
                        if best_raw_sim >= 0.52:
                            unified_topics[idx] = best_target_u_id
                            confidences[idx] = round(min(0.78, max(0.55, float(0.35 + 0.50 * best_raw_sim))), 2)
                        continue

                    cur_k_idx = c_keys.index(cur_u_id) if cur_u_id in c_keys else -1
                    cur_raw_sim = float(raw_sims[cur_k_idx]) if cur_k_idx != -1 else 0.0
                    cur_reg_sim = float(reg_sims[cur_k_idx]) if cur_k_idx != -1 else 0.0
                    
                    # Evaluate migration FIRST (fixes previous cur_sim >= 0.30 short-circuit bug)
                    if best_target_u_id != cur_u_id and best_reg_sim > cur_reg_sim + 0.08 and best_raw_sim >= 0.35:
                        secondary_topics[idx] = cur_u_id
                        unified_topics[idx] = best_target_u_id
                        confidences[idx] = round(min(0.88, max(0.65, float(0.45 + 0.45 * best_raw_sim))), 2)
                    elif cur_raw_sim >= 0.35:
                        confidences[idx] = round(min(0.92, max(0.70, float(0.50 + 0.45 * cur_raw_sim))), 2)
                    else:
                        # True interdisciplinary boundary document with weak centroid pull
                        confidences[idx] = round(max(0.52, float(0.40 + 0.40 * max(cur_raw_sim, best_raw_sim))), 2)

    # --- APPLY OPTIONAL BOOLEAN NEGATIVE-QUERY CONTAMINATION PENALTY ---
    if negative_contamination is not None and len(negative_contamination) == n_docs:
        for i in range(n_docs):
            neg_hits = int(negative_contamination[i])
            if neg_hits > 0 and unified_topics[i] != -1:
                confidences[i] = round(max(0.0, confidences[i] - 0.15 * neg_hits), 2)
                if confidences[i] < min_confidence:
                    is_consensus[i] = False
                        
    # --- ENFORCE MIN_CONFIDENCE THRESHOLD ---
    for i in range(n_docs):
        if confidences[i] < min_confidence:
            unified_topics[i] = -1
            confidences[i] = 0.0
            secondary_topics[i] = None
            is_consensus[i] = False
            
    # --- ENFORCE MIN_TOPIC_SIZE THRESHOLD ---
    if min_topic_size is not None and min_topic_size > 1:
        topic_counts = {}
        for u_id in unified_topics:
            if u_id != -1:
                topic_counts[u_id] = topic_counts.get(u_id, 0) + 1
                
        invalid_topics = {u_id for u_id, count in topic_counts.items() if count < min_topic_size}
        for i in range(n_docs):
            if unified_topics[i] in invalid_topics:
                unified_topics[i] = -1
                confidences[i] = 0.0
                secondary_topics[i] = None
                is_consensus[i] = False
                
    return unified_topics, confidences, secondary_topics, is_consensus


def extract_cluster_medoids(unified_topics, is_consensus, doc_embeddings=None, top_n=5):
    """
    Identifies the top_n most representative (medoid) document indices for each active unified topic,
    ranked by cosine similarity to the cluster's Consensus Core Centroid (prioritizing consensus docs).
    Used for grounding GenAI topic naming prompts and qualitative human/LLM auditing.
    Returns: {u_id: [doc_idx_1, doc_idx_2, ...]}
    """
    n_docs = len(unified_topics)
    active_u_ids = sorted(list(set(t for t in unified_topics if t != -1)))
    medoids = {}

    if doc_embeddings is not None and len(doc_embeddings) == n_docs:
        embeddings = np.array(doc_embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_embeddings = embeddings / norms

        for u_id in active_u_ids:
            all_idx = [i for i in range(n_docs) if unified_topics[i] == u_id]
            if not all_idx:
                continue
            core_idx = [i for i in all_idx if is_consensus and i < len(is_consensus) and is_consensus[i]]
            ref_idx = core_idx if len(core_idx) >= 2 else all_idx
            cent = np.mean(norm_embeddings[ref_idx], axis=0)
            c_norm = np.linalg.norm(cent)
            if c_norm > 0:
                cent = cent / c_norm
            sims = np.dot(norm_embeddings[all_idx], cent)
            # Prioritize consensus core documents with a +0.10 bonus in ranking
            scored = []
            for local_pos, doc_i in enumerate(all_idx):
                bonus = 0.10 if (is_consensus and doc_i < len(is_consensus) and is_consensus[doc_i]) else 0.0
                scored.append((doc_i, float(sims[local_pos]) + bonus))
            scored.sort(key=lambda x: x[1], reverse=True)
            medoids[u_id] = [doc_i for doc_i, _ in scored[:top_n]]
    else:
        for u_id in active_u_ids:
            all_idx = [i for i in range(n_docs) if unified_topics[i] == u_id]
            core_idx = [i for i in all_idx if is_consensus and i < len(is_consensus) and is_consensus[i]]
            ordered = core_idx + [i for i in all_idx if i not in set(core_idx)]
            medoids[u_id] = ordered[:top_n]

    return medoids
