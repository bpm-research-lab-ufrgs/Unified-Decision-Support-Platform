import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
warnings.filterwarnings("ignore", message=".*tf.reset_default_graph.*")
warnings.filterwarnings("ignore", message=".*oneDNN.*")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._headers").setLevel(logging.ERROR)
try:
    from huggingface_hub.utils import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
import string
from sklearn.feature_extraction.text import CountVectorizer


def parse_boolean_theme_query(query_str: str) -> dict:
    """
    Parses a Boolean Global Corpus Theme expression supporting AND, OR, NOT,
    parentheses (...), and quoted phrases "...".
    Example: '"artificial intelligence" AND ("business process management" OR "BPM") NOT "robotics"'

    Theoretical Grounding:
      - Monroe, Colaresi, & Quinn (2008, Political Analysis): Prior-informed lexical fighting words
        and background domain term neutralization.
      - Pham et al. (2024, NAACL - TopicGPT): Hierarchical macro-domain anchoring in LLM prompts.

    Returns a dict with:
      - raw_query: cleaned query string
      - positive_phrases: list of multi-word or single-word positive operands (AND/OR)
      - positive_tokens: list of individual unigrams in positive scope
      - negative_phrases: list of multi-word or single-word negative operands (NOT)
      - negative_tokens: list of individual unigrams in negative scope
      - neutralization_terms: combined positive terms to neutralize as ubiquitous corpus background priors
    """
    result = {
        "raw_query": "",
        "positive_phrases": [],
        "positive_tokens": [],
        "negative_phrases": [],
        "negative_tokens": [],
        "neutralization_terms": [],
    }
    if not query_str or not str(query_str).strip():
        return result

    raw = str(query_str).strip()
    result["raw_query"] = raw

    # Tokenize into: quoted strings, parentheses, operators (AND, OR, NOT), or bare words
    token_pattern = re.compile(r'"([^"]+)"|\'([^\']+)\'|(\()|(\))|\b(AND|OR|NOT)\b|([^\s()"\']+)', re.IGNORECASE)
    matches = token_pattern.findall(raw)

    # Track negation state with a parenthesis stack
    # stack holds booleans indicating whether the enclosing group was preceded by NOT
    neg_stack = [False]
    next_negated = False

    pos_phrases = []
    neg_phrases = []

    for m in matches:
        dq, sq, lparen, rparen, op, word = m
        if lparen:
            effective_neg = neg_stack[-1] ^ next_negated
            neg_stack.append(effective_neg)
            next_negated = False
        elif rparen:
            if len(neg_stack) > 1:
                neg_stack.pop()
            next_negated = False
        elif op:
            op_upper = op.upper()
            if op_upper == "NOT":
                next_negated = not next_negated
            else:
                # AND / OR resets local unary NOT
                next_negated = False
        else:
            phrase = (dq or sq or word).strip().lower()
            phrase_clean = phrase.translate(str.maketrans("", "", string.punctuation)).strip()
            if not phrase_clean:
                continue
            is_neg = neg_stack[-1] ^ next_negated
            next_negated = False
            if is_neg:
                if phrase_clean not in neg_phrases:
                    neg_phrases.append(phrase_clean)
            else:
                if phrase_clean not in pos_phrases:
                    pos_phrases.append(phrase_clean)

    pos_tokens = []
    for p in pos_phrases:
        for w in p.split():
            if len(w) > 2 and w not in pos_tokens:
                pos_tokens.append(w)

    neg_tokens = []
    for p in neg_phrases:
        for w in p.split():
            if len(w) > 2 and w not in neg_tokens:
                neg_tokens.append(w)

    result["positive_phrases"] = pos_phrases
    result["positive_tokens"] = pos_tokens
    result["negative_phrases"] = neg_phrases
    result["negative_tokens"] = neg_tokens
    result["neutralization_terms"] = list(dict.fromkeys(pos_phrases + pos_tokens))
    return result


def evaluate_negative_query_contamination(docs: list[str], parsed_query: dict) -> list[int]:
    """
    Counts how many negative (`NOT`) phrases/tokens from a Boolean Global Theme query
    appear in each document. Used to penalize out-of-scope contamination during
    confidence scoring and flag potential scope violations in the audit log.
    """
    if not parsed_query:
        return [0] * len(docs)
    neg_phrases = parsed_query.get("negative_phrases", [])
    if not neg_phrases:
        return [0] * len(docs)

    patterns = [re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE) for p in neg_phrases if p]
    counts = []
    for d in docs:
        if not d or pd.isna(d):
            counts.append(0)
            continue
        s = str(d)
        hits = sum(1 for pat in patterns if pat.search(s))
        counts.append(hits)
    return counts


def preprocess_for_gsdmm(texts, max_tf_per_doc: int = 2, extra_stopwords: list[str] = None):
    """
    Preprocess texts specifically for GSDMM (Bag of Words).
    Requires tokenization, stopword removal, and intra-document term frequency capping
    (max_tf_per_doc=2, per Yin & Wang, 2014; Qiang et al., 2020) so repeated abstract words
    do not dominate the Dirichlet-Multinomial likelihood.
    """
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        
    stop_words = set(stopwords.words("english")).union(set(stopwords.words("portuguese")))
    custom_stopwords = {
        "sobre", "estudo", "uso", "artigo", "paper", "study", "using", "results", "analysis",
        "error", "errors", "500", "server", "please", "try", "again", "later", "thats", "all",
        "know", "there", "was", "an", "errorthere", "laterthats", "error1500thats", "unavailable",
        "internal", "http", "status", "forbidden", "bad", "gateway", "request", "failed"
    }
    stop_words = stop_words.union(custom_stopwords)
    if extra_stopwords:
        for sw in extra_stopwords:
            for token in str(sw).lower().split():
                stop_words.add(token.strip())

    tokenized_docs = []
    for text in texts:
        if pd.isna(text):
            tokenized_docs.append([])
            continue
            
        # Lowercase and remove punctuation
        text = str(text).lower().translate(str.maketrans('', '', string.punctuation))
        raw_tokens = [w for w in text.split() if w.isalpha() and w not in stop_words and len(w) > 2]
        if max_tf_per_doc is not None and max_tf_per_doc > 0:
            counts = {}
            capped_tokens = []
            for w in raw_tokens:
                c = counts.get(w, 0)
                if c < max_tf_per_doc:
                    capped_tokens.append(w)
                    counts[w] = c + 1
            tokenized_docs.append(capped_tokens)
        else:
            tokenized_docs.append(raw_tokens)
        
    return tokenized_docs


def run_bertopic(
    docs,
    min_topic_size=15,
    nr_topics=None,
    random_state=42,
    cluster_selection_method="eom",
    max_cluster_size_ratio=0.35,
    top_n_words=25,
    ngram_range=(1, 2),
    extra_stopwords=None,
    return_weights=False
):
    """
    Run BERTopic on the provided documents using literature-grounded hyperparameters
    (Grootendorst, 2022; McInnes et al., 2017; McInnes et al., 2018; Campello et al., 2013):
      - UMAP: n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=random_state
      - HDBSCAN: proportional min_cluster_size floor (preventing micro-leaf + 1 mega-root collapse),
                 decoupled min_samples, max_cluster_size cap, configurable 'eom' or 'leaf' selection
      - c-TF-IDF: ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True) with (1,2) n-grams
    """
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    from hdbscan import HDBSCAN
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer

    # Fill NAs
    docs = [str(d) if pd.notna(d) else "" for d in docs]
    n_docs = len(docs)
    
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        
    stop_words = list(stopwords.words("english")) + list(stopwords.words("portuguese"))
    
    custom_stopwords = [
        "sobre", "estudo", "uso", "artigo", "paper", "study", "using", "results", "analysis",
        "error", "errors", "500", "server", "please", "try", "again", "later", "thats", "all",
        "know", "there", "was", "an", "errorthere", "laterthats", "error1500thats", "unavailable",
        "internal", "http", "status", "forbidden", "bad", "gateway", "request", "failed"
    ]
    stop_words.extend(custom_stopwords)
    if extra_stopwords:
        for sw in extra_stopwords:
            for token in str(sw).lower().split():
                if token not in stop_words:
                    stop_words.append(token)
    stop_words = list(dict.fromkeys(stop_words))
    
    vectorizer_model = CountVectorizer(
        stop_words=stop_words,
        ngram_range=ngram_range,
        min_df=2 if n_docs >= 20 else 1
    )

    ctfidf_model = ClassTfidfTransformer(
        bm25_weighting=True,
        reduce_frequent_words=True
    )
    
    # Proportional floor when nr_topics is active (avoids forcing min_cluster_size=5 on large corpora)
    if nr_topics is not None:
        actual_min_size = max(5, int(min_topic_size * 0.65)) if min_topic_size > 5 else max(2, int(min_topic_size))
    else:
        actual_min_size = max(2, int(min_topic_size))

    min_samples = max(2, int(actual_min_size * 0.25))
    max_cluster_size = 0
    if max_cluster_size_ratio and 0.05 < float(max_cluster_size_ratio) < 1.0 and n_docs >= 30:
        max_cluster_size = max(actual_min_size * 2, int(float(max_cluster_size_ratio) * n_docs))
    
    n_neighbors = min(15, max(2, n_docs - 1))
    n_components = min(5, max(2, n_docs - 2))
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state
    )
    hdbscan_kwargs = dict(
        min_cluster_size=actual_min_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method if cluster_selection_method in ("eom", "leaf") else "eom",
        prediction_data=True
    )
    if max_cluster_size > actual_min_size:
        hdbscan_kwargs["max_cluster_size"] = max_cluster_size

    hdbscan_model = HDBSCAN(**hdbscan_kwargs)
    
    bertopic_kwargs = dict(
        min_topic_size=actual_min_size,
        top_n_words=top_n_words,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model
    )
    if nr_topics is not None:
        bertopic_kwargs["nr_topics"] = nr_topics

    topic_model = BERTopic(**bertopic_kwargs)
        
    try:
        embeddings = topic_model._extract_embeddings(docs, verbose=False)
        topics, probs = topic_model.fit_transform(docs, embeddings=embeddings)
    except Exception:
        topics, probs = topic_model.fit_transform(docs)
        try:
            embeddings = topic_model._extract_embeddings(docs, verbose=False)
        except Exception:
            embeddings = None
        
    # Extract top words and exact c-TF-IDF weights for each topic
    topic_info = topic_model.get_topic_info()
    topic_words = {}
    topic_word_weights = {}
    for topic_id in topic_info['Topic']:
        if topic_id != -1:
            raw_pairs = topic_model.get_topic(topic_id) or []
            raw_pairs = raw_pairs[:top_n_words]
            words = [ str(word) for word, _ in raw_pairs ]
            max_w = max((float(score) for _, score in raw_pairs), default=1.0)
            if max_w <= 0:
                max_w = 1.0
            weighted_pairs = [
                (str(word), round(float(score) / max_w, 4))
                for word, score in raw_pairs
            ]
            topic_words[topic_id] = words
            topic_word_weights[topic_id] = weighted_pairs

    topic_model.topic_word_weights_ = topic_word_weights
    if return_weights:
        return topic_model, topics, probs, topic_words, embeddings, topic_word_weights
    return topic_model, topics, probs, topic_words, embeddings

from .gsdmm_mgp import MovieGroupProcess

def run_gsdmm(
    tokenized_docs,
    k=15,
    alpha=0.1,
    beta=0.1,
    iter=50,
    random_state=42,
    top_n_words=25,
    return_weights=False
):
    """
    Run GSDMM using the numerically stabilized MovieGroupProcess implementation.
    Default hyperparameters (alpha=0.1, beta=0.1) follow the reference setting of Yin & Wang (2014).
    NOTE: no study verified so far prescribes a validated (alpha, beta) pair for Title + Abstract + Keywords
    corpora; both priors are therefore exposed in the UI (Advanced Settings) and should be tuned with the
    built-in Academic Benchmark (NPMI / Diversity / Size Balance). What differs from the reference
    implementation is numerical: log-space (Log-Sum-Exp) scoring and a per-document term-frequency cap,
    required for 150-250 token documents.
    Extracts top_n_words ordered by topic-specific relevance (Sievert & Shirley, 2014, lambda=0.6)
    along with normalized keyword relevance weights.
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    # Filter empty docs
    valid_doc_indices = []
    valid_docs = []
    for i, doc in enumerate(tokenized_docs):
        if len(doc) > 0:
            valid_docs.append(doc)
            valid_doc_indices.append(i)
            
    if not valid_docs:
        empty_topics = [-1] * len(tokenized_docs)
        empty_probs = [0.0] * len(tokenized_docs)
        if return_weights:
            return None, empty_topics, empty_probs, {}, {}
        return None, empty_topics, empty_probs, {}

    # Build vocabulary and global word counts for relevance weighting (Sievert & Shirley, 2014)
    global_word_counts = Counter(x for doc in valid_docs for x in doc)
    vocab = set(global_word_counts.keys())
    n_terms = max(1, len(vocab))
    total_corpus_tokens = max(1, sum(global_word_counts.values()))
            
    model = MovieGroupProcess(K=k, alpha=alpha, beta=beta, n_iters=iter, random_state=random_state)
    doc_assignments = model.fit(valid_docs, n_terms)
    
    # Retrieve topic assignments and exact normalized posterior probabilities
    doc_topics = [-1] * len(tokenized_docs)
    doc_probs = [0.0] * len(tokenized_docs)
    
    for i, topic_id in enumerate(doc_assignments):
        original_idx = valid_doc_indices[i]
        doc_topics[original_idx] = topic_id
        
        # model.score() returns a normalized posterior probability vector via Log-Sum-Exp
        score = model.score(valid_docs[i])
        best_prob = float(score[topic_id]) if 0 <= topic_id < len(score) else 0.0
        doc_probs[original_idx] = best_prob
        
    # Extract top words and normalized weights per active cluster
    topic_words = {}
    topic_word_weights = {}
    lam = 0.60  # Sievert & Shirley (2014) relevance trade-off between posterior prob and lift
    for k_id in range(k):
        word_counts = model.cluster_word_distribution[k_id]
        if not word_counts:
            continue  # Skip empty clusters
        n_k = max(1, model.cluster_word_count[k_id])
        denom_k = n_k + n_terms * beta
        denom_global = total_corpus_tokens + n_terms * beta

        scored_words = []
        for w, cnt in word_counts.items():
            p_wk = (cnt + beta) / denom_k
            p_w = (global_word_counts.get(w, cnt) + beta) / denom_global
            # Relevance in log space shifted to positive score
            rel_log = lam * np.log(max(1e-12, p_wk)) + (1.0 - lam) * np.log(max(1e-12, p_wk / max(1e-12, p_w)))
            # Convert to positive importance weight proportional to posterior * lift^(1-lam)
            weight_val = float((p_wk ** lam) * ((p_wk / max(1e-12, p_w)) ** (1.0 - lam)))
            scored_words.append((w, weight_val, rel_log))

        scored_words.sort(key=lambda item: item[2], reverse=True)
        top_slice = scored_words[:top_n_words]
        max_w = max((item[1] for item in top_slice), default=1.0)
        if max_w <= 0:
            max_w = 1.0

        topic_words[k_id] = [item[0] for item in top_slice]
        topic_word_weights[k_id] = [
            (item[0], round(float(item[1]) / max_w, 4))
            for item in top_slice
        ]

    model.topic_word_weights_ = topic_word_weights
    if return_weights:
        return model, doc_topics, doc_probs, topic_words, topic_word_weights
    return model, doc_topics, doc_probs, topic_words
