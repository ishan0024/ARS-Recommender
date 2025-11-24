import os
import re
import json
import numpy as np
import torch
import pandas as pd
from collections import Counter

from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = r"C:\Ishan_Projects\ARS\data\Gen_AI Dataset.xlsx"          # training + test dataset
CATALOGUE_PATH = r"C:\Ishan_Projects\ARS\data\catalogue_summarized.json"

BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

EMBED_CACHE = "catalog_embeddings.npy"

TOP_K_RETRIEVAL = 30
TOP_K_FINAL = 10


# ============================================================
# LOAD & PARSE TRAINING DATA FOR KEYWORDS
# ============================================================

def tokenize(text):
    return re.findall(r"[a-zA-Z]+" , text.lower())

def extract_keywords_from_training():
    df = pd.read_excel(DATASET_PATH, sheet_name="Train-Set")

    all_words = []
    for q in df["Query"].dropna():
        all_words += tokenize(q)

    # Remove common stopwords
    stop = {
        "and","the","to","of","a","in","for","with","you","an","on","is","be",
        "can","at","are","that","as","by","or","i","it","we","they","this","those",
        "your","our","will","shall","from","about"
    }

    keywords = [w for w, c in Counter(all_words).most_common(400)
                if w not in stop and len(w) > 3]

    # Extract role-type keywords
    ROLE_KEYWORDS = {
        "developer","engineering","engineer","java","python","frontend","backend",
        "fullstack","programmer","software","tech","technical","cloud","devops",

        "analyst","analytics","data","insights","research","quantitative","excel",

        "marketing","brand","digital","growth","advertising","campaign",

        "sales","customer","persuasion","communication","inside","outbound",

        "manager","lead","leadership","supervisor","executive","senior","director"
    }

    # Experience level keywords
    LEVEL_KEYWORDS = {
        "entry","junior","graduate","fresher","associate",
        "mid","intermediate","experienced","senior","expert"
    }

    # Skill keywords
    SKILL_KEYWORDS = {
        "communication","problem","critical","analytical","verbal","logical",
        "reasoning","numerical","personality","aptitude","cognitive","business"
    }

    # Time constraints
    TIME_KEYWORDS = {"hour","minutes","quick","short","sift","timed"}

    return keywords, ROLE_KEYWORDS, LEVEL_KEYWORDS, SKILL_KEYWORDS, TIME_KEYWORDS


TRAIN_KEYWORDS, ROLE_KEYWORDS, LEVEL_KEYWORDS, SKILL_KEYWORDS, TIME_KEYWORDS = extract_keywords_from_training()


# ============================================================
# LOAD CATALOGUE JSON
# ============================================================

def load_catalogue():
    with open(CATALOGUE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = []
    for entry in data:

        # Build a text representation using multiple fields
        text_repr = (
            f"Name: {entry.get('name', '')} | "
            f"Category: {entry.get('category', '')} | "
            f"Summary: {entry.get('summary', '')} | "
            f"Skills: {', '.join(entry.get('skills', []))} | "
            f"Description: {entry.get('description', '')}"
        )

        items.append({
            "id": entry.get("id", ""),
            "name": entry.get("name", ""),
            "url": entry.get("url", ""),
            "category": entry.get("category", ""),
            "skills": entry.get("skills", []),
            "summary": entry.get("summary", ""),
            "description": entry.get("description", ""),
            "text": text_repr
        })

    return items



catalogue = load_catalogue()
catalog_texts = [item["text"] for item in catalogue]
catalog_urls = [item["url"] for item in catalogue]


# ============================================================
# LOAD MODELS
# ============================================================

print("Loading bi-encoder...")
bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)

print("Loading cross-encoder...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ce_tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER_MODEL)
ce_model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_MODEL)
ce_model.to(device)


# ============================================================
# PRECOMPUTE CATALOG EMBEDDINGS
# ============================================================

if os.path.exists(EMBED_CACHE):
    catalog_embeddings = torch.tensor(np.load(EMBED_CACHE))
else:
    catalog_embeddings = bi_encoder.encode(
        catalog_texts, convert_to_tensor=True, show_progress_bar=True
    )
    np.save(EMBED_CACHE, catalog_embeddings.cpu().numpy())


# ============================================================
# QUERY EXPANSION — DATA-DRIVEN
# ============================================================

def expand_query(query: str):
    q = query.lower()
    expansions = []

    # Expand using level keywords
    for k in LEVEL_KEYWORDS:
        if k in q:
            expansions.append(k)

    # Expand using role keywords
    for k in ROLE_KEYWORDS:
        if k in q:
            expansions.append(k)

    # Expand using skill keywords
    for k in SKILL_KEYWORDS:
        if k in q:
            expansions.append(k)

    # Expand using time keywords
    for k in TIME_KEYWORDS:
        if k in q:
            expansions.append("short test")
            expansions.append("sift-out assessment")

    # Add top training keywords (general relevance)
    expansions += TRAIN_KEYWORDS[:20]

    expansions = list(dict.fromkeys(expansions))  # remove duplicates, keep order

    return query + " || " + " ; ".join(expansions)


# ============================================================
# KEYWORD BOOSTING (DATA-DRIVEN)
# ============================================================

def build_boost_map():
    boosts = {}

    # Boost role keywords higher
    for k in ROLE_KEYWORDS:
        boosts[k] = 2.5

    # Boost levels moderately
    for k in LEVEL_KEYWORDS:
        boosts[k] = 1.5

    # Boost skills slightly
    for k in SKILL_KEYWORDS:
        boosts[k] = 1.0

    # Boost time constraints strongly
    for k in TIME_KEYWORDS:
        boosts[k] = 2.0

    return boosts


BOOST_MAP = build_boost_map()

PENALTY_MAP = {
    "manager": -1.0,
    "executive": -1.0,
    "director": -1.0,
}


def apply_keyword_boosts(urls, scores):
    adjusted = []

    for url, score in zip(urls, scores):
        u = url.lower()
        s = float(score)

        # Apply boosts
        for k, v in BOOST_MAP.items():
            if k in u:
                s += v

        # Apply penalties
        for k, v in PENALTY_MAP.items():
            if k in u:
                s += v

        adjusted.append(s)

    return np.array(adjusted)


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def cross_encoder_scores(query, texts):
    enc = ce_tokenizer(
        [query] * len(texts),
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        out = ce_model(**enc)
        return out.logits.squeeze(-1).cpu().numpy()


# ============================================================
# MAIN RECOMMENDER FUNCTION
# ============================================================

def recommend_assessments(query: str, top_k_final=TOP_K_FINAL):

    expanded = expand_query(query)

    q_emb = bi_encoder.encode(expanded, convert_to_tensor=True)
    cos_scores = util.cos_sim(q_emb, catalog_embeddings)[0]

    top_results = torch.topk(cos_scores, k=min(TOP_K_RETRIEVAL, len(catalog_texts)))
    idxs = top_results.indices.cpu().numpy().tolist()

    candidate_texts = [catalog_texts[i] for i in idxs]
    candidate_urls = [catalog_urls[i] for i in idxs]

    ce_scores = cross_encoder_scores(query, candidate_texts)

    boosted_scores = apply_keyword_boosts(candidate_urls, ce_scores)

    sorted_idx = np.argsort(-boosted_scores)[:top_k_final]
    final_idxs = [idxs[i] for i in sorted_idx]

    results = []
    for idx in final_idxs:
        results.append({
            "title": catalogue[idx]["name"],
            "url": catalogue[idx]["url"],
            "score": float(boosted_scores[sorted_idx[list(final_idxs).index(idx)]])
        })

    return results


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":
    query = "I need to hire a mid-level marketing analyst with strong communication skills"
    results = recommend_assessments(query)
    print(json.dumps(results, indent=2))
