import json
import numpy as np
from sentence_transformers import SentenceTransformer
from recommendation_pipeline import recommend_assessments
import faiss
import os

# ---- File paths ----
DATA_PATH = r"C:\Ishan_Projects\ARS\data\catalogue_summarized.json"
INDEX_PATH = r"C:\Ishan_Projects\ARS\data\faiss_index.bin"

# ---- Load the data ----
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Combine summary + skills + category for embeddings
texts = []
metadata = []

for item in data:
    combined_text = f"{item.get('summary','')} {item.get('category','')} {' '.join(item.get('skills', []))}"
    texts.append(combined_text.strip())
    metadata.append({
        "id": item.get("id", ""),
        "name": item.get("name", ""),
        "url": item.get("url", ""),
        "summary": item.get("summary", ""),
        "category": item.get("category", ""),
        "skills": item.get("skills", [])
    })

print(f"[INFO] Loaded {len(texts)} assessment entries.")

# ---- Load the free embedding model ----
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("[INFO] Generating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)

# ---- Create FAISS index ----
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)
faiss.write_index(index, INDEX_PATH)
print(f"[INFO] Index built and saved to {INDEX_PATH}")

# ---- Query function ----
def search(query, top_k=5):
    q_emb = model.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(q_emb, top_k)
    results = []
    for i, idx in enumerate(idxs[0]):
        item = metadata[idx]
        results.append({
            "rank": i + 1,
            "name": item["name"],
            "category": item["category"],
            "skills": item["skills"],
            "score": float(scores[0][i]),
            "url": item["url"],
            "summary": item["summary"]
        })
    return results

# ---- Interactive query ----
if __name__ == "__main__":
    print("\n[READY] Enter your search query (type 'exit' to quit):\n")
    while True:
        query = input("🔍 Search: ").strip()
        if query.lower() == "exit":
            print("Exiting search.")
            break
        #results = search(query)
        results = recommend_assessments(query)
        print("\nTop Results:")
        '''for r in results:
            #print(f"\n#{r['rank']}: {r['name']}")
            print(f"   Category: {r['category']}")
            print(f"   Skills: {', '.join(r['skills'])}")
            #print(f"   Score: {r['score']:.3f}")
            print(f"   Summary: {r['summary']}")
            print(f"   URL: {r['url']}")
        print("-" * 60)'''
        for r in results:
            print(f" Name: {r['name']}")
            print(f"   Url: {r['url']}")
            print(f"   Score: {r['score']}") 
        
                  