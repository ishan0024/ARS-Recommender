import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, util

# Paths
DATA_PATH = Path(r"C:\Ishan_Projects\ARS\data\catalogue_with_types_clean.json")

# Load model (small + free)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load data
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Pre-compute embeddings once
for item in data:
    text = f"{item['name']} {item.get('description','')} {item.get('category','')} {', '.join(item.get('skills', []))}"
    item["embedding"] = model.encode(text)

# Query-type classifier
def classify_query_intent_multi(query):
    q = query.lower()
    active_types = {t: False for t in ["A","B","C","D","E","K","P","S"]}

    # Ability & Aptitude
    if any(k in q for k in ["reasoning", "logical", "numerical", "verbal", "aptitude", "cognitive"]):
        active_types["A"] = True

    # Biodata & Situational Judgement
    if any(k in q for k in ["judgement", "situational", "scenario", "biodata", "response", "decision making"]):
        active_types["B"] = True

    # Competencies
    if any(k in q for k in ["competency", "skills assessment", "problem solving", "collaboration", "initiative"]):
        active_types["C"] = True

    # Development & 360
    if any(k in q for k in ["feedback", "development", "growth", "peer review", "self assessment", "coaching"]):
        active_types["D"] = True

    # Assessment Exercises
    if any(k in q for k in ["exercise", "simulation exercise", "case study", "assessment center"]):
        active_types["E"] = True

    # Knowledge & Skills
    if any(k in q for k in ["technical", "programming", "coding", "software", "engineering", "it", "developer", "data", "test", "knowledge"]):
        active_types["K"] = True

    # Personality & Behavior
    if any(k in q for k in ["leadership", "teamwork", "motivation", "communication", "behavioral", "interpersonal", "personality"]):
        active_types["P"] = True

    # Simulations
    if any(k in q for k in ["simulation", "interactive", "virtual scenario", "realistic", "roleplay"]):
        active_types["S"] = True

    # If none detected → treat as Mixed (boost all)
    if not any(active_types.values()):
        active_types = {t: True for t in active_types}

    return active_types


# Search
def recommend(query, top_n=5):
    query_emb = model.encode(query)
    query_types = classify_query_intent_multi(query)
    results = []

    for d in data:
        score = util.cos_sim(query_emb, d["embedding"]).item()
        d_type = d.get("test_type", "Mixed")

        # Handle multiple tags per item if present (some have C,P,A,B combos)
        if isinstance(d_type, list):
            item_types = d_type
        elif isinstance(d_type, str):
            item_types = [x.strip() for x in d_type.split(",") if x.strip()]
        else:
            item_types = []

        # Boost for any active type
        if any(query_types.get(t, False) for t in item_types):
            score *= 1.1
        elif "Mixed" in item_types:
            score *= 1.0
        else:
            score *= 0.9

        results.append((score, d))

    # Sort and display
    top = sorted(results, key=lambda x: x[0], reverse=True)[:top_n]
    print(f"\n🔍 Query: {query}\nDetected Types: {', '.join([k for k,v in query_types.items() if v])}")
    for i,(score,item) in enumerate(top,1):
        print(f"\n#{i}: {item['name']} [{item.get('test_type')}] ({score:.3f})")
        print(f"→ {item['url']}\n{item.get('summary','')}")
    return top


# Example interactive mode
if __name__ == "__main__":
    while True:
        q = input("\nEnter a query (or 'exit'): ")
        if q.lower() == "exit":
            break
        recommend(q)
