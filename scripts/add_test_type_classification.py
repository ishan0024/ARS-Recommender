import pandas as pd
import json
from pathlib import Path

# ============= Paths =============
BASE_DIR = Path(r"C:\Ishan_Projects\ARS\data")
INPUT_JSON = BASE_DIR / "catalogue_summarized.json"  # or use "catalogue_enriched_final.json" if merged
OUTPUT_JSON = BASE_DIR / "catalogue_with_types.json"
OUTPUT_CSV = BASE_DIR / "catalogue_with_types.csv"


# ============= Core Function =============
def enrich_with_test_type(df):
    """Add test_type field (K, P, C, Mixed) based on keywords."""
    
    def classify(row):
        text = f"{row.get('name', '')} {row.get('category', '')} {row.get('description', '')}".lower()

        # Technical / Knowledge keywords (K)
        k_keywords = [
            'programming', 'development', 'technical', 'java', 'python', 'sql',
            'data', 'engineering', 'coding', 'testing', 'software', 'it', 'network',
            'developer', 'technology', 'system', 'database'
        ]

        # Personality / Behavioral keywords (P)
        p_keywords = [
            'personality', 'opq', 'motivation', 'leadership', 'scenarios',
            'behavioral', 'management', 'judgement', 'teamwork', 'communication',
            'interpersonal', 'emotional', 'collaboration', 'decision making'
        ]

        # Cognitive (C)
        c_keywords = ['reasoning', 'cognitive', 'aptitude', 'verbal', 'numerical', 'logical']

        k_score = sum(1 for kw in k_keywords if kw in text)
        p_score = sum(1 for kw in p_keywords if kw in text)
        c_score = sum(1 for kw in c_keywords if kw in text)

        # Decide type
        if max(k_score, p_score, c_score) == 0:
            return "Mixed"
        elif k_score > p_score and k_score > c_score:
            return "K"
        elif p_score > k_score and p_score > c_score:
            return "P"
        elif c_score > k_score and c_score > p_score:
            return "C"
        else:
            return "Mixed"

    df["test_type"] = df.apply(classify, axis=1)
    return df


# ============= Main Script =============
def main():
    print("[INFO] Loading dataset...")
    df = pd.read_json(INPUT_JSON)

    print(f"[INFO] Loaded {len(df)} assessments.")
    df = enrich_with_test_type(df)

    print("[INFO] Classification added. Saving enriched data...")
    df.to_json(OUTPUT_JSON, orient="records", indent=2)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"[SUCCESS] Enriched dataset saved at:\n - {OUTPUT_JSON}\n - {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
