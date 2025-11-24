import json
import csv
from openai import OpenAI
from tqdm import tqdm
import os
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize the free-tier OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_JSON = r"C:\Ishan_Projects\ARS\data\catalogue_detailed_v2.json"
OUTPUT_JSON = r"C:\Ishan_Projects\ARS\data\catalogue_summarized.json"
OUTPUT_CSV = r"C:\Ishan_Projects\ARS\data\catalogue_summarized.csv"

def summarize_assessment(item):
    """Generate summary, category, and key skills for each assessment."""
    prompt = f"""
    You are an expert at organizing psychometric and assessment data.
    Below is a description of an SHL assessment product.
    Your task: Summarize and categorize it in structured form.

    Assessment details:
    {json.dumps(item, indent=2)}

    Output in this JSON format only:
    {{
        "summary": "short summary (2 lines max)",
        "category": "broader domain or job category",
        "skills": ["list", "of", "skills"]
    }}
    """
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a professional summarization assistant for assessment catalogs."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"[ERROR] {e}")
        return {"summary": "", "category": "", "skills": []}

def main():
    print("[INFO] Starting SHL Catalogue Summarization...")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    summarized = []
    for item in tqdm(data, desc="Summarizing assessments"):
        summary_data = summarize_assessment(item)
        item.update(summary_data)
        summarized.append(item)

    # Save JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summarized, f, indent=2, ensure_ascii=False)

    # Save CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["id", "name", "url", "summary", "category", "skills"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for item in summarized:
            writer.writerow({
                "id": item.get("id", ""),
                "name": item.get("name", ""),
                "url": item.get("url", ""),
                "summary": item.get("summary", ""),
                "category": item.get("category", ""),
                "skills": ", ".join(item.get("skills", []))
            })

    print(f"[INFO] Saved summarized catalogue to:\n- JSON: {OUTPUT_JSON}\n- CSV: {OUTPUT_CSV}")
    print(f"[INFO] Total summarized: {len(summarized)} assessments.")

if __name__ == "__main__":
    main()
