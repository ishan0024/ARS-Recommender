import json

# Path to your file
path = r"C:\Ishan_Projects\ARS\data\catalogue_with_types.json"

# Load JSON
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Fix the slashes in URLs
for d in data:
    if "url" in d:
        d["url"] = d["url"].replace("\\/", "/")

# Save a cleaned version
clean_path = path.replace(".json", "_clean.json")
with open(clean_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"✅ Cleaned URLs saved to {clean_path}")
