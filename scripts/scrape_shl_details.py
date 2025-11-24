import json
import time
import pandas as pd
from pathlib import Path
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# =====================
# Paths
# =====================
BASE_DIR = Path(r"C:\Ishan_Projects\ARS\data")
INPUT_JSON = BASE_DIR / "catalogue.json"
OUTPUT_JSON = BASE_DIR / "catalogue_detailed_v2.json"
OUTPUT_CSV = BASE_DIR / "catalogue_detailed_v2.csv"

# =====================
# Main Scraper
# =====================
def scrape_shl_details_v2():
    print("[INFO] Starting SHL Detail Scraper v2...")

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        catalogue = json.load(f)

    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        for idx, item in enumerate(catalogue, 1):
            url = item["url"]
            if not url.startswith("https"):
                url = "https://www.shl.com" + url

            print(f"[INFO] ({idx}/{len(catalogue)}) Scraping: {url}")
            try:
                page.goto(url, wait_until="networkidle", timeout=40000)
                time.sleep(3)

                # ========== Extract name ==========
                name_elem = page.query_selector("h1, .c-hero-banner__title")
                name = name_elem.inner_text().strip() if name_elem else item["name"]

                # ========== Extract Description ==========
                desc_elem = page.query_selector(".product-catalogue-training__intro, .c-hero-banner__text, .product__intro, .entry-content p")
                description = desc_elem.inner_text().strip() if desc_elem else ""

                # ========== Extract Key-Value Pairs ==========
                data = {}
                rows = page.query_selector_all(".product-catalogue-training-calendar__row")
                for row in rows:
                    try:
                        key_elem = row.query_selector("h4")
                        val_elem = row.query_selector("p")
                        if key_elem and val_elem:
                            key = key_elem.inner_text().strip().lower().replace(" ", "_")
                            val = val_elem.inner_text().strip()
                            data[key] = val
                    except Exception:
                        continue

                # ========== Combine Data ==========
                record = {
                    "id": item["id"],
                    "name": name,
                    "url": url,
                    "description": description,
                    **data  # merge key-value fields (job_levels, languages, assessment_length, etc.)
                }

                results.append(record)
                print(f"[SUCCESS] {name[:50]}...")

            except PlaywrightTimeoutError:
                print(f"[WARN] Timeout on {url}")
                continue
            except Exception as e:
                print(f"[ERROR] {url} => {e}")
                continue

            # save progress every 10 items
            if idx % 10 == 0:
                pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
                with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"[INFO] Progress saved ({idx}/{len(catalogue)})")

        browser.close()

    # final save
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Scraping completed for {len(results)} assessments.")
    print(f"[INFO] Output saved to:\n - {OUTPUT_JSON}\n - {OUTPUT_CSV}")


if __name__ == "__main__":
    scrape_shl_details_v2()
