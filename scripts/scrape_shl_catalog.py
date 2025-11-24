import json
import time
import pandas as pd
from playwright.sync_api import sync_playwright

OUTPUT_DIR = r"C:\Ishan_Projects\ARS\data"
OUTPUT_JSON = f"{OUTPUT_DIR}\\catalogue.json"
OUTPUT_CSV = f"{OUTPUT_DIR}\\catalogue.csv"

def scrape_full_shl():
    print("[INFO] Starting Full Paginated SHL Scraper...")
    all_items = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=50)
        context = browser.new_context()
        page = context.new_page()

        base_url = "https://www.shl.com/products/product-catalog/?type=1&start={}"

        for start in range(0, 400, 12):  # loop through all pages
            page_url = base_url.format(start)
            print(f"[INFO] Scraping page: {page_url}")
            page.goto(page_url, wait_until="networkidle")
            time.sleep(5)

            rows = page.query_selector_all("a[href*='/products/product-catalog/view/']")
            count = len(rows)
            print(f"[INFO] Found {count} items on this page.")

            if count == 0:
                print("[INFO] No more items found — stopping pagination.")
                break

            for row in rows:
                try:
                    href = row.get_attribute("href")
                    name = row.inner_text().strip()
                    if href and name:
                        all_items[href] = {
                            "id": f"shl_{len(all_items)+1:04d}",
                            "name": name,
                            "url": href if href.startswith("http") else f"https://www.shl.com{href}"
                        }
                except Exception:
                    continue

        browser.close()

    data = list(all_items.values())
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    pd.DataFrame(data).to_csv(OUTPUT_CSV, index=False)
    print(f"[INFO] JSON saved to {OUTPUT_JSON}")
    print(f"[INFO] CSV saved to {OUTPUT_CSV}")
    print(f"[INFO] Total scraped: {len(data)} assessments")

if __name__ == "__main__":
    scrape_full_shl()
