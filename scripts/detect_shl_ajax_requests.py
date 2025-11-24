from playwright.sync_api import sync_playwright
from pathlib import Path

OUTPUT_LOG = Path(r"C:\Ishan_Projects\ARS\data\network_requests.txt")

def detect_shl_ajax_requests():
    print("[INFO] Starting SHL Network Intercept Analyzer...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=50)
        context = browser.new_context()
        page = context.new_page()

        captured_urls = set()

        def handle_request(request):
            url = request.url
            if any(x in url for x in [
                "product-catalog",
                "ajax",
                "callbox",
                "visualwebsiteoptimizer",
                "get_products"
            ]):
                print(f"[CAPTURED] {url}")
                captured_urls.add(url)

        page.on("request", handle_request)

        print("[INFO] Navigating to SHL catalog...")
        page.goto("https://www.shl.com/products/product-catalog/?type=2", wait_until="networkidle")

        print("[INFO] Scrolling and waiting for AJAX calls...")
        for i in range(30):
            page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
            page.wait_for_timeout(2000)

        browser.close()

        # Save captured URLs
        with open(OUTPUT_LOG, "w", encoding="utf-8") as f:
            for url in sorted(captured_urls):
                f.write(url + "\n")

    print(f"\n[INFO] Logged {len(captured_urls)} AJAX-like URLs to {OUTPUT_LOG}")
    if len(captured_urls) == 0:
        print("[WARN] No dynamic endpoints found — the site may load content via obfuscated or delayed scripts.")

if __name__ == "__main__":
    detect_shl_ajax_requests()
