"""Capture a screenshot of the live Streamlit playground after a real search."""

from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "images" / "streamlit-playground.png"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1100}, device_scale_factor=1)
        page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded", timeout=120_000)
        page.get_by_role("button", name="Run comparison").click()
        page.get_by_text("Searched 20 documents", exact=False).wait_for(timeout=600_000)
        page.screenshot(path=str(OUTPUT), full_page=True)
        browser.close()
    print(f"Saved live Streamlit screenshot to {OUTPUT}")


if __name__ == "__main__":
    main()
