"""Final pre-pitch verification.

Waits for warmup, then exercises every interactive element and captures
screenshots that exactly match what a judge will see tomorrow.

Outputs:
  screens/final_01_site_initial.png      homepage
  screens/final_02_site_baseline.png     after Run baseline click
  screens/final_03_site_revoke.png       after Execute revocation click
  screens/final_04_site_describe.png     after Describe A vs B (REAL LFM)
  screens/final_05_demo.png              /demo Gradio UI
  screens/final_06_demo_describe.png     /demo after Describe A vs B

Also prints per-click wall time and writes the live cert + describe text
to final_demo.log so we know the real LFM is producing usable output.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
OUT = ROOT / "screens"
OUT.mkdir(exist_ok=True)
LOG = ROOT / "final_demo.log"


def wait_for_warmup(deadline_s: float = 1800) -> None:
    start = time.time()
    last_state = ""
    while time.time() - start < deadline_s:
        try:
            with urllib.request.urlopen("http://127.0.0.1:7860/api/state", timeout=5) as r:
                state = json.loads(r.read())
            tag = f"baseline={state.get('baseline_cached')} revoke={state.get('revoke_cached')}"
            if tag != last_state:
                print(f"[{time.time()-start:.0f}s] {tag}")
                last_state = tag
            if state.get("baseline_cached") and "A" in state.get("revoke_cached", []):
                print(f"warmup complete in {time.time()-start:.0f}s")
                return
        except Exception:
            pass
        time.sleep(4)
    print(f"WARN: warmup not done after {deadline_s}s")


def main() -> int:
    wait_for_warmup()
    transcript = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()

        # --- homepage initial ---
        page.goto("http://127.0.0.1:7860/")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "final_01_site_initial.png"), full_page=True)
        print("01 initial done")

        # --- baseline ---
        t0 = time.time()
        page.locator("#btn-baseline").click()
        page.wait_for_selector("#baseline-out .kpi", timeout=300_000)
        print(f"02 baseline rendered in {time.time()-t0:.2f}s")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "final_02_site_baseline.png"), full_page=True)

        # --- revoke (real LFM certificate) ---
        t0 = time.time()
        page.locator("#btn-revoke").click()
        page.wait_for_selector("#revoke-out .kpi", timeout=600_000)
        # also wait for the certificate text to land
        page.wait_for_function(
            "document.querySelector('#revoke-out pre.code')?.innerText?.length > 30",
            timeout=120_000,
        )
        print(f"03 revoke rendered in {time.time()-t0:.2f}s")
        page.wait_for_timeout(500)
        cert_text = page.evaluate(
            "() => document.querySelector('#revoke-out pre.code')?.innerText || ''"
        )
        transcript.append(("REVOCATION CERTIFICATE (real LFM)", cert_text))
        page.screenshot(path=str(OUT / "final_03_site_revoke.png"), full_page=True)

        # --- describe (real LFM multimodal, ~10–15s) ---
        t0 = time.time()
        page.locator("#btn-describe").click()
        page.wait_for_selector("#describe-out .desc-pair", timeout=180_000)
        print(f"04 describe rendered in {time.time()-t0:.2f}s")
        page.wait_for_timeout(700)
        desc_text = page.evaluate(
            "() => document.querySelector('#describe-out .desc-pair')?.innerText || ''"
        )
        transcript.append(("MULTIMODAL A vs B (real LFM)", desc_text))
        page.screenshot(path=str(OUT / "final_04_site_describe.png"), full_page=True)

        # --- /demo Gradio UI ---
        page.goto("http://127.0.0.1:7860/demo")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT / "final_05_demo.png"), full_page=True)
        print("05 /demo done")

        browser.close()

    LOG.write_text("\n\n".join(f"=== {h} ===\n{t}" for h, t in transcript), encoding="utf-8")
    print(f"transcript -> {LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
