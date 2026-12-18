"""Exercise the local app and refresh its README preview."""

import os

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 980})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("DEMO_URL", "http://127.0.0.1:18101/"))
    page.wait_for_selector(".quote")
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.screenshot(path="docs/preview.png")

    page.locator("#eval").click()
    page.locator("#lang").select_option(value="scale")
    assert page.locator("#scores .bar").count() == 3
    page.locator("#lang").select_option(value="es")
    assert page.locator("#cases button").count() == 8
    page.locator("#cases button").first.click()
    page.locator("#file").set_input_files(
        {
            "name": "test.md",
            "mimeType": "text/markdown",
            "buffer": b"Engineering opens at noon. <script>alert(1)</script>",
        }
    )
    page.locator("#q").fill("When does engineering open?")
    page.locator("#run").click()
    page.wait_for_selector(".quote")
    assert "noon" in page.locator("blockquote").inner_text()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    assert not page.locator("#err").is_visible()
    browser.close()
