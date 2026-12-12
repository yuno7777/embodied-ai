"""Smoke-test offline replay controls in the Linux CI runner's Chrome installation."""

import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from embodied_ai.arena import export, match


def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel="chrome")
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        for physics in (True, False):
            path = Path(tmp) / f"arena-{physics}.html"
            matches = [match(43, "cycling", mode, physics=physics) for mode in ("team", "race")]
            export(matches, path)
            page.goto(path.as_uri())
            for i, (width, height) in enumerate(((1366, 820), (390, 844))):
                page.set_viewport_size({"width": width, "height": height})
                page.locator("#modes button").nth(i).click()
                page.locator("#next").click()
                assert page.locator("#scrub").input_value() == "1"
                page.locator("#play").click()
                page.wait_for_function('Number(document.querySelector("#scrub").value)>1', timeout=5000)
                page.locator("#play").click()
                slider = page.locator("#scrub")
                slider.focus()
                slider.press("Home")
                assert slider.input_value() == "0"
                if physics:
                    assert "DAY" in page.locator("#conditions").inner_text().upper()
                    slider.evaluate("s => {s.value = 40; s.dispatchEvent(new Event('input'))}")
                    assert "NIGHT" in page.locator("#conditions").inner_text().upper()
                slider.press("End")
                assert page.locator("#status").text_content() == matches[i]["outcome"]
                assert page.evaluate("document.documentElement.scrollWidth") <= width
                assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
