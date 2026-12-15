"""Check file:// browsing, exposure filters, media decoding, subject labels, and layout widths."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def wait_video(page, predicate, arg=None):
    """Wait using direct browser evaluation, without requiring unsafe-eval in the dashboard."""
    for _ in range(100):
        if page.evaluate(predicate, arg):
            return
        page.wait_for_timeout(100)
    raise TimeoutError(predicate)


def dimensions(page):
    """Require a single-page layout, allowing horizontal scrolling only in specific tables."""
    page.evaluate("document.fonts.ready")
    measured = page.evaluate("({inner:innerWidth,content:document.documentElement.scrollWidth})")
    assert measured["content"] <= measured["inner"], (page.url, measured)
    assert not any(
        s in page.locator("body").inner_text() for s in ("NaN", "undefined", "[object Object]", "Infinity")
    )


def inspect(page, site):
    """Open a real report and reconcile all three tabs to the raw aggregate."""
    doc = json.loads((site / "raw/results.json").read_text())
    path = (site / "index.html").resolve().as_uri()
    page.goto(path)
    page.wait_for_selector(".scope-options")
    groups = ["task_outside_recipe", "listed_layout", "listed_task_other_layout"]
    for width in (1280, 390, 320):
        page.set_viewport_size({"width": width, "height": 900})
        for g in groups:
            page.locator(f'button[data-value="{g}"]').click()
            dimensions(page)
            section = doc["strata"][g]
            for top, mode in enumerate(("D", "A", "E")):
                v = section["methods"][mode]
                check = page.locator(".m-row strong").nth(top).inner_text()
                assert abs(float(check[:-1]) - v["sr_pct"]) < 0.006 if v["n"] else check == "—", (
                    g,
                    mode,
                    check,
                    v["n"],
                )
            rows = sum(len(x["by_public_demo_match"]) for x in section["paired"].values())
            assert page.locator(".demo-pairs tbody tr").count() == rows
            for i, other in enumerate(("A", "E")):
                match = section["paired"].get(other)
                if not match:
                    continue
                card = page.locator(".paired > div").nth(i)
                card.locator("summary").click()
                starts = match["opening"]["n"]
                if starts:
                    assert f"{starts:,}" in card.locator(".opening").inner_text()
                dimensions(page)
                card.locator("summary").click()
            n = page.locator("#taskrows tr").count()
            assert n == len(section["scheduled_bases"]), (g, n)
            page.locator('[data-act="sensitive"][data-value="1"]').click()
            dimensions(page)
            page.locator('[data-act="sensitive"][data-value="0"]').click()
        page.locator('[data-act="scope"]').first.click()
        page.locator("#query").fill("stack_bowls")
        assert page.locator("#taskrows tr").count() == 1
        page.locator('select[data-select="unit"]').select_option("task")
        assert page.locator("#taskrows tr").count() == 2
        page.locator("#query").fill("")
        page.locator('select[data-select="unit"]').select_option("base")
        for tab in ("method", "records", "replay", "results"):
            page.locator(f'nav a[href="#{tab}"]').click()
            page.wait_for_selector(f'nav a[href="#{tab}"][aria-current="page"]')
            dimensions(page)
            if tab == "records":
                paths = page.locator(".links a").evaluate_all("a=>a.map(x=>x.getAttribute('href'))")
                assert paths and all((site / x).is_file() for x in paths)
        print("PASS width", width, "all tabs and strata", flush=True)
    page.set_viewport_size({"width": 1280, "height": 900})
    page.locator(".preview").click()
    page.wait_for_selector("#movie")
    clips = json.loads((site / "raw/video_manifest.json").read_text())
    scene_count = 0
    for g in groups:
        page.locator(f'button[data-value="{g}"]').click()
        for i, c in enumerate(clips):
            if c["pear_group"] != g:
                continue
            first = next(
                k for k, x in enumerate(clips) if (x["key"], x["layout_id"]) == (c["key"], c["layout_id"])
            )
            page.locator(f'[data-act="case"][data-value="{first}"]').click()
            page.locator(f'[data-act="clip"][data-value="{i}"]').click()
            assert ("整局成功" in page.locator(".verdict").inner_text()) == c["success"]
            for cam in c["mp4_sha256"]:
                page.locator(f'[data-act="camera"][data-value="{cam}"]').click()
                page.evaluate("document.getElementById('movie').play()")
                wait_video(page, "()=>movie.readyState>=2 && movie.currentTime>0.03")
                w, h, t, source = page.evaluate(
                    "movie.pause();[movie.videoWidth,movie.videoHeight,movie.duration,movie.currentSrc]"
                )
                assert (w, h) == (640, 480) and f"{c['folder']}/{cam}." in source
                assert abs(t - c["frames_per_camera"] / 25) < 0.1
                scene_count += 1
            page.locator('[data-act="jump"]').last.click()
            wait_video(page, "s=>Math.abs(movie.currentTime*25-s)<0.02", arg=c["segments"][-1]["step"])
            assert page.locator('[data-act="jump"]').count() == c["chunks"]
            dimensions(page)
    print("PASS", len(clips), "episodes", scene_count, "camera streams", flush=True)


def main():
    """Run Chromium with the network offline and collect all JS/decoder failures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("site", type=Path)
    a = parser.parse_args()
    errors = []
    with sync_playwright() as launcher:
        browser = launcher.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if not r.url.startswith("file:") else None)
        page.on("console", lambda x: errors.append(x.text) if x.type == "error" else None)
        inspect(page, a.site)
        browser.close()
    assert not errors, errors[:10]
    print("PASS offline no network requests or JS errors")


if __name__ == "__main__":
    main()
