"""Dev helper: screenshot a local HTML file or URL with Playwright at desktop + mobile, light + dark.

    python tools/shoot.py <file-or-url> <out-dir> [--full]
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    target, out = sys.argv[1], Path(sys.argv[2])
    full = "--full" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    url = target if "://" in target else Path(target).resolve().as_uri()
    with sync_playwright() as p:
        b = p.chromium.launch()
        for name, w, h in [("desktop", 1440, 900), ("mobile", 390, 844)]:
            for scheme in ("light", "dark"):
                pg = b.new_page(viewport={"width": w, "height": h}, color_scheme=scheme)
                errors = []
                pg.on("pageerror", lambda e: errors.append(str(e)))
                pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                pg.goto(url, wait_until="networkidle")
                pg.wait_for_timeout(400)
                f = out / f"{name}-{scheme}.png"
                pg.screenshot(path=str(f), full_page=full)
                overflow = pg.evaluate("document.documentElement.scrollWidth > innerWidth")
                print(f, "h-overflow" if overflow else "", ("errors: " + "; ".join(errors)) if errors else "")
                pg.close()
        b.close()


if __name__ == "__main__":
    main()
