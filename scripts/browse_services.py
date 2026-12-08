#!/usr/bin/env python3
"""Open a list of web services in headless Chromium and keep a NetLog per service.

Meant to run while a packet capture is going.
Each service gets its own browser, so its NetLog only holds its own
connections. Every page is loaded twice: the first load usually goes over TCP
and teaches the browser the server's ``Alt-Svc``, the second one then uses QUIC.

The NetLogs are what ``scripts/netlog_labels.py`` reads to label the captured
flows. They contain the host names and addresses the browser connected to, so
keep them out of version control (the default output is under ``data/``).

Playwright is not a dependency of this project; run it with ``--with``:

    uv run --with playwright python scripts/browse_services.py \
      --out-dir data/captures/run1 --chromium ~/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# name -> (url, seconds to stay on the page after each load). Every service here
# has a CESNET-QUIC22 class; pages that need a login only load their public part.
SERVICES: dict[str, tuple[str, float]] = {
    "youtube": ("https://www.youtube.com/watch?v=jNQXAC9IVRw", 20.0),
    "google-www": ("https://www.google.com/search?q=quic+protocol", 8.0),
    "google-translate": ("https://translate.google.com/?sl=en&tl=ko&text=hello%20world", 8.0),
    "google-scholar": ("https://scholar.google.com/scholar?q=quic", 8.0),
    "google-play": ("https://play.google.com/store/apps", 8.0),
    "google-fonts": ("https://fonts.google.com/", 8.0),
    "facebook-web": ("https://www.facebook.com/", 8.0),
    "instagram": ("https://www.instagram.com/", 8.0),
    "whatsapp": ("https://web.whatsapp.com/", 8.0),
    "spotify": ("https://open.spotify.com/", 10.0),
    "discord": ("https://discord.com/", 8.0),
    "medium": ("https://medium.com/", 8.0),
    "jsdelivr": ("https://cdn.jsdelivr.net/npm/jquery@3.7.1/dist/jquery.min.js", 4.0),
    "cloudflare-cdnjs": ("https://cdnjs.cloudflare.com/ajax/libs/jquery/3.7.1/jquery.min.js", 4.0),
    "kaggle": ("https://www.kaggle.com/", 8.0),
    "mdpi": ("https://www.mdpi.com/", 8.0),
    "doi-org": ("https://www.doi.org/", 6.0),
    "chess-com": ("https://www.chess.com/", 8.0),
    "livescore": ("https://www.livescore.com/", 8.0),
    "flightradar24": ("https://www.flightradar24.com/", 10.0),
    "fontawesome": ("https://fontawesome.com/", 8.0),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--services", nargs="+", default=list(SERVICES), choices=list(SERVICES))
    parser.add_argument("--chromium", type=Path, default=None, help="Chromium executable.")
    parser.add_argument("--loads", type=int, default=2, help="Page loads per service (default 2).")
    parser.add_argument("--timeout", type=float, default=45.0, help="Page load timeout in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    netlog_dir = args.out_dir / "netlog"
    netlog_dir.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []

    with sync_playwright() as pw:
        for name in args.services:
            url, dwell = SERVICES[name]
            netlog = netlog_dir / f"{name}.json"
            entry: dict = {"service": name, "url": url, "netlog": netlog.name, "loads": []}
            browser = pw.chromium.launch(
                executable_path=str(args.chromium) if args.chromium else None,
                headless=True,
                args=["--enable-quic", f"--log-net-log={netlog.resolve()}", "--net-log-capture-mode=Default"],
            )
            try:
                page = browser.new_page()
                for _ in range(args.loads):
                    started = time.time()
                    try:
                        page.goto(url, wait_until="load", timeout=args.timeout * 1000)
                        status = "ok"
                    except PlaywrightError as exc:
                        status = f"error: {str(exc).splitlines()[0]}"
                    page.mouse.wheel(0, 2000)
                    time.sleep(dwell)
                    entry["loads"].append({"start": started, "end": time.time(), "status": status})
            finally:
                browser.close()
            print(name, [load["status"] for load in entry["loads"]], flush=True)
            log.append(entry)

    (args.out_dir / "browse_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
