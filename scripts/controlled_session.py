#!/usr/bin/env python3
"""Run one scripted app session for the controlled-capture experiment.

One session = one app, one fresh copy of the logged-in browser profile with its caches removed,
the app's fixed pages from ``controlled_targets.json`` visited in order, and a Chromium NetLog
that ``scripts/netlog_labels.py`` later turns into flow labels.

The browser is a normal windowed Chrome on whatever display ``DISPLAY`` points to (a virtual
display in the experiment), not headless, and without Playwright's ``--enable-automation`` flag.
The first page is loaded twice so the browser learns the server's ``Alt-Svc`` and later
requests can use QUIC; QUIC is never forced.

The session log records, per page: the outcome, whether the page ended on a login page
(``logged_in``), and for media apps whether a media element was playing. It holds no page
contents. NetLogs and the log contain host names, so keep the output out of version control.

Playwright is not a dependency of this project; run it with ``--with``:

    xvfb-run -a uv run --with playwright python scripts/controlled_session.py \
      --app youtube --out-dir data/controlled/test/youtube
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

APPS = ("youtube", "google-drive", "gmail", "google-docs", "spotify", "discord")
DWELL_S = {"youtube": 30.0, "spotify": 45.0, "google-drive": 20.0, "gmail": 20.0, "google-docs": 30.0, "discord": 30.0}
LOGIN_HOSTS = ("accounts.google.com", "accounts.spotify.com", "accounts.youtube.com")
LOGIN_PATHS = {"discord.com": ("/login",), "open.spotify.com": ("/login",)}
# Profile parts that hold caches; removed from every session copy so each session starts cold.
CACHE_DIRS = (
    "Cache", "Code Cache", "GPUCache", "DawnCache", "DawnGraphiteCache", "DawnWebGPUCache",
    "GrShaderCache", "GraphiteDawnCache", "ShaderCache", "Network/Network Persistent State",
    # The whole directory, registrations included: with only the script cache removed, Gmail's
    # first navigation waited on a service worker whose script was gone and never got a response.
    "Service Worker",
)  # fmt: skip
DEFAULT_PROFILE = Path.home() / ".local/share/quic-p2s/chrome-profile"
DEFAULT_TARGETS = Path.home() / ".config/quic-p2s/controlled_targets.json"
DEFAULT_CHROME: Path | None = (
    None if sys.platform == "darwin" else Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--login", action="store_true", help="open the real profile for a manual login (scripts/login_profile.sh)")
    p.add_argument("--app", choices=APPS)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="logged-in profile to copy (missing = empty profile)")
    p.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    p.add_argument("--chrome", type=Path, default=DEFAULT_CHROME)
    p.add_argument("--dwell", type=float, default=None, help="seconds on the last page (default per app)")
    p.add_argument("--timeout", type=float, default=60.0, help="page load timeout in seconds")
    p.add_argument("--screenshot", action="store_true", help="debug: save a screenshot of the last page (pilot only)")
    return p.parse_args(argv)


def copy_profile(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns("Singleton*"))
    for root in [dst, *[d for d in dst.iterdir() if d.is_dir()]]:
        for name in CACHE_DIRS:
            target = root / name
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink()


def on_login_page(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host in LOGIN_HOSTS:
        return True
    return any(parsed.path.startswith(p) for p in LOGIN_PATHS.get(host, ()))


def media_state(page) -> dict:
    """Whether media is playing: an audio/video element in the page (currentTime > 0 and not
    paused), or the page's Media Session saying so (Spotify plays from an element it never
    attaches to the document, so only the Media Session shows it)."""
    try:
        return page.evaluate(
            """() => {
                const m = [...document.querySelectorAll('video, audio')];
                const session = navigator.mediaSession ? navigator.mediaSession.playbackState : 'none';
                const pos = document.querySelector('[data-testid="playback-position"]');  // Spotify's player bar
                return {elements: m.length,
                        session: session,
                        position: pos ? pos.textContent : null,
                        playing: m.some(e => !e.paused && e.currentTime > 0) || session === 'playing',
                        max_time: m.reduce((t, e) => Math.max(t, e.currentTime || 0), 0)};
            }"""
        )
    except Exception as exc:  # page navigated away, etc.
        return {"error": str(exc).splitlines()[0]}


PLAY_WAIT_S = 30.0  # longest wait for Spotify's play button, taken out of the dwell


def start_playback(app: str, page, wait_s: float) -> str:
    """Click the app's play control as soon as it shows, waiting at most ``wait_s``.

    YouTube autoplays (see --autoplay-policy). Under BW1 and LOSS5 the pilot's fixed 10 s per
    selector was too short for Spotify's playlist page, so those sessions never played; the
    wait now polls until the button shows.

    Only the playlist's own button (in its action bar) is clicked. Until round 31 of the main
    capture a bare ``[data-testid="play-button"]`` was the fallback, and its first match is the
    library sidebar's playlist entry, which renders before the action bar; it played the same
    playlist then, but would play the old one after the target playlist changed.
    """
    if app != "spotify":
        return "not needed"
    selectors = ('[data-testid="action-bar-row"] [data-testid="play-button"]',)
    end = time.time() + wait_s
    while time.time() < end:
        for selector in selectors:
            try:
                button = page.locator(selector).first
                if button.is_visible():
                    button.click(timeout=5_000)
                    return f"clicked {selector}"
            except Exception:
                continue
        page.wait_for_timeout(500)
    return "play button not found"


def launch(pw, profile: Path, chrome: Path | None, extra: list[str]):
    """The one way this experiment starts Chrome, for the login window and for every session.

    Playwright adds its own switches (among them ``--disable-field-trial-config`` and
    ``--no-sandbox``). Chrome for Testing stores site data differently with and without its
    field-trial config (localStorage in a SQLite file instead of LevelDB), so a profile written
    by a plainly started Chrome looks empty to a Playwright-started one for every site that keeps
    its login in localStorage (Discord). Launching both the same way avoids that.
    """
    keychain_flag = "--use-mock-keychain" if sys.platform == "darwin" else "--password-store=basic"
    kwargs: dict = {
        "headless": False,
        "ignore_default_args": ["--enable-automation"],
        "args": [
            keychain_flag,
            "--autoplay-policy=no-user-gesture-required",
            "--no-first-run",
            "--no-default-browser-check",
            *extra,
        ],
        "viewport": {"width": 1280, "height": 800},
    }
    if chrome is not None and chrome.is_file():
        kwargs["executable_path"] = str(chrome)
    return pw.chromium.launch_persistent_context(str(profile), **kwargs)


LOGIN_URLS = ("https://accounts.google.com/", "https://accounts.spotify.com/login", "https://discord.com/login")


def login(args: argparse.Namespace) -> None:
    """Open the real profile (not a copy) for a manual login; end on Enter in the terminal.

    The browser is closed by Playwright (``context.close()``), not by closing its window: after
    a burst of localStorage writes (Discord writes a lot right after logging in) Chrome drops
    the not yet written part when its window is closed or it gets SIGTERM, and keeps it when
    Playwright closes it. Checked on 2026-11-26 with 2,500 writes over 20 s: window-style quit
    lost the last value, ``context.close()`` kept it. Discord's login token was lost that way.
    """
    import threading

    from playwright.sync_api import sync_playwright

    args.profile.mkdir(parents=True, exist_ok=True)
    enter = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), enter.set()), daemon=True).start()
    with sync_playwright() as pw:
        context = launch(pw, args.profile, args.chrome, ["--window-position=0,0", "--window-size=1280,900"])
        closed = threading.Event()
        context.on("close", lambda _: closed.set())
        first = context.pages[0] if context.pages else context.new_page()
        for i, url in enumerate(LOGIN_URLS):
            page = first if i == 0 else context.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            except Exception as exc:
                print(f"{url}: {str(exc).splitlines()[0]}", flush=True)
        print("browser open; press Enter in the terminal when done", flush=True)
        while not enter.is_set() and not closed.is_set():
            try:  # waiting through Playwright lets it deliver the "close" event
                context.pages[0].wait_for_timeout(300)
            except Exception:
                time.sleep(0.3)
        if closed.is_set():
            print("WINDOW CLOSED BY HAND: recent site data may be lost; run again and finish with Enter", flush=True)
            raise SystemExit(3)
        context.close()
        print("closed by Enter; site data written", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    if args.login:
        login(args)
        return
    if args.app is None or args.out_dir is None:
        raise SystemExit("--app and --out-dir are required (or --login)")
    targets = json.loads(args.targets.read_text(encoding="utf-8"))[args.app]
    if any("<" in url for url in targets):
        raise SystemExit(f"{args.targets}: fill in the placeholders for {args.app}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    netlog = (args.out_dir / "netlog.json").resolve()
    dwell = args.dwell if args.dwell is not None else DWELL_S[args.app]
    log: dict = {"app": args.app, "profile": args.profile.is_dir(), "targets": targets, "start": time.time(), "pages": []}

    with tempfile.TemporaryDirectory(prefix="quic-p2s-profile-") as tmp, sync_playwright() as pw:
        profile = Path(tmp) / "profile"
        profile.mkdir()
        copy_profile(args.profile, profile)
        context = launch(pw, profile, args.chrome, [f"--log-net-log={netlog}", "--net-log-capture-mode=Default"])
        try:
            page = context.pages[0] if context.pages else context.new_page()
            # Times count from the start of the response (see goto below), so they include loading.
            plan = [(targets[0], 5.0, "warm-up")] + [(url, 8.0, "visit") for url in targets]
            plan[-1] = (plan[-1][0], dwell, "visit")
            for i, (url, stay, kind) in enumerate(plan):
                started = time.time()
                try:
                    # Wait only until the response starts ("commit"): Gmail streams its first page
                    # for over a minute, so neither "load" nor "domcontentloaded" arrive in time.
                    # The fixed time on the page (stay) covers the loading, which also keeps the
                    # session length the same under every network condition.
                    page.goto(url, wait_until="commit", timeout=args.timeout * 1000)
                    status = "ok"
                except PlaywrightError as exc:
                    status = f"error: {str(exc).splitlines()[0]}"
                record = {"kind": kind, "start": started, "status": status, "logged_in": not on_login_page(page.url)}
                if kind == "visit" and i == len(plan) - 1:
                    # The last page lasts exactly `stay` from the response, whatever the wait for
                    # the play button took, so Spotify sessions are as long under every condition.
                    deadline = time.time() + stay
                    record["playback"] = start_playback(args.app, page, wait_s=min(PLAY_WAIT_S, max(stay - 10.0, 0.0)))
                    record["playback_after_s"] = round(time.time() - (deadline - stay), 1)
                    time.sleep(max(min(5.0, deadline - time.time() - 5.0), 0.0))
                    record["media_start"] = media_state(page)
                    time.sleep(max(deadline - time.time(), 0.0))
                    record["media"] = media_state(page)
                    start_pos, end_pos = record["media_start"].get("position"), record["media"].get("position")
                    # Spotify reports neither a media element nor a Media Session state; its
                    # player's position moving between the two checks is the sign it plays.
                    record["playing"] = bool(record["media"].get("playing")) or (
                        start_pos is not None and end_pos is not None and start_pos != end_pos
                    )
                    if args.screenshot:
                        page.screenshot(path=str(args.out_dir / "last_page.png"))
                else:
                    time.sleep(stay)
                # Single-page apps (Discord) move to their login page only after their scripts ran.
                record["logged_in"] = record["logged_in"] and not on_login_page(page.url)
                record["end"] = time.time()
                log["pages"].append(record)
        finally:
            context.close()

    log["end"] = time.time()
    log["logged_in"] = all(p["logged_in"] for p in log["pages"])
    log["ok"] = all(p["status"] == "ok" for p in log["pages"])
    (args.out_dir / "session.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    last = log["pages"][-1]
    print(json.dumps({"app": args.app, "ok": log["ok"], "logged_in": log["logged_in"],
                      "playing": last.get("playing"), "media_start": last.get("media_start"), "media": last.get("media"),
                      "playback": last.get("playback"), "seconds": round(log["end"] - log["start"], 1)}), flush=True)


if __name__ == "__main__":
    main()
