#!/usr/bin/env bash
# One-time manual login for the controlled-capture experiment.
#
# Starts a virtual display, a VNC server that only listens on this machine, and an ordinary
# (not automated) Chrome for Testing window with a dedicated profile. Log in by hand over an
# SSH tunnel, then close the browser window; the display and the VNC server stop with it.
# The capture sessions later start from copies of this profile.
#
#   bash scripts/login_profile.sh
#
# On your own computer:
#   ssh -L 5942:localhost:5942 <user>@<this machine>
#   then point a VNC viewer at localhost:5942 (macOS: Finder > Go > Connect to Server > vnc://localhost:5942)
#
# The profile holds live session cookies for the test accounts. It lives outside the
# repository (default ~/.local/share/quic-p2s/chrome-profile, mode 700). Never commit or share it.
set -euo pipefail

BASE_DIR=${BASE_DIR:-$HOME/.local/share/quic-p2s}
PROFILE=${PROFILE:-$BASE_DIR/chrome-profile}
CHROME=${CHROME:-$HOME/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome}
DISPLAY_NUM=${DISPLAY_NUM:-42}
PORT=$((5900 + DISPLAY_NUM))

command -v Xvfb >/dev/null || { echo "Xvfb is not installed: sudo apt install xvfb"; exit 1; }
command -v x11vnc >/dev/null || { echo "x11vnc is not installed: sudo apt install x11vnc"; exit 1; }
[[ -x $CHROME ]] || { echo "Chrome not found at $CHROME (set CHROME=...)"; exit 1; }
if [[ -e /tmp/.X11-unix/X$DISPLAY_NUM ]]; then
  echo "Display :$DISPLAY_NUM is already in use; set DISPLAY_NUM to a free number"; exit 1
fi

mkdir -p "$PROFILE"
chmod 700 "$BASE_DIR" "$PROFILE"
PASSFILE=$BASE_DIR/vnc.pass
PASS=$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 8)  # VNC passwords are at most 8 characters
x11vnc -storepasswd "$PASS" "$PASSFILE" >/dev/null 2>&1
chmod 600 "$PASSFILE"

XVFB_PID="" VNC_PID=""
cleanup() {
  [[ -n $VNC_PID ]] && kill "$VNC_PID" 2>/dev/null || true
  [[ -n $XVFB_PID ]] && kill "$XVFB_PID" 2>/dev/null || true
  rm -f "$PASSFILE"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

Xvfb ":$DISPLAY_NUM" -screen 0 1280x900x24 -nolisten tcp &
XVFB_PID=$!
sleep 1
x11vnc -display ":$DISPLAY_NUM" -localhost -rfbport "$PORT" -rfbauth "$PASSFILE" -forever -quiet &
VNC_PID=$!
sleep 1

cat <<EOF

  VNC is listening on localhost:$PORT (this machine only).
  Password: $PASS

  1. On your computer: ssh -L $PORT:localhost:$PORT $USER@<this machine>
  2. Open a VNC viewer at localhost:$PORT and enter the password.
  3. Log in to the Google, Spotify and Discord test accounts in the tabs that are open.
     Tick "stay signed in" where it is offered.
  4. Open each target URL from ~/.config/quic-p2s/controlled_targets.json once to accept
     any first-run dialogs (cookie banners, Spotify's web player prompt).
  5. Do NOT close the browser window. Come back to this terminal and press Enter;
     the browser is then closed properly. (Closing the window loses site data written in
     the last moments, such as Discord's login.)

  This terminal waits here while the browser is open; that is expected.

EOF

# The window is started by scripts/controlled_session.py --login, i.e. by Playwright with the
# same switches as every capture session. A plainly started Chrome for Testing stores
# localStorage in another format than a Playwright-started one, so Discord's login (kept in
# localStorage) written by a plain Chrome was invisible to the sessions. Playwright's switches
# include --no-sandbox, which this machine needs anyway: AppArmor blocks the unprivileged user
# namespaces Chrome's sandbox uses (kernel.apparmor_restrict_unprivileged_userns=1).
# Only open the login pages and the targets in this window.
REPO=$(cd "$(dirname "$0")/.." && pwd)
CHROME_LOG=$BASE_DIR/login_chrome.log
STARTED=$SECONDS
set +e
(cd "$REPO" && DISPLAY=":$DISPLAY_NUM" uv run --offline --with playwright python scripts/controlled_session.py \
  --login --profile "$PROFILE" --chrome "$CHROME") >"$CHROME_LOG" 2>&1
RC=$?
set -e

if (( SECONDS - STARTED < 10 )); then
  echo "Chrome exited after $((SECONDS - STARTED)) s (exit $RC); last lines of $CHROME_LOG:"
  tail -n 15 "$CHROME_LOG"
  exit 1
fi
if (( RC == 3 )); then
  echo "The browser window was closed by hand, so recent site data (Discord's login) may be lost."
  echo "Run this script again, check the logins, and finish with Enter."
  exit 3
fi
echo "Browser closed (exit $RC). Profile saved in $PROFILE"
