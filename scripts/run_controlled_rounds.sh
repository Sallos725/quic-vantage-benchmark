#!/usr/bin/env bash
# Run a schedule of controlled-capture sessions.
#
#   sudo bash scripts/run_controlled_rounds.sh <phase-dir>
#
# <phase-dir> holds schedule.json (scripts/controlled_schedule.py). For every session, in
# schedule order, it sets the condition in the lab (scripts/netns_lab.sh), captures on both
# sides of the impaired link (c.pcap inside the client namespace, n.pcap on the host side),
# and runs scripts/controlled_session.py as the calling user inside the client namespace on a
# virtual display. Finished sessions (session.json present) are skipped, so the run resumes
# where it stopped. The lab is brought up if needed and torn down on exit, also after Ctrl-C.
#
# It stops on its own when the same app ends on a login page in two sessions in a row
# (re-run scripts/login_profile.sh) or when five sessions in a row fail.
set -euo pipefail

PHASE_DIR=${1:?usage: sudo bash scripts/run_controlled_rounds.sh <phase-dir>}
[[ $(id -u) -eq 0 ]] || { echo "run as root (sudo)"; exit 1; }
USER_NAME=${SUDO_USER:?run this with sudo from your own account}
USER_HOME=$(getent passwd "$USER_NAME" | cut -d: -f6)
UV="$USER_HOME/.local/bin/uv"; [[ -x $UV ]] || UV=$(command -v uv)
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY="$REPO/.venv/bin/python"
LAB="$REPO/scripts/netns_lab.sh"
DISPLAY_NUM=${DISPLAY_NUM:-43}
SESSION_TIMEOUT=${SESSION_TIMEOUT:-300}
SCHEDULE="$PHASE_DIR/schedule.json"
[[ -f $SCHEDULE ]] || { echo "no $SCHEDULE"; exit 1; }
[[ -e /tmp/.X11-unix/X$DISPLAY_NUM ]] && { echo "display :$DISPLAY_NUM in use; set DISPLAY_NUM"; exit 1; }

TCPDUMP_C="" TCPDUMP_N="" XVFB=""
stop_captures() {
  for pid in $TCPDUMP_C $TCPDUMP_N; do kill -INT "$pid" 2>/dev/null || true; done
  for pid in $TCPDUMP_C $TCPDUMP_N; do wait "$pid" 2>/dev/null || true; done
  TCPDUMP_C="" TCPDUMP_N=""
}
cleanup() {
  stop_captures
  [[ -n $XVFB ]] && kill "$XVFB" 2>/dev/null || true
  bash "$LAB" down || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

ip netns list | grep -q '^qp2s-client' || bash "$LAB" up
sudo -u "$USER_NAME" Xvfb ":$DISPLAY_NUM" -screen 0 1280x900x24 -nolisten tcp >/dev/null 2>&1 &
XVFB=$!
sleep 1

declare -A LOGIN_FAILS=()
FAILS_IN_A_ROW=0
TOTAL=$("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['sessions']))" "$SCHEDULE")
echo "=== [$(date '+%F %T')] start $PHASE_DIR ($TOTAL sessions)"

while IFS=$'\t' read -r N COND APP REL; do
  DIR="$PHASE_DIR/$REL"
  [[ -f $DIR/session.json ]] && continue
  sudo -u "$USER_NAME" mkdir -p "$DIR"
  bash "$LAB" set "$COND" > "$DIR/tc.txt"
  tcpdump -i qh0 -B 16384 -Z "$USER_NAME" -w "$DIR/n.pcap" 'ip and (udp or tcp)' 2> "$DIR/tcpdump_n.err" &
  TCPDUMP_N=$!
  ip netns exec qp2s-client tcpdump -i qc0 -B 16384 -Z "$USER_NAME" -w "$DIR/c.pcap" 'ip and (udp or tcp)' 2> "$DIR/tcpdump_c.err" &
  TCPDUMP_C=$!
  sleep 1.5
  set +e
  ip netns exec qp2s-client timeout "$SESSION_TIMEOUT" sudo -u "$USER_NAME" -H \
    env DISPLAY=":$DISPLAY_NUM" PATH="$USER_HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
    bash -c "cd '$REPO' && '$UV' run --offline --with playwright python scripts/controlled_session.py --app '$APP' --out-dir '$DIR'" \
    > "$DIR/session.out" 2>&1
  RC=$?
  set -e
  sleep 1.5
  stop_captures
  if [[ $RC -ne 0 || ! -f $DIR/session.json ]]; then
    # Keep the failure as a result: the session directory stays, marked failed, and is not retried.
    echo "{\"failed\": true, \"exit_code\": $RC}" | sudo -u "$USER_NAME" tee "$DIR/session.json" >/dev/null
    FAILS_IN_A_ROW=$((FAILS_IN_A_ROW + 1))
    echo "[$(date '+%T')] $N/$TOTAL $REL FAILED (exit $RC)"
    if (( FAILS_IN_A_ROW >= 5 )); then echo "five failed sessions in a row; stopping"; exit 1; fi
    continue
  fi
  FAILS_IN_A_ROW=0
  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('logged_in', True) else 1)" "$DIR/session.json"; then
    LOGIN_FAILS[$APP]=0
  else
    LOGIN_FAILS[$APP]=$(( ${LOGIN_FAILS[$APP]:-0} + 1 ))
    if (( LOGIN_FAILS[$APP] >= 2 )); then
      echo "$APP ended on a login page twice in a row; stopping (re-run scripts/login_profile.sh)"; exit 1
    fi
  fi
  echo "[$(date '+%T')] $N/$TOTAL $REL $(tail -1 "$DIR/session.out" | cut -c1-160)"
done < <("$PY" -c "
import json, sys
s = json.load(open(sys.argv[1]))['sessions']
for i, x in enumerate(s, 1):
    print(i, x['condition'], x['app'], x['dir'], sep='\t')
" "$SCHEDULE")

echo "=== [$(date '+%F %T')] done $PHASE_DIR"
