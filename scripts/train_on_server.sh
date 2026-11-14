#!/usr/bin/env bash
set -eu
HOST=${HOST:-svoi}
CPU_QUOTA=${CPU_QUOTA:-350%}
UNIT=${UNIT:-ba-train}
WAIT=${WAIT:-8}

ssh -o ClearAllForwardings=yes "$HOST" "bash -s -- $(printf '%q ' "$UNIT" "$CPU_QUOTA" "$WAIT" "$@")" <<'REMOTE'
set -u
UNIT=$1 CPU_QUOTA=$2 WAIT=$3; shift 3
LOG="$HOME/ba/logs/$UNIT.log"
mkdir -p "$HOME/ba/logs"
rm -f "$LOG"

systemd-run --user --quiet --unit="$UNIT" --collect -p CPUQuota="$CPU_QUOTA" \
    --working-directory="$HOME/ba" \
    bash -c '.venv/bin/python -m predation.launch "$@" > "$0" 2>&1' "$LOG" "$@" || exit 1

sleep "$WAIT"
if systemctl --user is-active --quiet "$UNIT"; then
    echo "RUNNING on $(hostname) as $UNIT (CPUQuota=$CPU_QUOTA):"
    sed 's/^/  /' "$LOG"
elif grep -q "^all done" "$LOG" && ! grep -q "FAILED" "$LOG"; then
    echo "FINISHED already (short run):"
    sed 's/^/  /' "$LOG"
else
    echo "FAILED: the job stopped right after the start. Log:"
    sed 's/^/  /' "$LOG"
    exit 1
fi
REMOTE

cat <<EOF

  progress:   ssh $HOST 'cat ~/ba/logs/$UNIT.log'
  running?:   ssh $HOST 'systemctl --user is-active $UNIT'
  stop:       ssh $HOST 'systemctl --user stop $UNIT'
  live plots: ssh -N -L 6006:localhost:6006 $HOST   then http://localhost:6006
EOF
