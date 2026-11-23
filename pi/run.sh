#!/bin/bash
# Launcher: activates the virtual environment, then runs the swing controller with any arguments given.
#   ~/pi/run.sh --dry-run      ~/pi/run.sh --cycles 1      ~/pi/run.sh
# First time only:  chmod +x ~/pi/run.sh
VENV="${SWING_VENV:-$HOME/swing-env}"
cd "$(dirname "$0")" || exit 1
if [ ! -f "$VENV/bin/activate" ]; then
    echo "virtual environment not found at $VENV (set SWING_VENV or create it: see SETUP.md)"; exit 1
fi
source "$VENV/bin/activate"
exec python3 run_swing.py "$@"
