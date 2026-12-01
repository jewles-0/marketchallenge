#!/bin/zsh
set -e

ROOT=$(cd "$(dirname "$0")" && pwd)
LAUNCH_AGENTS="$HOME/Library/LaunchAgents"
PLIST="$LAUNCH_AGENTS/com.juliana.marketchallenge.tsa.plist"
LABEL="com.juliana.marketchallenge.tsa"

mkdir -p "$LAUNCH_AGENTS"
mkdir -p "$ROOT/logs"

python3 - <<PY
import plistlib
from pathlib import Path

root = Path("$ROOT")
plist = {
    "Label": "$LABEL",
    "ProgramArguments": [
        str(root / ".venv" / "bin" / "python"),
        str(root / "run_update_cycle.py"),
    ],
    "WorkingDirectory": str(root),
    "RunAtLoad": True,
    "StartCalendarInterval": [
        {"Hour": 9, "Minute": 0},
        {"Hour": 18, "Minute": 0},
    ],
    "StandardOutPath": str(root / "logs" / "scheduler.out.log"),
    "StandardErrorPath": str(root / "logs" / "scheduler.err.log"),
}

path = Path("$PLIST")
with path.open("wb") as handle:
    plistlib.dump(plist, handle, sort_keys=False)
PY

launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl enable "gui/$(id -u)/$LABEL"

printf 'Installed and started %s\n' "$LABEL"
printf 'Runs at 9:00 AM and 6:00 PM New York time, plus once when installed.\n'
