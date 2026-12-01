#!/bin/zsh
set -e

LAUNCH_AGENTS="$HOME/Library/LaunchAgents"
PLIST="$LAUNCH_AGENTS/com.juliana.marketchallenge.tsa.plist"
LABEL="com.juliana.marketchallenge.tsa"

launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl disable "gui/$(id -u)/$LABEL" 2>/dev/null || true
rm -f "$PLIST"

printf 'Removed %s\n' "$LABEL"
