#!/usr/bin/env bash
# Exit 2 sends the output back to the agent; it retries once, then may stop.
input="$(cat)"
case "$input" in *'"stop_hook_active":true'*) exit 0 ;; esac
cd "$CLAUDE_PROJECT_DIR" || exit 0
[ -n "$(git status --porcelain)" ] || exit 0
out="$(scripts/check.sh 2>&1)" && exit 0
printf 'scripts/check.sh failed. Fix it before finishing.\n%s\n' "$(printf '%s' "$out" | tail -40)" >&2
exit 2
