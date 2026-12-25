#!/bin/bash
# The live legislative nowcast on estimador.pt (/eleicoes/proximas-legislativas):
# when the poll feed holds polls the published estimate has not read, refit the
# random walk, check the gate, export the page's files and push them to
# estimador-web's main (Azure deploys on push). Run by launchd
# (ops/launchd/pt.estimador.nowcast.plist) every hour; a run with no new polls
# only checks the feed and exits.
#
#   scripts/nowcast_daily.sh             # the scheduled run
#   scripts/nowcast_daily.sh --no-push   # everything up to the commit, nothing pushed
#   scripts/nowcast_daily.sh --force     # refit even if the polls have not changed
#   scripts/nowcast_daily.sh --publish-run outputs/ACCEPTED_...  # export and push an existing run, no fit
#
# Nothing reaches the site unless every step passes: the fit exits 0, run.json's gate passes
# (r-hat <= 1.01 and ESS >= 400 on every value, no divergences), the export's own checks pass
# (published bias form, seats add to 230, shares add to 1, poll count matches) and the web
# validator passes. Otherwise the last good estimate stays online and an ntfy alert says why.
#
# Paths (override with the environment):
#   ELECTIONS  this checkout, pinned to a reviewed commit (never Bernardo's ~/code/estimador-elections)
#   FEED       estimador-data's poll feed CSV (written hourly by pt.estimador.poll-feed)
#   TRANSFERS  the folder with the surveys' tables of today's vote by the last one (tables.csv, and
#              history.json and places_*.json if there are any; estimador-data, private). Unset, the page "Quem mudou"
#              is left as it is: setting it is what publishes the page (docs/vote_transfers.md)
#   WEB        a detached worktree of estimador-web used only by this job; it is reset to origin/main
#              on every run, so never edit it by hand
set -uo pipefail

ELECTIONS=${ELECTIONS:-$HOME/code/estimador-elections-live}
FEED=${FEED:-$HOME/code/estimador-data/data/polls/feed/legislative_polls.csv}
WEB=${WEB:-$HOME/code/estimador-web-nowcast-publish}
PIXI=${PIXI:-$HOME/.pixi/bin/pixi}
TRANSFERS=${TRANSFERS:-}
NTFY_TOPIC=${NTFY_TOPIC:-bc-estimador}
FEED_MAX_AGE_HOURS=${FEED_MAX_AGE_HOURS:-26}
PREVIOUS_ELECTION=2025-05-18
export GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=60  # a transfer that stalls for a minute fails, instead of hanging
export GIT_TERMINAL_PROMPT=0                                     # nobody is there to type a password
OUTPUTS=$ELECTIONS/outputs
LOG=$OUTPUTS/nowcast_daily.log
STATE=$OUTPUTS/nowcast_daily.state      # "<poll hash> <run folder>" of the last published run
STALE_MARK=$OUTPUTS/nowcast_daily.stale_alerted
ATTEMPT=$OUTPUTS/nowcast_daily.attempt  # "<poll hash> <crashed|failed|accepted> <run folder> <tries>" of the last fit
ALERTED=$OUTPUTS/nowcast_daily.alerted  # the last failure alert, so a repeat within 6 h stays quiet
LOCK=$OUTPUTS/.nowcast_daily.lock
PUBLIC=public/data/elections/legislative-nowcast
BUILD_ONLY=data/build-only/elections/legislative-nowcast
ESTIMATE=(nowcast.json district_forecast.json contested_summary.json)
EXTRAS=("context.json" "municipalities.json" "history.json history.csv")  # each goes out, or stays as it was, alone
PRIVATE=(vote_transfers.json vote_transfers_places.json)                  # from unpublished surveys

PUSH=1
FORCE=0
PUBLISH_RUN=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-push) PUSH=0 ;;
    --force) FORCE=1 ;;
    --publish-run) PUBLISH_RUN="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 64 ;;
  esac
  shift
done

mkdir -p "$OUTPUTS"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(ts) $*" >> "$LOG"; }
# ntfy topics are public to anyone who knows the name: no home-folder paths in the text.
ntfy() { [ -n "$NTFY_TOPIC" ] || return 0; curl -s -m 20 -H "Title: $1" -d "${2//$HOME/~}" "https://ntfy.sh/$NTFY_TOPIC" > /dev/null 2>&1 || true; }
fail() {
  log "STOPPED: $1"
  if [ "$(cat "$ALERTED" 2>/dev/null)" != "$1" ] || [ -z "$(find "$ALERTED" -mmin -360 2>/dev/null)" ]; then
    ntfy "estimador nowcast: not published" "$1"
    printf '%s' "$1" > "$ALERTED"
  fi
  exit 1
}

take_lock() { mkdir "$LOCK" 2>/dev/null && echo $$ > "$LOCK/pid"; }
if ! take_lock; then
  # launchd never starts a second copy, but a hand run might overlap the scheduled one. The lock of a run that was
  # killed is taken over at once (the process it names is gone), and after four hours any lock is.
  holder=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -z "$(find "$LOCK" -maxdepth 0 -mmin +240 2>/dev/null)" ] && { [ -z "$holder" ] || kill -0 "$holder" 2>/dev/null; }; then
    log "another run holds $LOCK${holder:+ (process $holder)}"
    exit 0
  fi
  rm -rf "$LOCK"
  take_lock || { log "another run took $LOCK"; exit 0; }
fi
trap 'rm -rf "$LOCK"' EXIT

cd "$ELECTIONS" || fail "no checkout at $ELECTIONS"
log "START $(git log --oneline -1) push=$PUSH force=$FORCE${PUBLISH_RUN:+ publish-run=$PUBLISH_RUN}"

# What the polls are, independent of columns that change without a new poll (entered_at, notes):
# the hash of every poll since the last election, and how many there are.
poll_digest() {
  /usr/bin/python3 -I - "$1" "$PREVIOUS_ELECTION" <<'PY'
import csv, hashlib, sys
path, since = sys.argv[1], sys.argv[2]
keys = ("pollster", "fieldwork_start", "fieldwork_end", "sample_size", "AD", "PS", "CH", "IL", "L", "CDU", "BE", "PAN", "JPP", "Others")
rows = sorted(tuple((r.get(k) or "").strip() for k in keys) for r in csv.DictReader(open(path, encoding="utf-8")) if (r.get("fieldwork_end") or "") > since)
print(hashlib.sha256(repr(rows).encode()).hexdigest()[:16], len(rows))
PY
}

# What is wrong with the feed $1, in a line; nothing when it can be read. Wikipedia's rows come unchecked, and a typing
# error there would be online an hour later: shares that do not add to about 100 (what the feed asks of a poll entered
# by hand), an impossible sample, a date to come. With $2, the polls of the published run: the newest one must still be there.
feed_problem() {
  /usr/bin/python3 -I - "$1" "$PREVIOUS_ELECTION" "$(date +%F)" "${2:-}" <<'PY'
import csv, sys
from datetime import date
path, since, today, before = sys.argv[1:5]
PARTIES = ("AD", "PS", "CH", "IL", "L", "CDU", "BE", "PAN", "JPP", "Others")
def polls(p): return [r for r in csv.DictReader(open(p, encoding="utf-8")) if (r.get("fieldwork_end") or "") > since]
def number(v):
    try: return float(v or 0)
    except ValueError: return float("nan")
rows = polls(path)
for r in rows:
    who, n, total = f"{r.get('pollster')} of {r['fieldwork_end']}", number(r.get("sample_size")), sum(number(r.get(p)) for p in PARTIES)
    if r["fieldwork_end"] > today: sys.exit(print(f"{who}: a date to come"))
    if not 95 <= total <= 105: sys.exit(print(f"{who}: the shares add up to {total:.1f}"))
    if n and not 100 <= n <= 10000: sys.exit(print(f"{who}: a sample of {n:.0f}"))
if before:
    old, new = (max((r["fieldwork_end"][:10] for r in x), default=since) for x in (polls(before), rows))
    if (date.fromisoformat(old) - date.fromisoformat(new)).days > 3: print(f"the newest poll is of {new}, the published estimate read one of {old}")
PY
}

# Where the last election's voters are now, on the estimate just exported. It never stops the
# estimate itself: if it is refused, the page keeps its last table, which carries its own date.
transfers() {
  [ -n "$TRANSFERS" ] || return 0
  local extra=() places
  [ -s "$TRANSFERS/history.json" ] && extra=(--history "$TRANSFERS/history.json")
  places=$(ls "$TRANSFERS"/places_*.json 2>/dev/null | tail -1)
  [ -n "$places" ] && cp "$places" "$WEB/$PUBLIC/vote_transfers_places.json"
  if "$PIXI" run python -m src.vote_transfers.nowcast --web "$WEB" --tables "$TRANSFERS/tables.csv" ${extra[@]+"${extra[@]}"} >> "$LOG" 2>&1 \
    && validate; then
    log "vote transfers written"
  else
    log "vote transfers refused (see above); the page keeps its last table"
    # Only these two files go back: the estimate just exported sits in the same folder, not yet staged.
    as_on_main "${PRIVATE[@]}"
    ntfy "estimador vote transfers: not updated" "The estimate is published; the page Quem mudou keeps its last table."
  fi
}

validate() { (cd "$WEB" && node scripts/validate-data.mjs >> "$LOG" 2>&1); }

# The web worktree exactly as origin/main has it, whatever a stopped run left there: a rebase half way, a lock of
# a git that was killed (this job is the worktree's only user), a merge in the index, files nobody committed.
clean_web() {
  local git_dir
  git_dir=$(git -C "$WEB" rev-parse --absolute-git-dir) || return 1
  rm -f "$git_dir/index.lock" "$git_dir/HEAD.lock"
  if [ -d "$git_dir/rebase-merge" ] || [ -d "$git_dir/rebase-apply" ]; then
    git -C "$WEB" rebase --abort >> "$LOG" 2>&1 || rm -rf "$git_dir/rebase-merge" "$git_dir/rebase-apply"
  fi
  git -C "$WEB" reset -q --hard && git -C "$WEB" checkout -q --detach origin/main && git -C "$WEB" reset -q --hard origin/main \
    && git -C "$WEB" clean -fdq -- "$PUBLIC" "$BUILD_ONLY"
}

# One of the files beside the estimate as main has it (removed when main has none).
as_on_main() {
  local file
  for file in "$@"; do git -C "$WEB" checkout -q -- "$PUBLIC/$file" 2>/dev/null || rm -f "$WEB/$PUBLIC/$file"; done
}

# validate-data refused the export. If the estimate passes with the files beside it as they are on main, it goes
# out, with each new one of them that passes too.
without_the_bad_extra() {
  local keep extra file left=""
  keep=$(mktemp -d) || return 1
  cp "$WEB/$PUBLIC"/*.json "$WEB/$PUBLIC"/*.csv "$keep"/
  for extra in "${EXTRAS[@]}"; do as_on_main $extra; done
  if ! validate; then rm -rf "$keep"; return 1; fi
  for extra in "${EXTRAS[@]}"; do
    for file in $extra; do [ -e "$keep/$file" ] && cp "$keep/$file" "$WEB/$PUBLIC/$file"; done
    validate || { as_on_main $extra; left="$left $extra"; }
  done
  rm -rf "$keep"
  log "going out without the new$left (refused, see above); the site keeps its last"
  ntfy "estimador nowcast: a file left out" "The estimate goes out; the site keeps its last$left."
}

# Only files named here are ever committed: never what a hand run or a stopped write left in the folder, and the
# vote transfers (unpublished surveys) only while TRANSFERS is set.
stage() {
  local file names=("${ESTIMATE[@]}")
  for file in "${EXTRAS[@]}"; do names+=($file); done
  [ -n "$TRANSFERS" ] && names+=("${PRIVATE[@]}")
  for file in "${names[@]}"; do
    if [ -e "$WEB/$PUBLIC/$file" ]; then git -C "$WEB" add -- "$PUBLIC/$file" || return 1; fi
  done
  git -C "$WEB" add -- "$BUILD_ONLY/seat_forecast_simulations.json"
}

publish() {
  # Export run folder $1 into the publish worktree, validate, commit and push.
  local run="$1"
  local as_of last_poll mine
  [ -d "$WEB/.git" ] || [ -f "$WEB/.git" ] || fail "no web checkout at $WEB"
  git -C "$WEB" fetch -q origin main || fail "git fetch of estimador-web failed"
  clean_web || fail "could not reset $WEB to origin/main"
  "$PIXI" run python -m src.export_nowcast_web "$run" --web "$WEB" >> "$LOG" 2>&1 || fail "export refused $run (see $LOG)"
  validate || without_the_bad_extra || fail "validate-data refused the export of $run (see $LOG)"
  transfers
  stage || fail "git add failed"
  if git -C "$WEB" diff --cached --quiet; then log "export of $run matches main: nothing to push"; return 0; fi
  as_of=$(/usr/bin/python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['as_of'])" "$run/run.json")
  last_poll=$(/usr/bin/python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['last_poll'])" "$run/run.json")
  git -C "$WEB" -c user.name="estimador nowcast" commit -q -m "data: legislative nowcast of $as_of (polls to $last_poll)" -m "Run $(basename "$run"), fit at $(cat "$run/fit_commit.txt" 2>/dev/null || echo unknown)." || fail "commit failed"
  if [ "$PUSH" = 0 ]; then log "NOT PUSHED (--no-push): $(git -C "$WEB" log --oneline -1)"; return 0; fi
  mine=$(git -C "$WEB" rev-parse HEAD)
  local attempt=1
  until git -C "$WEB" push -q origin HEAD:main >> "$LOG" 2>&1; do
    [ $attempt -ge 4 ] && fail "push to estimador-web main failed 4 times"
    sleep $((attempt * 20))
    if ! { git -C "$WEB" fetch -q origin main && git -C "$WEB" rebase -q origin/main >> "$LOG" 2>&1; }; then
      git -C "$WEB" rebase --abort >> "$LOG" 2>&1
      fail "rebase onto main failed"
    fi
    # git merges line by line: somebody else's figures must not end up inside the files just checked.
    git -C "$WEB" diff --quiet "$mine" HEAD -- "$PUBLIC" "$BUILD_ONLY" || fail "main changed the estimate's own files meanwhile"
    attempt=$((attempt + 1))
  done
  log "PUSHED $(git -C "$WEB" log --oneline -1)"
  local summary
  summary=$(/usr/bin/python3 -I -c "
import json,sys
n=json.load(open(sys.argv[1]))
print(', '.join(f\"{r['party']} {r['median']*100:.1f}\" for r in n['national'][:4]))" "$WEB/public/data/elections/legislative-nowcast/nowcast.json")
  ntfy "estimador nowcast published" "Polls to $last_poll: $summary. The site deploys in about 15 minutes."
}

if [ -n "$PUBLISH_RUN" ]; then
  publish "$PUBLISH_RUN"
  log "ALL DONE"
  exit 0
fi

# 1. The feed.
[ -s "$FEED" ] || fail "the poll feed $FEED is missing or empty"
read -r digest npolls <<< "$(poll_digest "$FEED")" || fail "could not read $FEED"
[ -n "${npolls:-}" ] || fail "could not read $FEED"
if [ -n "$(find "$FEED" -mmin +$((FEED_MAX_AGE_HOURS * 60)) 2>/dev/null)" ]; then
  # Once a day at most: the hourly feed job (pt.estimador.poll-feed) has stopped.
  if [ -z "$(find "$STALE_MARK" -mmin -1440 2>/dev/null)" ]; then
    ntfy "estimador poll feed is stale" "$FEED was last written $(stat -f '%Sm' -t '%F %R' "$FEED"); the nowcast cannot see new polls until the feed runs again."
    touch "$STALE_MARK"
  fi
  log "feed is older than ${FEED_MAX_AGE_HOURS} h"
fi
last_digest=""; last_run=""
[ -f "$STATE" ] && read -r last_digest last_run < "$STATE"
if [ -n "$last_run" ] && [ -f "$OUTPUTS/$last_run/input_polls.csv" ]; then
  read -r _ last_n <<< "$(poll_digest "$OUTPUTS/$last_run/input_polls.csv")"
  # A hand entry that Wikipedia later lists can merge into one row; a bigger drop is a broken feed.
  if [ "$npolls" -lt "$((last_n - 3))" ]; then
    fail "the feed lists $npolls polls since $PREVIOUS_ELECTION, far fewer than the $last_n the published run read"
  elif [ "$npolls" -lt "$last_n" ]; then
    log "the feed lists $npolls polls, $last_n before (a merged entry?); going on"
  fi
fi
published_polls=""
[ -n "$last_run" ] && [ -f "$OUTPUTS/$last_run/input_polls.csv" ] && published_polls="$OUTPUTS/$last_run/input_polls.csv"
problem=$(feed_problem "$FEED" "$published_polls" 2>> "$LOG") || problem=${problem:-it cannot be read (see $LOG)}
if [ -n "$problem" ] && [ "$FORCE" = 0 ]; then fail "the poll feed looks wrong: $problem (--force reads it all the same)"; fi
if [ "$digest" = "$last_digest" ] && [ "$FORCE" = 0 ]; then
  log "no new polls ($npolls since $PREVIOUS_ELECTION, digest $digest)"
  exit 0
fi
# The same polls were fitted already: a failed fit fails the same way again (the seed is fixed),
# so it waits for new polls or --force; an accepted run that did not get online is published again.
attempt_digest=""; attempt_status=""; attempt_run=""; attempt_tries=""
[ -f "$ATTEMPT" ] && read -r attempt_digest attempt_status attempt_run attempt_tries < "$ATTEMPT"
if [ "$digest" = "$attempt_digest" ] && [ "$FORCE" = 0 ]; then
  if [ "$attempt_status" = "accepted" ] && [ -d "$OUTPUTS/$attempt_run" ]; then
    log "publishing $attempt_run again (accepted, not yet online)"
    publish "$OUTPUTS/$attempt_run"
    [ "$PUSH" = 1 ] && echo "$digest $attempt_run" > "$STATE"
    log "ALL DONE"
    exit 0
  fi
  if [ "$attempt_status" != "crashed" ]; then
    log "these polls failed in $attempt_run already; waiting for new polls (or --force)"
    exit 0
  fi
fi

# 2. The fit, on a frozen copy of the feed.
today=$(date +%F)
out="outputs/WIP_legislative_nowcast_rw_$(date +%Y%m%d_%H%M)"
mkdir -p "$out"
cp "$FEED" "$out/input_polls.csv"
git rev-parse HEAD > "$out/fit_commit.txt"
touch "$out/.made_by_nowcast_daily"
log "FIT_START $out ($npolls polls since $PREVIOUS_ELECTION, digest $digest)"
start=$(date +%s)
ESTIMADOR_WIKIPEDIA_POLLS="$PWD/$out/input_polls.csv" /usr/bin/caffeinate -is \
  "$PIXI" run python -m src.forecast_rw --out "$out" --as-of "$today" --draws 2000 --tune 2000 --chains 4 > "$out/fit.log" 2>&1
rc=$?
log "FIT_DONE rc=$rc in $(( $(date +%s) - start )) s"
if [ $rc -ne 0 ]; then
  # Not the model's answer on these polls: a killed process, a full disk, no network for pixi. Three tries in all.
  tries=1; status=crashed
  if [ "$digest" = "$attempt_digest" ] && [ "$attempt_status" = "crashed" ]; then tries=$((${attempt_tries:-1} + 1)); fi
  [ $tries -ge 3 ] && status=failed
  echo "$digest $status $(basename "$out") $tries" > "$ATTEMPT"
  fail "the fit exited $rc (try $tries of 3, see $ELECTIONS/$out/fit.log)"
fi
gate=$(/usr/bin/python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['diagnostics'].get('passes_gate'))" "$out/run.json" 2>/dev/null)
if [ "$gate" != "True" ]; then echo "$digest failed $(basename "$out")" > "$ATTEMPT"; fail "the fit in $out did not pass the convergence gate (passes_gate=$gate)"; fi

# 3. Accepted: the gate is the acceptance rule (CLAUDE.md, "When to mark as ACCEPTED").
accepted="outputs/ACCEPTED_legislative_nowcast_rw_v1_nobias_$(date +%Y%m%d)"
[ -e "$accepted" ] && accepted="${accepted}_$(date +%H%M)"
mv "$out" "$accepted" || fail "could not rename $out"
echo "$digest accepted $(basename "$accepted")" > "$ATTEMPT"
log "ACCEPTED $accepted"

# 4. Publish, then remember what was published.
publish "$ELECTIONS/$accepted"
[ "$PUSH" = 1 ] && echo "$digest $(basename "$accepted")" > "$STATE"

# 5. Keep the disk in check: drop the trace (about 75 MB) from this job's runs after 30 days; the
#    run stays reproducible from input_polls.csv, fit_commit.txt and the seed in run.json.
find "$OUTPUTS" -maxdepth 2 -name .made_by_nowcast_daily -mtime +30 2>/dev/null | while read -r mark; do
  rm -rf "$(dirname "$mark")/trace.zarr"
done
log "ALL DONE"
