# The live legislative nowcast

estimador.pt/pt/eleicoes/proximas-legislativas shows what the polls would give if the next
parliamentary election were held on the day of the latest poll. No election has been called; the
page is a nowcast, not a forecast to a date. This runbook covers the job that keeps it current.

## What runs

`pt.estimador.nowcast` (launchd, every hour, `ops/launchd/pt.estimador.nowcast.plist`) runs
`scripts/nowcast_daily.sh` in the dedicated checkout `~/code/estimador-elections-live`. That
checkout is pinned to a reviewed commit and never pulled by the job: move it deliberately
(`git fetch && git checkout --detach origin/main`) after a model change is merged.

Each run:

1. Reads the poll feed, `~/code/estimador-data/data/polls/feed/legislative_polls.csv`, written
   hourly by `pt.estimador.poll-feed` (estimador-data). It hashes the polls since the 18 May 2025
   election (pollster, fieldwork, sample, shares; not the notes or entry times). The same hash as
   the last published run means nothing new: the run exits.
2. Stops with an alert if the feed lists more than three polls fewer than the published run read
   (one to three fewer is logged: a hand entry Wikipedia later lists merges into one row), if the
   newest poll the published run read is gone, or if a poll cannot be right: shares that do not add
   to 95 to 105, a sample outside 100 to 10,000, a date still to come. Wikipedia's rows come
   unchecked, and a typing error there would otherwise be online an hour later; correct the row (or
   run with `--force` when it is right). It alerts once a day if the feed file is more than 26 hours
   old. Polls that were fitted already are not fitted again: a fit that fails the gate waits for new
   polls (or `--force`), one that crashed is tried three times in all, and an accepted run that did
   not get online is published again.
3. Copies the feed into a new `outputs/WIP_legislative_nowcast_rw_<date>_<time>/input_polls.csv`,
   records the commit in `fit_commit.txt`, and runs `python -m src.forecast_rw --as-of <today>
   --draws 2000 --tune 2000 --chains 4` on that copy (about 50 minutes).
4. Renames the folder `ACCEPTED_legislative_nowcast_rw_v1_nobias_<date>` only if the fit exited 0
   and `run.json` passes the gate (r-hat at most 1.01 and ESS at least 400 on every value).
5. Resets the web worktree `~/code/estimador-web-nowcast-publish` to `origin/main`, whatever a stopped
   run left there (a rebase half way, a lock, files nobody committed), exports the
   run (`src/export_nowcast_web.py`, which refuses a scenario bias form, a target other than the
   last poll, seats that do not add to 230, shares that do not add to 1, or a poll count that
   disagrees with `run.json`), runs estimador-web's `scripts/validate-data.mjs`, commits the
   files and pushes to `main` (fetch, rebase and retry up to four times: the football job pushes
   to the same branch). Azure deploys on push. Only files named in the script are committed, never
   whatever else is in the folder, and if somebody else changed the estimate's own files on `main` in
   the meantime it stops instead of letting git mix the two.
   If `TRANSFERS` is set, it then writes `vote_transfers.json` for the page "Quem mudou"
   (`docs/vote_transfers.md`); a refusal there leaves that page as it was and never stops the estimate.
   Three things beside the estimate never hold it back; each prints a note when it fails, and the
   page leaves its block out: the 308 municipalities (`municipalities.json`), what stands behind the
   estimate (`src/nowcast_context.py`, `context.json`) and the list of published estimates
   (`src/nowcast_history.py`, `history.json` and `history.csv`), which also picks up from the git
   log any estimate published since the last one it holds. One that is written but that the site's
   check refuses stays as it is on `main`, alone, and an alert names it.
6. Sends an ntfy alert (topic `bc-estimador`) with the new medians, or with the reason nothing
   was published (the same failure is not repeated within 6 hours). On any failure the last good
   estimate stays online.

The page lists the feed's rows the loader keeps (a sample size, a fieldwork end, one row per
pollster and fieldwork end, Wikipedia's first); the model's own count can differ by a poll the
Marktest history already holds, and the export refuses a gap of more than three.

Runs older than 30 days keep everything but `trace.zarr` (about 75 MB each); a run stays
reproducible from `input_polls.csv`, `fit_commit.txt` and the seed in `run.json`.

## Files

| Where | What |
|---|---|
| `outputs/nowcast_daily.log` | one line per step, every run |
| `outputs/nowcast_daily.state` | the poll hash and folder of the last published run |
| `outputs/nowcast_daily.attempt` | the poll hash, outcome (`crashed`, `failed` or `accepted`) and folder of the last fit, and how many times it was tried if it crashed |
| `outputs/.nowcast_daily.lock` | there while a run lasts, with its process number; the lock of a run that was killed is taken over by the next |
| `~/Library/Logs/estimador-nowcast{,.err}.log` | launchd's stdout and stderr |
| estimador-web `public/data/elections/legislative-nowcast/` | `nowcast.json`, `district_forecast.json`, `contested_summary.json`, `municipalities.json`, `context.json`, `history.json`, `history.csv` |
| estimador-web `data/build-only/elections/legislative-nowcast/` | `seat_forecast_simulations.json` (read at build only) |

`district_forecast.json` also says how often each party wins its first, second... seat in each district
(`seats`, `at_least`). The Círculos page places the 230 seats from it (`docs/district_seats_2026-12-25.md`);
without it the page goes back to its table.

## By hand

```bash
cd ~/code/estimador-elections-live
scripts/nowcast_daily.sh --no-push                 # a full run that commits in the web worktree but does not push
scripts/nowcast_daily.sh --force                   # refit and publish even without new polls
scripts/nowcast_daily.sh --publish-run outputs/ACCEPTED_...   # publish an existing run, no fit
launchctl kickstart gui/$(id -u)/pt.estimador.nowcast         # the scheduled job, now
```

## Install

```bash
git -C ~/code/estimador-web worktree add --detach ~/code/estimador-web-nowcast-publish origin/main
cp ~/code/estimador-elections-live/ops/launchd/pt.estimador.nowcast.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/pt.estimador.nowcast.plist
```

## When an election is called

The page and the job read the estimate at the last poll. Once a date is set, the forecast to that
date (`pixi run forecast <YYYY-MM-DD>`) replaces it; the job, the export's "not a nowcast" check
and the page's copy all need that change together.
