# Vote transfers

Who changed vote: of 100 people who voted for a party last time, how many would choose each party
today, how the parties exchanged votes between two elections, and a first table on election night.
Code in `src/vote_transfers/`, tests in `tests/test_vote_transfers.py`.

## Method

1. **The totals are fixed.** Every table adds up to the official results or, for today, to the live
   estimate, draw by draw.
2. **Surveys give the links.** Each survey keeps its own bias towards an earlier and a later vote.
   Polls taken over a year are read against the estimate of their own week.
3. **People forget that they switched.** A share of switchers name today's party as last time's, one
   share per polling house. The prior centres on 30%, nine times in ten between 14% and 53%: panels
   that asked the same people twice lose a quarter to a half of switching this way (Schoen 2009 for
   Germany; for the Netherlands, 30% of voters switched by their own memory and 44% by the panel).
4. **Parishes move the table** (past elections only: nobody votes by parish between elections). Each
   município gets a table of its own that fits its parishes' two results. The sum of those tables and
   the surveys' table settle on one in between, 40 rounds at a weight of 0.95 for the parishes a round
   (`pairs.with_parishes`).
5. **Places.** The national links are fitted to every mainland parish's totals and added up by
   município. A município's own table from step 4 did no better at this on New Zealand's electorates.

The margins hold nine draws in ten. They carry sampling and the surveys' bias, the share who forget,
the polling error of the estimate and, for places, how far one place may differ from the country. Step 4
narrows the draws more than it earns, so each also gets a random change of its links, with the size that
made New Zealand's ranges hold.

## What the tests say

| Test | Result |
|---|---|
| 48 invented elections, switchers forget 20% to 50% | 3.0% of votes misplaced with step 3, 5.6% without; 93% of ranges held the truth, 65% without |
| The same, forgetting 5% to 25% | 4.8% with, 3.2% without |
| The same, no forgetting | 7.5% with, 2.2% without |
| New Zealand's true split votes, 30% of splits hidden from the survey | 1.9% with, 5.6% without; the two cross at about 20% hidden |
| New Zealand, a simulated survey of 1,350 fitted to the national totals | 3.0% to 3.7% misplaced over seven elections (20% to 27% if nobody splits) |
| New Zealand, results by polling place only, no survey | 3.0% to 4.4% misplaced over seven elections |
| Election night, six pairs of New Zealand elections | 2% to 5% |
| One place: New Zealand's national links on each electorate's totals | 3% to 4% on average, 18% at worst |

**Surveys and places together (step 4).** New Zealand's seven elections, eight simulated polls of 1,000
from four houses with a bias of their own, and a share of the switching hidden from them. Votes misplaced:

| Hidden | Steps 1 to 3 | With every polling place, weight 0.90 | 0.95 | 0.98 |
|---|---|---|---|---|
| Nothing | 6.0% | 4.2% | 3.5% | 3.2% |
| 15% | 4.8% | 3.3% | 2.9% | 2.9% |
| 30%, as the prior expects | 2.3% | 2.0% | 2.1% | 2.5% |
| 45% | 2.9% | 2.5% | 2.5% | 2.7% |

So the places insure step 3 against a wrong prior. With the change of the links added, the 90% ranges
held 96% of the true shares (12 runs), against 62% without it and 77% for steps 1 to 3 alone.

In Portugal the truth is unknown, so the test leaves one polling house out at a time and asks how well the
table from the others predicts it. Adding the parishes helped for six of the seven houses in the two pairs.
A table per município did better than one per district.

The other checks on Portugal's pairs lean on the unpublished tables, so their figures are in the private
write-up: results by parish alone miss part of the switching, and last time's links fitted to the night's
totals halve the error of assuming that nobody switched.

Step 3 decides the most and the surveys cannot settle it: in simulations the fit looks as good
whether people forgot nothing or 45%. No Portuguese panel has measured it. New Zealand's figures are
two votes on one ballot (party and candidate), an easier case than two elections; the data are Pavia's
`ei.Datasets` (CRAN).

## Data, and what may be published

The surveys' tables come from breakdowns read from the reports deposited with ERC, and for the past
pairs also from the Estudo Eleitoral Português. The breakdowns have not been published. They live in
estimador-data, which is private and keeps `data/` out of git, under `data/polls/past_vote/` on the
Mac. **Never commit them, or a table made from them, here or in estimador-web by hand:** the job alone
publishes the page's two files.

| File | Made by | Read by |
|---|---|---|
| `tables.csv` | estimador-data `scripts/past_vote_tables.py` | `nowcast.py` |
| `surveys_<first>_<second>.json` | once per past pair, by hand from the deposited reports, the exit poll and the post-election study | `pairs.py` |
| `history.json`, `links_*.json`, `places_*.json` | `pairs.py` | the page (earlier elections, municípios), `night.py` |

## Running it

```bash
D=~/code/estimador-data/data/polls/past_vote
pixi run transfers-pairs --surveys $D --out $D                     # past pairs: about 5 minutes
pixi run transfers --web ../estimador-web --tables $D/tables.csv --history $D/history.json --out /tmp/look.json
pixi run transfers-night --links $D/links_2024_2025.json --projection votes.npz --out night.json
```

Without `--out`, `transfers` writes `vote_transfers.json` into the web checkout, and the website shows
the page as soon as the file is there.

**Publishing.** The hourly job (`docs/live_nowcast.md`) writes the file after each new estimate only
if `TRANSFERS` names the folder above. The owner allowed the use of the breakdowns on this page on 24
December 2026. To turn the page on: add `TRANSFERS` to the environment of `ops/launchd/pt.estimador.nowcast.plist`,
reload the job, and run `scripts/nowcast_daily.sh --publish-run outputs/ACCEPTED_...` with it set. To
turn it off: unset it and delete the file from estimador-web's main.
