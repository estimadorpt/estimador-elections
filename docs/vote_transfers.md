# Vote transfers

Who changed vote: of 100 people who voted for a party last time, how many would choose each party
today, how the parties exchanged votes between two elections, and a first table on election night.
Code in `src/vote_transfers/`, tests in `tests/test_vote_transfers.py`.

## Method

1. **The totals are fixed.** Every table adds up to the official results or, for today, to the live
   estimate, draw by draw.
2. **Surveys give the links.** Each survey keeps its own bias towards an earlier and a later vote, half
   of it shared with its house's other surveys. Polls taken over a year are read against the estimate of
   the middle of their fieldwork. The links start from a table where people mostly stay (`LOYAL`).
3. **People forget that they switched.** A share of switchers name today's party as last time's, one
   share per polling house. The prior centres on 30%, nine times in ten between 14% and 53%: panels
   that asked the same people twice lose a quarter to a half of switching this way (Schoen 2009 for
   Germany; for the Netherlands, 30% of voters switched by their own memory and 44% by the panel). The
   houses' shares are tied together: forgetting is mostly the voter's, so more houses do not measure it.
4. **Parishes move the table** (past elections only: nobody votes by parish between elections). Each
   município gets a table of its own that fits its parishes' two results. The sum of those tables and
   the surveys' table settle on one in between, 40 rounds at a weight of 0.95 for the parishes a round
   (`pairs.with_parishes`).
5. **A second reading of the parishes** (past elections only). `parish_model.py` fits the surveys and
   every parish at once: each parish's links are the country's, changed by its município and by eight
   components of its census figures (`data/parish_census_components.csv`), and a parish's result counts
   for a twentieth of its size beside the interviews. The published table is halfway between this one and
   step 4's, and every draw moves as the table does.
6. **Places.** The national links are fitted to every mainland parish's totals and added up by
   município. A município's own table from step 4 did no better at this on New Zealand's electorates.

The margins hold nine draws in ten. They carry sampling and the surveys' bias, the share who forget,
the polling error of the estimate, how differently each party's earlier voters turn out or stay undecided
and, for places, how far one place may differ from the country. The parishes narrow the draws more than
they earn, so each also gets a random change of its links, with the size that made New Zealand's ranges hold.

Undecided people and those who would not vote are left out where a poll publishes them apart (Pitagórica).
Aximage has already shared its undecided out among the parties, partly by their earlier vote, so its tables
can read a little more loyal than its respondents. A group that the polls together interviewed
fewer than 100 times (`MIN_PEOPLE`) has no row in the page's file, and no balance with abstention is given
for today: its size is an assumption (`NEW_VOTERS`).

## What the tests say

Review of 24 December 2026, on the code as it is. The marks to pass were written before the tests.

| Test | Result |
|---|---|
| 81 invented elections with today's totals, today's polls and their sizes; turnout, new voters and memory drawn at random | 93% of the 90% ranges held the truth (88% to 96% by figure); loyalty read 0.4 to 1.3 points too high, balances within 0.2 |
| The same with the links centred on no loyalty, as the code first had it | loyalty read 2 to 2.4 points too low, 87% of ranges held |
| Each poll predicted from the others | 97% of 540 figures inside the 90% predictive range |
| Each poll and each house left out, only the newest polls, memory from 0% to 50% | every main figure stays inside its published range and no published balance changes sign |
| New Zealand's true split votes, seven elections, 15%, 30% and 45% of the splits hidden from eight simulated polls of 1,000 | 2.9% of votes misplaced with steps 1 to 3 (1.3% to 5.7%), 2.3% with step 4 (1.6% to 3.2%), 2.1% with step 5 (1.2% to 3.8%); 20% to 27% if nobody splits |
| The balances between the three largest parties in each New Zealand electorate | 94% inside the 90% range; where the range is clear of zero, the direction is right 93% to 100% of the time |
| Portugal's municípios from a table fitted to each district, not the country | every published balance clear of zero keeps its direction |
| Two runs with different random numbers | main figures within 1 point |

The ranges came from rounds of repairs, so treat 93% as what this set of invented elections gives, not as a promise.

**What the review changed:** the links' starting point, the memory error shared by the houses, half of a
house's bias shared by its surveys, more room for turnout by party, the polls' real sizes and dates, no
group under 100 people, and no heading that calls one balance the largest: the ranges overlap.

**Surveys and places together (step 4).** Before the review, on the same seven elections, a weight of
0.90, 0.95 or 0.98 for the places gave 2.0% to 4.2%, 2.1% to 3.5% and 2.5% to 3.2% of votes misplaced.
Without the change of the links, 62% of the 90% ranges held; with it, 96%.

**Halfway between two readings (step 5, 25 December 2026).** By itself the single fit of polls and
parishes (Greiner and Quinn 2010; Klima et al. 2019) does worse than step 4 unless the parishes weigh little.
The two misplace different votes, and halfway does better than either. New Zealand's 2005 and 2014
elections chose its settings and the other five judged them.

| Test | Step 4 | Halfway |
|---|---|---|
| New Zealand, the five elections that did not choose the settings: votes misplaced | 2.3% | 2.1%, better in all five |
| All seven elections: 90% ranges that hold | 97% | 96% |
| 16 invented elections over Portugal's parishes: votes misplaced (polls alone: 4.4%) | 4.6% | 4.1%, better in 15 |
| The same elections with places twice as different: 90% ranges that hold the truth | 94% | 96% |
| Portuguese polling firms left out, seven | | better in four; the mark was five |
| The same on surveys not used before, four | | better in all four, two of them narrowly |

How sure this is: about 25 ways of combining polls and parishes were tried in one night. Halfway missed its
first mark on Portugal's firms, and the mark it then met was set for new surveys, two of them from firms already
seen. The parishes themselves are worth less on the invented elections than in New Zealand: halfway beat the polls
alone in 7 of 16, by a lot where 45% or more forgot their switch (4.8% misplaced against 6.7%), and lost
narrowly where fewer did (3.7% against 3.4%).

Its weak point: where the polls hid 45% of New Zealand's splits, well over the 30% that step 3 expects, halfway
did worse than step 4 in all seven elections (3.0% against 2.6%). With 15% and 30% hidden it did better in all.
The invented elections over Portugal's parishes do not repeat this: with 45% or more forgotten, halfway
was better in four of five. New Zealand's test has no census figures.

**Twenty tables from two firms (25 December 2026).** The model gives the tables of one firm a common lean
towards each party, but no error of their own on who moved where. Given one, of any size from 0.1 to 0.5 on the
logarithm, the fit to today's polls got no better, and at 0.3 the ranges of the three largest parties grew by 1 to 3 points in
all. So the model stays as it is. An error that both firms share cannot be seen in their tables: step 3 is the
only place it enters.

In Portugal the truth is unknown, so the test leaves one polling house out at a time and asks how well the
table from the others predicts it. Adding the parishes helped for six of the seven houses in the two pairs.
A table per município did better than one per district.

The other checks on Portugal's pairs lean on the unpublished tables, so their figures are in the private
write-up: results by parish alone miss part of the switching, and last time's links fitted to the night's
totals halve the error of assuming that nobody switched.

Step 3 decides the most and the surveys cannot settle it: in simulations the fit looks as good
whether people forgot nothing or 45%. It moves how many each party keeps, not the
direction of the balances. No Portuguese panel has measured it. New Zealand's figures are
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

`data/parish_census_components.csv` is public: `scripts/parish_census.py` makes it from the synthetic
population that estimador.pt publishes. Run it again if `results.parish_pair` comes to
hold other parishes: a parish without census figures stops `transfers-pairs`.

## Running it

```bash
D=~/code/estimador-data/data/polls/past_vote
pixi run transfers-pairs --surveys $D --out $D                     # past pairs: about 6 minutes
pixi run transfers --web ../estimador-web --tables $D/tables.csv --history $D/history.json --out /tmp/look.json
pixi run transfers-night --links $D/links_2024_2025.json --projection votes.npz --out night.json
```

Without `--out`, `transfers` writes `vote_transfers.json` into the web checkout, and the website shows
the page as soon as the file is there.

**Publishing.** The hourly job (`docs/live_nowcast.md`) writes the file after each new estimate only
if `TRANSFERS` names the folder above. The owner allowed the use of the breakdowns on this page on 24
December 2026, and the page went up that night. The setting is in the environment of
`ops/launchd/pt.estimador.nowcast.plist`. After new surveys or a change of the model, refresh the page without
a new fit: `TRANSFERS=$D scripts/nowcast_daily.sh --publish-run outputs/ACCEPTED_...`. To turn the page
off: unset it, reload the job, and delete the two files from estimador-web's main.
