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
4. **Past elections have a model of their own** (`polls_and_parishes.py`), because every parish has two results.
   A first model reads who went where from the parishes alone: moves differ by município, by district and with
   each parish's census traits. Its table is then one more witness beside the surveys, with an error as large as
   its distance from what the surveys alone say. Both are read together, on exact totals and inside the bounds that each
   parish's two results set. The surveys carry their houses' leans, people who forget that they switched (the
   prior of step 3) and earlier abstainers who say that they voted.
5. **Places.** The national links are fitted to every mainland parish's totals and added up by município.

The margins hold nine draws in ten. They carry sampling and the surveys' bias, the share who forget,
the polling error of the estimate, how differently each party's earlier voters turn out or stay undecided
and, for places, how far one place may differ from the country.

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
| New Zealand's true split votes, seven elections, 15%, 30% and 45% of the splits hidden from eight simulated polls of 1,000 | 2.9% of votes misplaced with steps 1 to 3 (1.3% to 5.7%); 20% to 27% if nobody splits |
| Two runs with different random numbers | main figures within 1 point |

The ranges came from rounds of repairs, so treat 93% as what this set of invented elections gives, not as a promise.

**What the review changed:** the links' starting point, the memory error shared by the houses, half of a
house's bias shared by its surveys, more room for turnout by party, the polls' real sizes and dates, no
group under 100 people, and no heading that calls one balance the largest: the ranges overlap.

**Past elections: how the model was chosen (25 December 2026).** Six ways of using the parishes were
compared on true counts, always against the polls alone. The rules were written before any run and each case was run once.

- *Two steps*, on the page from 24 December: the polls' table, then a table per município fitted to its parishes, the two
  settled 40 times at a weight of 0.95 for the parishes.
- *Halfway* between the two steps and one fit of the polls, every parish and eight census components (Greiner and Quinn 2010;
  Klima et al. 2019).
- *Places alone*: McCartan and Kuriwaki's method (arXiv 2509.20194) with their own package, seine.
- *Joint*: steps 1 to 3 with the figures of places alone as one more witness.
- *Gemini's model*, step 4 above. Gemini wrote it from a brief that gave the problem and the practice cases, not our methods or
  their scores, and it was frozen before it saw a test case (`solve.py`, sha256 510154132e61). `polls_and_parishes.py` is the
  same model: its density equals the frozen one at 200 random points of three cases, and its first two steps differ by less
  than the frozen code differs from itself when its starting point moves by a billionth.

Votes misplaced, of every 100:

| Cases | Polls alone | Two steps | Halfway | Joint | Gemini's | Places alone |
|---|---|---|---|---|---|---|
| German federal elections of 2021 and 2025: true counts of first vote by second vote in 31 states | 3.2 | 3.6 | 2.8 | 2.8 | **2.5** | 11.2 |
| New Zealand's split votes, five elections in three parts, and Scotland's of 2007 in five: 20 true counts | 2.1 | 2.2 | 1.7 | 1.7 | 1.9 | 10.7 |
| 16 invented elections on Portugal's parishes | 4.0 | 5.6 | 4.5 | 3.4 | 3.9 | 19.8 |
| 12 more in which earlier abstainers say that they voted | 5.7 | 6.0 | | | **5.4** | |
| 90% ranges that hold the truth, Germany | 98% | 92% | 97% | 90% | 89% | |

- **Germany decided it.** Nobody had used those counts, and the rule was that Gemini's model replaces the two steps if its lead over them
  is clear of chance: it misplaces 1.1 votes fewer (95% interval 0.4 to 1.7), 0.8 fewer than the polls alone (0.3 to 1.2)
  and 0.3 fewer than the joint model (0.1 to 0.6). Against *halfway* the lead is not clear (0.3, from 0.7 to -0.1).
- **It had missed a mark before.** In the first contest it had to be the best of five on 11 of the 20 true counts, and was on 5. So it
  was put to one more test, on new counts, before any change.
- **Its weak point is memory.** The German polls hid 15%, 30% or 45% of the splits. At 15% and 30% it misplaced 1.7 and 2.4 votes
  (polls alone 4.4 and 2.4). At 45% it misplaced 3.6, more than the polls alone (2.8), and its ranges held 83%.
- **Places alone do not say who went where.** On Portugal's own parishes they have Chega keep 143 of every 100 voters from 2022 to
  2024 (standard error 7), and past votes added to the census barely change it. The package's own test rejects what the method assumes
  for IL and Livre in both of the last pairs.
- **In Portugal the truth is unknown**, so the test there leaves one polling house out at a time and asks how well the table from the
  others predicts it. Gemini's model did better than the polls alone. On the last two pairs all of its figures are inside the ranges that
  the two steps had given (figures in the private write-up).

German data: Die Bundeswahlleiterin, representative election statistics and results by polling district (dl-de/by-2-0). Berlin 2021 is left
out, because its polling districts were published after the partial repeat of the election.

**The balances in each place.** Rules first, then one run: the balances between the three largest parties in every New Zealand
electorate, seven elections, 1,476 balances. The truth is inside the 90% range 94% of the time; where the range is clear of zero,
the direction is right 98% of the time; the mean error is 0.36% of the electorate's roll, against 0.39% with the two steps, and
smaller in 18 of 21 cases. In Portugal, tables fitted to each district turn no município's balance that is clear of zero, and
other random numbers move no figure of the three largest parties by more than 0.2 points, nor any by more than 0.5.

**Twenty tables from two firms (25 December 2026).** The model gives the tables of one firm a common lean
towards each party, but no error of their own on who moved where. Given one, of any size from 0.1 to 0.5 on the
logarithm, the fit to today's polls got no better, and at 0.3 the ranges of the three largest parties grew by 1 to 3 points in
all. So the model stays as it is. An error that both firms share cannot be seen in their tables: step 3 is the
only place it enters.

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

## Running it

```bash
D=~/code/estimador-data/data/polls/past_vote
pixi run transfers-pairs --surveys $D --out $D                     # past pairs, one to two minutes each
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
