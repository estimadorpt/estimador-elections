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
   share per polling house. The polls can only hint at it, so its starting point carries the evidence, and that is calculated,
   never picked: `memory_prior.py` pools every study found that asked the same people twice (Portugal 2005 to 2006, Germany
   1998 to 2005, Belgium 2009 to 2014, Norway), each weighed by its size and by how much countries and occasions differ, and
   predicts Portugal on a new occasion. It gives 34%, nine times in ten between 20% and 51% (33%, 17% to 53%, without the
   Portuguese study). When a new study appears, add it there and copy the two numbers it prints. The houses' shares are tied together:
   forgetting is mostly the voter's, so more houses do not measure it. The tests below ran with 30% (14% to 53%), and those of the
   links that move with 35% (20% to 54%).
4. **Past elections are read in the same way**: steps 1 to 3 on both official totals (`pairs.py`). The parishes' results do
   not move the national table. Five ways of using them were tested, and none beat the polls alone across two real elections.
   The national ranges also carry what the surveys leave out (`LEFT_OUT`), as in the British test.
5. **Since the last election the links move.** Each one walks over five equal stretches between the first survey and
   the last. How far it can go in a year has four possible sizes, one of them zero, equally likely beforehand; the surveys weigh the four
   and the draws mix them. So one fit gives today's table and that of every month since the first survey. A past month is
   read on that week's average. The error polls make in the end is taken to be the same on every day, and the average's own
   doubt is drawn apart for each. After the last survey the links stand still and only the parties' totals move.
6. **Places.** The national links are fitted to every mainland parish's two results and added up by município.

The margins hold nine draws in ten. They carry sampling and the surveys' bias, the share who forget,
the polling error of the estimate, how differently each party's earlier voters turn out or stay undecided
and, for places, how far one place may differ from the country.

Undecided people and those who would not vote are left out where a poll publishes them apart (Pitagórica).
Aximage has already shared its undecided out among the parties, partly by their earlier vote, so its tables
can read a little more loyal than its respondents. A group that the polls together interviewed
fewer than 100 times (`MIN_PEOPLE`) has no row in the page's file, and no balance with abstention is given
for today: its size is an assumption (`NEW_VOTERS`).

## What the tests say

Review of 24 December 2026, on the code of that day (one table since the election, step 5 left out). The marks to pass were written before the tests.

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

**Links that move (25 December 2026).** The model of steps 1 to 3 reads a year and a half of polls as one table. Three ways
were compared, with the marks written before the runs and each case run once: *moving* (step 5), *still* (one table) and *fading*
(one table, a poll counting half for every 120 days of age). The truth is the British Election Study panel in four stretches
between elections, 2016 to 2023: what people said right after voting, and wave by wave how they would vote now. Half of
the people made 20 tables like Portugal's, from two firms, with 25% or 45% of the switchers forgetting.

| | Moving | Still | Fading | Mark |
|---|---|---|---|---|
| 32 cases, votes misplaced of every 100 at the end | **4.4** | 4.8 | 4.7 | at least 0.3 better than still: 0.38 (0.13 to 0.64) |
| 90% ranges that hold the truth | 88% | 79% | 90% | at least 85% |
| Average error on how far the last winner's share moved, in points | **2.3** | 4.0 | 3.9 | none set |
| 8 cases where nothing moves, votes misplaced of every 100 | 3.5 | **3.4** | | at most 0.2 worse: 0.19 |
| Portugal's tables from the ninth on, each predicted from the earlier ones | better than still in 9 of 12 | | | better in total |

All the marks were met, two of them narrowly: when nothing moves the moving links lose a little, and fading predicted Portugal's tables
slightly better. It misread the earlier months of the British stretches (5.5 of 100 against 4.1), which the page shows, so the moving
links went in.

**Today's exact code on 84 invented elections (26 December 2026).** The page's test text describes the code that runs, so the test
of 24 December was made again on it: today's totals, 20 polls of the real sizes and on the real dates, and turnout, new voters,
memory and the size of the moves drawn at random. In half of them the links moved a little every day, in the other half all at once.
No mark was set beforehand.

- 89% of the 90% ranges held the truth (83% to 95% by figure), 90% for the change since the first poll. In the 44 with the full
  firm bias the model allows, 88%.
- Of 161 balances with a range clear of zero, 2 had the wrong sign; of 485 clear changes, 3.
- Loyalty reads high: 1.3 to 1.6 points when the links move no faster than the second of the four steps, about 3 when they move
  faster. The change since the first poll shows no such lean (0.2 points or less). In the British test loyalty read 0.5 high.

**Past elections: should the parishes also move the national table? (25 December 2026.)** Not as far as we can show. Five ways
of using them were compared with the polls alone. The rules were written before each run and each case was run once.

- *Two steps*, on the page from 24 December: the polls' table, then a table per município fitted to its parishes, the two
  settled 40 times at a weight of 0.95 for the parishes.
- *Halfway* between the two steps and one fit of the polls, every parish and eight census components (Greiner and Quinn 2010;
  Klima et al. 2019).
- *Joint*: steps 1 to 3 with the figures of places alone as one more witness, whose error is learned in each case.
- *Gemini's model*, written by Gemini from a brief that gave the problem and practice cases, not our methods or their scores, and
  frozen before it saw a test case. It was a library here for a day (commit 14fa31b).
- *Places alone*: McCartan and Kuriwaki's method (arXiv 2509.20194) with their own package, seine.

Votes misplaced, of every 100:

| Cases | Polls alone | Two steps | Halfway | Joint | Gemini's | Places alone |
|---|---|---|---|---|---|---|
| **Great Britain, 2015 to 2017 and 2017 to 2019**, the same people asked right after each election, 24 runs | **3.8** | 5.2 | 4.3 | 3.9 | 4.2 | 17.8 |
| Its six parts, 24 runs with 40 to 158 constituencies and small polls | 6.0 | 6.7 | **5.6** | 5.7 | 6.7 | 16.5 |
| Germany, 2021 and 2025: first vote by second vote in 31 states, counted ballots | 3.2 | 3.6 | 2.8 | 2.8 | **2.5** | 11.2 |
| New Zealand's split votes, five elections in three parts, and Scotland's of 2007 in five: 20 true counts | 2.1 | 2.2 | **1.7** | **1.7** | 1.9 | 10.7 |
| 16 invented elections on Portugal's parishes | 4.0 | 5.6 | 4.5 | **3.4** | 3.9 | 19.8 |
| 90% ranges that hold the truth, Great Britain | 92% | 77% | 83% | 80% | 78% | |
| 90% ranges that hold the truth, Germany | 98% | 92% | 97% | 90% | 89% | |

- **Britain decided it**, because it is the only truth between two elections. The German, New Zealand and Scottish counts compare two
  votes that one person cast on the same day. Across two elections places say much less about who went where (18 of 100
  misplaced, against 11), and every model that listens to them pays for it.
- **The rule was** that a model with places replaces the two steps if in Great Britain it misplaces fewer votes than the two steps
  and than the polls alone, is not clearly worse in the six parts, and its ranges hold at least 85% of the time. Gemini's model
  and the joint one beat the two steps, but not the polls alone, and their ranges held 78% and 80%. If neither passed and the polls
  alone were ahead of the two steps, the polls alone were to be proposed for past elections.
- **Before Britain, Gemini's model had won.** On the German counts its lead over the two steps (1.1 votes of 100, 95%
  interval 0.4 to 1.7) and over the polls alone (0.8, 0.3 to 1.2) was clear of chance. In Britain it did best of all from 2017
  to 2019 (3.1) and worst of the five from 2015 to 2017 (5.3), when UKIP lost most of its voters.
- **The joint model is the runner-up.** It is ahead of the polls alone in every other set and level with them in Britain, but its ranges
  are too narrow there. It would need wider ranges and a new test.
- **Britain is not Portugal either.** Its constituencies have about 72,000 voters, against 3,200 in a mainland parish, parties
  do not stand everywhere, and the truth is a panel put on the official totals: two halves of it are 1.9 votes of 100 apart. Two
  pairs of elections are only two.
- **What the polls alone lose.** Places are the only evidence that does not come from what people tell pollsters: an error that all
  polls share has nothing left to correct it. And when each Portuguese house was left out and predicted from the others, the polls
  alone did worst of the methods that read polls, mostly for 2022 to 2024 (the figures are in the private write-up, like the
  tables they come from). That test cannot see an error the left-out house shares, such as forgetting.
- **Printed tables.** Two more runs took what Ipsos and Ashcroft printed in 2017 and 2019. The polls alone misplaced 10.4 of 100, the
  two steps 9.0, halfway 5.6 and Gemini's 5.3. The rules asked for an explanation before any change, because the polls alone did
  worse than the two steps in both. Two things add up. Those tables have no answer for who stayed home, and people in them
  misremembered little: with the panel taken as the truth they fit a share of 0 to 20%, against the 30% of step 3.
  The 24 British runs were done again with the polls cut in the same way: the two steps were ahead only where 15% forget (5.7
  against 6.8, in 6 of 8 runs), not at 30% or 45%.
- **With the gaps of Portugal's own surveys**, where one small survey per pair asks who stayed home, the same 24 runs give:

  | Votes misplaced, of every 100 | Polls alone | Two steps | Halfway |
  |---|---|---|---|
  | Surveys like those of 2022 to 2024 | **3.5** | 5.0 | 4.5 |
  | Surveys like those of 2024 to 2025, with half the interviews | **3.6** | 5.1 | 4.2 |

- **The choice hangs on how much people forget.** The same surveys, eight runs at each true share, both kinds averaged:

  | Switchers who forget | Polls alone | Two steps | Halfway |
  |---|---|---|---|
  | 0% | 4.1 | 4.0 | **2.8** |
  | 5% | 4.0 | 4.0 | **2.8** |
  | 15% | 3.6 | 4.1 | **3.1** |
  | 30% | **2.6** | 5.0 | 4.2 |
  | 45% | **4.3** | 6.0 | 5.6 |

  Results by place make everybody look more loyal, which cancels an assumption about memory that is too strong and adds to one that
  is too weak. The lines cross near 20%. If a Portuguese panel ever shows that fewer than that forget, halfway is the better choice.
- **Averages of the methods** (looked at after the verdicts, so only a lead for a later test): the polls alone with the joint model and
  Gemini's would have misplaced 3.4 on average over the five sets above, against 3.8 for the polls alone.
- **Places alone do not say who went where in Portugal.** They have Chega keep 143 of every 100 voters from 2022 to 2024 (standard error 7),
  and past votes added to the census barely change it.

Of the 24 runs, Gemini's model stopped in two (and in two of the parts) because its chains disagreed; they were repeated with
three times the draws, and no other figure was touched.

Data: British Election Study internet panel, teaching version (CC BY 4.0, figshare 25460980): Fieldhouse, Green, Evans, Mellon, Prosser and
colleagues; constituency results and the 2011 census from the R package parlitools. Die Bundeswahlleiterin, representative
election statistics and results by polling district (dl-de/by-2-0), without Berlin 2021, whose districts were published after
the partial repeat of the election.

**The balances in each place.** The balances between the three largest parties in every New Zealand electorate, seven elections, 1,476
balances, with the polls' national table: the truth is inside the 90% range 94% of the time; where the range is clear of zero, the
direction is right 98% of the time; the mean error is 0.36% of the electorate's roll, against 0.39% with the two steps, and
smaller in 17 of 21 cases.

**Twenty tables from two firms (25 December 2026).** The model gives the tables of one firm a common lean
towards each party, but no error of their own on who moved where. Given one, of any size from 0.1 to 0.5 on the
logarithm, the fit to today's polls got no better, and at 0.3 the ranges of the three largest parties grew by 1 to 3 points in
all. So the model stays as it is. An error that both firms share cannot be seen in their tables: step 3 is the
only place it enters.

The other checks on Portugal's pairs lean on the unpublished tables, so their figures are in the private
write-up: results by parish alone miss part of the switching, and last time's links fitted to the night's
totals halve the error of assuming that nobody switched.

Step 3 decides the most and the surveys can only hint at it. In 40 British runs with surveys like Portugal's, where the true share is
known, the model read 16% when nobody forgot, 18% at 5%, 24% at 15%, 30% at 30% and 34% at 45%: it leans towards the truth and stays
near its own assumption. The share moves how many each party keeps, not the
direction of the balances. One Portuguese panel has measured it, in 2005 and 2006, on 304 people (step 3). New Zealand's figures are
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
| `history.json`, `links_*.json`, `places_*.json` | `pairs.py` | the page (earlier elections, where each party's voters came from, municípios), `night.py` |

`vote_transfers.json` also holds two things that need no table: `least_changed`, the fewest people on the mainland's
roll who can have done something else at each election, from the official results by parish (`results.py`), and the dates of
the polls. `months` follows the voters of the three largest parties month by month; its last date is today's estimate.

## Running it

```bash
D=~/code/estimador-data/data/polls/past_vote
pixi run transfers-pairs --surveys $D --out $D                     # past pairs, under a minute each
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
