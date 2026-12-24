# Who voted for whom in 2025

`src/voter_groups.py` makes the table behind the simulator's "Por grupo de eleitores" and the page
"Quem votou em quem": in each of the 20 domestic districts, how many people of each sex, age and level of
education voted for each list, blank or null, or stayed at home.

## Why the earlier table changed

The table in use since November 2026 takes the differences between groups from the Estudo Eleitoral Português
2024: 791 people on the mainland, 10 to 19 of them for each small party. Set beside the exit poll of 18 May 2025
(CESOP for RTP, 35,022 voters on the mainland), it gives the wrong winner among voters of 18 to 24 (Chega; the exit poll
has AD ahead) and too many IL voters among young women with a degree.

The new table takes from the exit poll how each sex and age, and each level of education, voted. It keeps the
survey for what an exit poll cannot see: who stayed at home, and how people of 65 to 74 differ from older ones.

What RTP and Público wrote about the exit poll holds in the new table: AD ahead among voters of 18 to 24, 45 to 54 and
55 to 64; Chega ahead from 25 to 44 and among people with secondary school; PS ahead from 65; AD, PS and Chega in that
order among graduates; PS ahead of Chega among women and behind it among men.

## How it is made

1. Start from the pattern of the survey (a logit with sex, age and education, weakly shrunk).
2. Adjust it, in turns, until it agrees with four things at once: the number of people in each group and district
   (Censos 2021), the official votes of each district, and the exit poll's shares by sex and age and by education. Each
   party's shares in the exit poll are first scaled to its official total, so the poll says who voted for whom and
   never how many.
3. Repeat everything 400 times with the survey resampled by municipality, the exit poll redrawn (a quarter of its size,
   since it interviewed at 50 polling places) and each group moved by as much as groups strayed from added effects in the
   survey's six waves since 2009. The 5th and 95th percentiles are the 90% margins: of the shares of each group
   and of every age, sex and level of education as a whole, and of the part of each party's votes that comes from each
   age, from women and from graduates (`precision` in the file).

## What it does not know

- Education is taken to move the vote by as much at every age. The six waves of the survey back that (groups stray by 0.05
  to 0.2 on the logit scale), but they are small.
- A district has its own official result and size of each group, and the country's differences between groups. Those
  differences change little from district to district: in the six waves, lasting effects of a district by age, by
  education and by sex have a standard deviation of 0.05 to 0.15 on the logit scale. The page widens a district's margins by
  that (`DISTRICT_STRAY`). The two waves with Chega in them are too few to say so of Chega alone.
- Madeira and the Azores use the mainland's differences too: neither source asked anyone there. Nobody asked JPP's voters
  either, so in Madeira its margins are as wide as if its groups could differ like those of any other party.
- The people are those of the 2021 census, not aged to 2025.
- Who stayed at home rests on 228 abstainers, so those margins are wide.

## Files that are not here

The survey (ICS, non-commercial) and the exit poll's table (the pollster's deposit with ERC) stay out of this repository.
The finished table is on the site since the owner agreed to it (24 December 2026): estimador-web,
`public/data/elections/parliamentary-2025/simulator-groups.json`.

```bash
python -m src.voter_groups --survey EEP_2002-2024.dta --exit-poll groups.csv --out simulator-groups.json
```
