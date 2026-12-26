"""Vote transfers: how the voters of one election vote in the next, or would vote today.

    model.py     one table from many surveys, both totals exact, each house with its own bias and
                 its own share of switchers who forget that they switched; with dates, the links move
    memory_prior.py  how many forget, calculated from the studies that asked the same people twice
    pairs.py     the tables between past elections, for the country and by município
    tables.py    the surveys' tables of vote by earlier vote (a file kept outside this repository)
    nowcast.py   where the last election's voters are now; writes what the website reads
    night.py     the table on election night, from the last pair of elections and the new totals

Method, tests and limits: docs/vote_transfers.md.
"""

# The eight modelled parties, then other lists with blank and null votes, then not voting.
PARTIES = ("AD", "PS", "CH", "IL", "L", "CDU", "BE", "PAN")
OTHER = "OBN"
ABSTAINED = "ABST"
CATEGORIES = PARTIES + (OTHER, ABSTAINED)
