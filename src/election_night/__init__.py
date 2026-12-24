"""Election night projection for the Portuguese legislative elections.

Results are published parish by parish, small ones first, so for hours the count is a poor guide to
the result. This package compares every counted parish with what was expected of it, takes the
difference (the surprise), works out how far that surprise should be believed in the places still
out, and gives votes and seats with their margins.

    parishes.py     results of 2009 to 2025 by parish, on one map and one set of parties
    expected.py     what each parish was expected to give, before the first count
    covariance.py   how a surprise in one parish travels to others
    learn.py        the sizes of those links, by maximum likelihood on past elections
    projection.py   the projection itself
    replay.py       past nights replayed against simpler methods
    cartogram.py    Portugal drawn by votes, for the map
    export_web.py   the files the website reads

Method, tests and limits: docs/election_night.md.
"""
