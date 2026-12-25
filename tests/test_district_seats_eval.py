import numpy as np

from src.evaluation.district_seats import chances, misplaced, place, round_to


def test_the_chance_of_each_deputy_adds_up_to_the_seats():
    won = np.array([[[2, 1]], [[3, 0]], [[1, 2]], [[2, 1]]])  # draws, district, parties
    got = chances(won)
    assert got[0].tolist() == [[1.0, 0.75, 0.25], [0.75, 0.25, 0.0]]
    assert got.sum() == 3


def test_the_seats_fill_every_district_and_every_party():
    # Alone, the first district would give both seats to the first party; the country gives it only two.
    chance = np.array([[[1.0, 0.6], [0.4, 0.0]], [[0.9, 0.3], [0.8, 0.0]]])
    assert place(chance, [2, 2]).tolist() == [[2, 0], [1, 1]]
    assert place(chance, [2, 2], [2, 2]).tolist() == [[1, 1], [1, 1]]


def test_mean_seats_become_whole_and_add_up():
    assert round_to(np.array([1.6, 0.3, 2.1]), 4).tolist() == [2, 0, 2]


def test_a_seat_with_the_wrong_party_counts_once():
    assert misplaced(np.array([[2, 0], [1, 1]]), np.array([[1, 1], [1, 1]])) == 1
