from datetime import datetime, timedelta, timezone

from sentinel_api.dwell import Interval, Sample, appearances, merge_intervals, zone_visits
from sentinel_api.geometry import point_in_polygon, polygon_problem

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
GAP = timedelta(seconds=2)
RIGHT_HALF = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]


def at(seconds):
    return T0 + timedelta(seconds=seconds)


def samples(sides, start=0):
    """One sample per second: 'i' = inside the right half, 'o' = outside."""
    return [Sample(at(start + n), 0.8 if s == "i" else 0.2, 0.5) for n, s in enumerate(sides)]


def visits(items):
    return [
        ((v.start - T0).total_seconds(), (v.end - T0).total_seconds(), v.exit_observed)
        for v in zone_visits(items, RIGHT_HALF, confirm=3, gap=GAP)
    ]


def test_visit_is_dated_from_first_sample_on_each_side():
    assert visits(samples("ooiiiiooo")) == [(2, 6, True)]


def test_jitter_does_not_create_or_split_visits():
    assert visits(samples("oioioo")) == []
    assert visits(samples("iiiioiiiiooo")) == [(0, 9, True)]


def test_reentry_makes_two_visits():
    assert visits(samples("iiioooiiiooo")) == [(0, 3, True), (6, 9, True)]


def test_lost_track_closes_visit_at_last_sighting():
    assert visits(samples("iiii") + samples("iiii", start=60)) == [(0, 3, False), (60, 63, False)]


def test_unconfirmed_step_out_before_loss_is_the_exit():
    assert visits(samples("iiiio")) == [(0, 4, True)]


def test_samples_do_not_confirm_across_a_gap():
    assert visits(samples("ii") + samples("i", start=60)) == []


def test_no_samples():
    assert visits([]) == []


def test_appearances_split_on_gap():
    found = appearances(samples("ooo") + samples("oo", start=10), GAP)
    assert found == [Interval(at(0), at(2)), Interval(at(10), at(11))]


def test_merge_joins_overlap_and_id_switch_but_not_an_observed_exit():
    assert merge_intervals([Interval(at(0), at(9)), Interval(at(2), at(4), True)], GAP) == [
        Interval(at(0), at(9))
    ]
    assert merge_intervals([Interval(at(5), at(8), True), Interval(at(0), at(4))], GAP) == [
        Interval(at(0), at(8), True)
    ]
    separate = [Interval(at(0), at(4), True), Interval(at(5), at(8), True)]
    assert merge_intervals(separate, GAP) == separate


def test_concave_polygon():
    notch = [(0, 0), (1, 0), (1, 1), (0.5, 0.3), (0, 1)]
    assert point_in_polygon(0.5, 0.2, notch)
    assert not point_in_polygon(0.5, 0.8, notch)


def test_polygon_problems():
    assert polygon_problem(RIGHT_HALF) is None
    assert "3 points" in polygon_problem([(0, 0), (1, 1)])
    assert "cross" in polygon_problem([(0, 0), (1, 1), (1, 0), (0, 1)])
    assert "area" in polygon_problem([(0, 0), (0.5, 0.5), (1, 1)])
