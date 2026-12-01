"""最大池化、状态区分、稳定并列、增量刷新与旧引用反传。"""
import unittest

import numpy

from overlap_pool import (
    Block,
    MissingReferenceError,
    PoolSession,
    WindowGrid,
    WindowStatus,
    backward,
    max_pool,
)


def block(name, origin, version, priority, values, coverage=None):
    return Block(name, origin, version, priority, numpy.asarray(values, dtype=float), coverage)


def sample_grid():
    return WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))


class PoolTest(unittest.TestCase):
    def test_sample_values(self):
        from materials import manifest, read

        events = manifest()
        grid = WindowGrid(
            events["logical_shape"],
            events["tap_window"],
            events["stride"],
            events["dilation"],
            events["pad"],
        )
        coverage = read("coverage").astype(bool)
        session = PoolSession(grid)
        session.submit(block("R", (0, 2), 1, 4, read("right"), coverage))
        session.submit(block("L", (0, 0), 1, 3, read("left")))
        result = session.build()
        expected = numpy.array(
            [
                [1.0, 3.0, 8.0, numpy.nan],
                [2.0, 3.0, 8.0, 0.0],
                [4.0, 6.0, 7.0, 0.0],
                [5.0, 6.0, 7.0, 0.0],
            ]
        )
        numpy.testing.assert_array_equal(result.output, expected)
        self.assertEqual(result.status_at((0, 3)), WindowStatus.UNCOVERED)
        self.assertEqual(result.counts()["UNCOVERED"], 1)

    def test_tie_uses_smallest_logical_coordinate(self):
        grid = WindowGrid((2, 3), (2, 2), (1, 1), (1, 1), (0, 0, 0, 0))
        store_grid = max_pool(
            _store(block("A", (0, 0), 1, 1, [[5, 5], [5, 5]])), grid
        )
        # 值相同，(0, 0) 是所有并列点的最小坐标。
        self.assertEqual(store_grid.winner_at((0, 0)).logical, (0, 0))
        self.assertEqual(store_grid.winner_at((0, 1)).logical, (0, 1))

    def test_nan_skipped_but_inf_is_a_value(self):
        grid = WindowGrid((2, 2), (2, 2), (1, 1), (1, 1), (0, 0, 0, 0))
        result = max_pool(
            _store(block("A", (0, 0), 1, 1, [[numpy.nan, -numpy.inf], [-numpy.inf, 1.0]])),
            grid,
        )
        self.assertEqual(result.value_at((0, 0)), 1.0)
        result = max_pool(
            _store(block("A", (0, 0), 1, 1, [[numpy.nan, -numpy.inf], [-numpy.inf, numpy.inf]])),
            grid,
        )
        self.assertEqual(result.value_at((0, 0)), numpy.inf)
        result = max_pool(
            _store(block("A", (0, 0), 1, 1, [[numpy.nan, -numpy.inf], [-numpy.inf, -numpy.inf]])),
            grid,
        )
        self.assertEqual(result.value_at((0, 0)), -numpy.inf)

    def test_status_distinguishes_uncovered_and_empty(self):
        grid = WindowGrid((2, 2), (2, 2), (1, 1), (1, 1), (0, 0, 0, 0))
        covered = max_pool(_store(block("A", (0, 0), 1, 1, [[numpy.nan] * 2] * 2)), grid)
        self.assertEqual(covered.status_at((0, 0)), WindowStatus.EMPTY)
        nothing = max_pool(_store(block("A", (0, 0), 1, 1, [[1.0]])), grid)
        self.assertEqual(nothing.status_at((0, 0)), WindowStatus.VALID)
        far = max_pool(_store(block("A", (9, 9), 1, 1, [[1.0]])), grid)
        self.assertEqual(far.status_at((0, 0)), WindowStatus.UNCOVERED)
        self.assertTrue(numpy.isnan(nothing.value_at((9, 9)) if False else far.value_at((0, 0))))

    def test_empty_by_coverage_gap_inside_block(self):
        grid = WindowGrid((2, 2), (2, 2), (1, 1), (1, 1), (0, 0, 0, 0))
        result = max_pool(
            _store(
                block(
                    "A",
                    (0, 0),
                    1,
                    1,
                    [[1.0, 1.0], [1.0, 1.0]],
                    [[False, False], [False, False]],
                )
            ),
            grid,
        )
        self.assertEqual(result.status_at((0, 0)), WindowStatus.UNCOVERED)

    def test_incremental_refresh_matches_full(self):
        coverage = numpy.array(
            [[True, True, True, False], [True, True, True, True],
             [True, True, True, True], [True, False, False, False]]
        )
        right = numpy.array(
            [[1, 3, 8, 0], [2, 3, 0, 0], [4, 6, 7, 0], [5, 2, 0, 0]], dtype=float
        )
        replacement = numpy.array(
            [[1, 2, 0, 0], [2, 1, 0, 0], [4, 1, 2, 0], [5, 1, 0, 0]], dtype=float
        )
        left = numpy.array(
            [[0, 1, 1, 3], [0, 2, 3, 3], [0, 4, 6, 6], [0, 5, 1, 2]], dtype=float
        )
        grid = sample_grid()
        session = PoolSession(grid)
        session.submit(block("R", (0, 2), 1, 4, right, coverage))
        session.submit(block("L", (0, 0), 1, 3, left))
        session.build()
        change = session.submit(block("R", (0, 2), 2, 4, replacement, coverage))
        self.assertIsNotNone(change)
        self.assertLess(len(change.recomputed), 16)
        self.assertGreater(len(change.displaced), 0)

        full = PoolSession(grid)
        full.submit(block("L", (0, 0), 1, 3, left))
        full.submit(block("R", (0, 2), 2, 4, replacement, coverage))
        reference = full.build()
        numpy.testing.assert_array_equal(session.result.output, reference.output)
        numpy.testing.assert_array_equal(session.result.status, reference.status)

    def test_repeat_same_version_does_not_change_state(self):
        grid = sample_grid()
        session = PoolSession(grid)
        session.submit(block("L", (0, 0), 1, 3, [[1.0] * 4] * 4))
        session.build()
        before = session.result.output.copy()
        self.assertIsNone(session.submit(block("L", (0, 0), 1, 3, [[1.0] * 4] * 4)))
        numpy.testing.assert_array_equal(session.result.output, before)

    def test_backward_routes_to_old_winner_after_correction(self):
        grid = sample_grid()
        session = PoolSession(grid, history_limit=2)
        session.submit(block("R", (0, 2), 1, 4, _right(), _coverage()))
        session.submit(block("L", (0, 0), 1, 3, _left()))
        old = session.build()
        session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        cotangent = numpy.ones(old.output_shape)
        report = backward(old, cotangent, session.store)
        self.assertTrue(report.ok)
        self.assertEqual(report.applied_count, 15)
        # 梯度仍然落在旧池化快照的获胜位置；多个窗口共用同一位置时累加。
        expected = numpy.zeros(old.grid.logical_shape)
        for source in old.winners.values():
            expected[source.logical] += 1.0
        numpy.testing.assert_array_equal(report.gradient, expected)

    def test_missing_old_reference_rejects_only_that_backward(self):
        grid = sample_grid()
        session = PoolSession(grid, history_limit=0)
        session.submit(block("R", (0, 2), 1, 4, _right(), _coverage()))
        session.submit(block("L", (0, 0), 1, 3, _left()))
        old = session.build()
        session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        report = backward(old, numpy.ones(old.output_shape), session.store)
        self.assertEqual(report.rejected_count, 11)
        self.assertEqual(report.applied_count, 4)
        self.assertEqual(
            {window for window, _ in report.rejected},
            {w for w, s in old.winners.items() if s.block == "R"},
        )
        with self.assertRaises(MissingReferenceError):
            backward(old, numpy.ones(old.output_shape), session.store, strict=True)

    def test_backward_shape_checked(self):
        grid = sample_grid()
        result = max_pool(_store(block("A", (0, 0), 1, 1, numpy.ones((4, 6)))), grid)
        store = _store(block("A", (0, 0), 1, 1, numpy.ones((4, 6))))
        with self.assertRaises(ValueError):
            backward(result, numpy.ones((3, 3)), store)


def _store(*blocks):
    from overlap_pool import BlockStore

    store = BlockStore()
    for item in blocks:
        store.submit(item)
    return store


def _left():
    return numpy.array(
        [[0, 1, 1, 3], [0, 2, 3, 3], [0, 4, 6, 6], [0, 5, 1, 2]], dtype=float
    )


def _right():
    return numpy.array(
        [[1, 3, 8, 0], [2, 3, 0, 0], [4, 6, 7, 0], [5, 2, 0, 0]], dtype=float
    )


def _replacement():
    return numpy.array(
        [[1, 2, 0, 0], [2, 1, 0, 0], [4, 1, 2, 0], [5, 1, 0, 0]], dtype=float
    )


def _coverage():
    return numpy.array(
        [[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=bool
    )


if __name__ == "__main__":
    unittest.main()
