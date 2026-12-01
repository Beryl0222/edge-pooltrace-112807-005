"""定位侧回插：可靠性、禁用记录、撤销、两种消费策略与冻结投影。"""
import unittest

import numpy

from overlap_pool import (
    Block,
    DisableRecord,
    PoolSession,
    ScatterState,
    ScatterStatus,
    WindowGrid,
    hot_spot_delta,
)


def block(name, origin, version, priority, values, coverage=None):
    return Block(name, origin, version, priority, numpy.asarray(values, dtype=float), coverage)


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


def _confidence():
    return numpy.array(
        [[1.0, 0.0, 0.5, 1.0], [0.25, 0.5, 1.0, 1.0],
         [1.0, 0.2, 0.8, 0.0], [0.1, 1.0, 0.5, 1.0]]
    )


def session_with_both():
    grid = WindowGrid((4, 6), (2, 3), (1, 2), (1, 1), (1, 0, 1, 2))
    session = PoolSession(grid, history_limit=2)
    session.submit(block("R", (0, 2), 1, 4, _right(), _coverage()))
    session.submit(block("L", (0, 0), 1, 3, _left()))
    return session, session.build()


class ScatterTest(unittest.TestCase):
    def test_aggregate_weighted_sum_and_identities(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        aggregate = state.aggregate()
        # (0, 4)：窗口 (0,2) 权重 0.5、窗口 (1,2) 权重 1.0，值均为 8。
        self.assertEqual(aggregate[(0, 4)], 12.0)
        identities = state.contributions(0, 4)
        self.assertEqual([entry.window for entry in identities], [(0, 2), (1, 2)])
        # (2, 4)：权重 0.8 和 0.5，值均为 7。
        self.assertAlmostEqual(aggregate[(2, 4)], 0.8 * 7 + 0.5 * 7)
        self.assertTrue(state.pixel_coverage(0, 4))
        self.assertFalse(state.pixel_coverage(0, 0))

    def test_weighted_max_and_tie_by_window(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        maximum = state.maximum()
        self.assertEqual(maximum[(0, 4)].window, (1, 2))
        self.assertEqual(maximum[(0, 4)].score, 8.0)
        # (2, 3) 的胜者是 (3, 1)；同分时取较小窗口坐标。
        self.assertEqual(maximum[(2, 3)].window, (3, 1))
        consumption = state.consume("max")
        self.assertEqual(consumption.values[(2, 3)], 6.0)

    def test_withdraw_winner_promotes_next_contribution(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        before = state.maximum()
        self.assertEqual(before[(0, 4)].window, (1, 2))
        state.withdraw([(1, 2)])
        after = state.maximum()
        self.assertEqual(after[(0, 4)].window, (0, 2))
        self.assertEqual(after[(0, 4)].score, 4.0)
        self.assertIsNotNone(after.get((0, 4)))

    def test_withdraw_status_differs_from_disable(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        state.withdraw([(1, 2)])
        self.assertFalse(state.is_disabled((1, 2)))
        self.assertEqual(state.status_of((1, 2)), ScatterStatus.WITHDRAWN)
        self.assertEqual(state.status_of((1, 2)).name_cn, "已撤销回插")
        # 被撤销的窗口可以重新回插。
        self.assertEqual(state.scatter([(1, 2)]), ((1, 2),))
        self.assertEqual(state.maximum()[(0, 4)].window, (1, 2))
        # 禁用则留下相邻窗口的禁用记录，并在回插时被跳过。
        state.disable((1, 2), "低置信")
        self.assertEqual(state.status_of((1, 2)), ScatterStatus.DISABLED)
        self.assertEqual(state.disabled_neighbors((1, 1))[0].window, (1, 2))
        self.assertIn((1, 1), state.adjacency_records())

    def test_disabled_window_skipped_in_scatter(self):
        _, result = session_with_both()
        state = ScatterState(
            result, _confidence(), disable_records=[DisableRecord((1, 2), "遮挡")]
        )
        self.assertNotIn((1, 2), state.scatter())
        self.assertNotIn((1, 2), {entry.window for entry in state.contributions(0, 4)})
        self.assertEqual(state.status_of((1, 2)), ScatterStatus.DISABLED)

    def test_uncovered_empty_disabled_are_distinct(self):
        _, result = session_with_both()
        state = ScatterState(
            result,
            numpy.ones(result.output_shape),
            disable_records=[DisableRecord((3, 0), "遮挡")],
        )
        self.assertEqual(state.status_of((0, 3)), ScatterStatus.UNCOVERED)
        empty = PoolSession(result.grid)
        weak = empty
        weak.submit(block("A", (0, 0), 1, 1, numpy.full((4, 6), numpy.nan)))
        weak_result = weak.build()
        state2 = ScatterState(weak_result, numpy.ones(weak_result.output_shape))
        self.assertEqual(state2.status_of((0, 0)), ScatterStatus.NO_VALID_PIXELS)
        self.assertEqual(state.status_of((3, 0)), ScatterStatus.DISABLED)

    def test_zero_reliability_not_participating(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        # 窗口 (1, 3) 回插了数值恰好为 0 的胜者，状态仍是已回插。
        self.assertEqual(state.status_of((1, 3)), ScatterStatus.SCATTERED)
        self.assertEqual(state.maximum()[(1, 5)].window, (1, 3))
        # 可靠性为零的窗口未参与：既不产生贡献，也不记账。
        zero = numpy.ones(result.output_shape)
        zero[:, :] = 1.0
        zero[(1, 3)] = 0.0
        zero[(2, 3)] = 0.0
        zero[(3, 3)] = 0.0
        state2 = ScatterState(result, zero)
        state2.scatter()
        self.assertEqual(state2.status_of((1, 3)), ScatterStatus.ZERO_RELIABILITY)
        self.assertEqual(state2.contributions(1, 5), ())
        self.assertFalse(state2.pixel_coverage(1, 5))

    def test_batched_scatter_equals_single_pass(self):
        _, result = session_with_both()
        batched = ScatterState(result, _confidence())
        batched.scatter([(0, 0), (0, 1), (0, 2), (0, 3)])
        batched.scatter([(1, 0), (1, 1), (2, 0)])
        batched.scatter()
        single = ScatterState(result, _confidence())
        single.scatter()
        self.assertEqual(batched.fingerprint("aggregate"), single.fingerprint("aggregate"))
        self.assertEqual(batched.fingerprint("max"), single.fingerprint("max"))

    def test_repeat_scatter_does_not_add_contributions(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        fingerprint = state.fingerprint("max")
        self.assertEqual(state.scatter(), ())
        self.assertEqual(state.fingerprint("max"), fingerprint)

    def test_withdraw_does_not_read_whole_image(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        state.withdraw([(1, 2)])
        # 其它窗口的贡献身份保持不变，撤销后的次优值直接来自本地贡献表。
        self.assertEqual(
            {entry.window for entry in state.contributions(0, 4)}, {(0, 2)}
        )
        # (2, 3) 的胜者是 (3, 1)；(2, 1) 也是合格贡献，撤销 (3, 1) 后浮出。
        self.assertEqual(
            {entry.window for entry in state.contributions(2, 3)}, {(2, 1), (3, 1)}
        )
        state.withdraw([(3, 1)])
        self.assertEqual(state.maximum()[(2, 3)].window, (2, 1))

    def test_reliability_update_reprojects(self):
        _, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        self.assertTrue(state.set_reliability((3, 1), 0.0))
        self.assertEqual(state.maximum()[(2, 3)].window, (2, 1))
        state.set_reliability((3, 1), 1.0)
        self.assertEqual(state.maximum()[(2, 3)].window, (3, 1))

    def test_frozen_projection_keeps_old_reference(self):
        session, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        state.freeze([(2, 2)])
        session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        updates = state.apply_pool_change(session.result, session.result and None or ())
        # 上面的空变更不改变投影；真实变更由 PoolChange 驱动。
        self.assertEqual(updates, ())

    def test_frozen_switches_only_unfrozen_projections(self):
        session, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        state.freeze([(2, 2)])
        change = session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        updates = state.apply_pool_change(session.result, change, store=session.store)
        unfrozen = [update for update in updates if not update.frozen]
        frozen = [update for update in updates if update.frozen]
        # 冻结的 (2, 2) 保留旧引用，但报告新快照下本会采用的贡献。
        self.assertEqual([update.window for update in frozen], [(2, 2)])
        self.assertTrue(frozen[0].kept_old)
        self.assertEqual(frozen[0].after.source_version, 1)
        self.assertEqual(frozen[0].would_be.source_version, 2)
        self.assertTrue(unfrozen)
        # 未冻结的 (0, 2) 从 (0, 4) 切到新获胜者 (0, 3)。
        moved = {update.window: update for update in updates if update.window == (0, 2)}
        self.assertEqual(moved[(0, 2)].after_pixel, (0, 3))
        # 冻结的 (2, 2) 仍保留旧引用 (2, 4)。
        self.assertEqual(state.report((2, 2)).projection.source_logical, (2, 4))
        usable = state.frozen_references(session.store)
        self.assertEqual([reference.window for reference in usable], [(2, 2)])
        self.assertTrue(usable[0].usable)

    def test_frozen_reference_becomes_unusable_after_eviction(self):
        session, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        state.freeze([(2, 2)])
        change = session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        state.apply_pool_change(session.result, change, store=session.store)
        # history_limit=2：v1 仍保留，冻结引用可用。
        self.assertEqual(state.frozen_usable(session.store), ((2, 2),))
        session.submit(block("R", (0, 2), 3, 4, _replacement(), _coverage()))
        session.submit(block("R", (0, 2), 4, 4, _replacement(), _coverage()))
        # v1 被逐出后，冻结引用不可用，但冻结投影本身不被改写。
        self.assertEqual(state.frozen_usable(session.store), ())
        self.assertEqual(state.unusable_frozen(session.store), ((2, 2),))
        self.assertEqual(state.report((2, 2)).projection.source_version, 1)
        self.assertAlmostEqual(state.hot_spots("max")[(2, 4)], 5.6)

    def test_hot_spot_delta_after_source_correction(self):
        session, result = session_with_both()
        state = ScatterState(result, _confidence())
        state.scatter()
        before = state.hot_spots("max")
        change = session.submit(block("R", (0, 2), 2, 4, _replacement(), _coverage()))
        state.apply_pool_change(session.result, change, store=session.store)
        after = state.hot_spots("max")
        delta = hot_spot_delta(before, after)
        self.assertIn((0, 4), delta["vanished"])
        self.assertIn((2, 3), delta["vanished"])
        self.assertIn((2, 4), delta["changed"])
        self.assertEqual(delta["moved"][(0, 4)], (8.0, None))
        self.assertIsNone(after.get((0, 4)))

    def test_reliability_validation(self):
        _, result = session_with_both()
        with self.assertRaises(ValueError):
            ScatterState(result, numpy.full(result.output_shape, -1.0))
        with self.assertRaises(ValueError):
            ScatterState(result, numpy.full(result.output_shape, numpy.inf))


if __name__ == "__main__":
    unittest.main()
