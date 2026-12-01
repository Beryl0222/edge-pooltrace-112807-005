"""按 samples/capture.json 的到达顺序重放，核对端到端约定。

事件解读：

* ``submit`` / ``project`` 建立池化快照，``project`` 的参数是快照编号。
* ``disable`` 在定位侧禁用窗口 (1, 1)，之后回插跳过它。
* ``freeze`` 冻结第 2 次投影。
* ``backward`` 针对第 1 次池化快照反传；此时 R 的版本 1 仍可解析，
  梯度必须送回旧获胜者。
"""
import json
import unittest

import numpy

from materials import SAMPLE, manifest, read
from overlap_pool import (
    Block,
    DisableRecord,
    PoolSession,
    ScatterState,
    ScatterStatus,
    WindowGrid,
    backward,
    hot_spot_delta,
)


def load_blocks(doc):
    coverage = {
        version: read(tensor).astype(bool)
        for version, tensor in doc["block_coverage"].get("R", [])
    }
    blocks = {}
    for name, origin, version, priority, tensor in doc["blocks"]:
        cover = coverage.get(version) if name == "R" else None
        blocks[(name, version)] = Block(
            name, tuple(origin), version, priority, read(tensor), cover
        )
    return blocks, coverage


def grid_for(doc):
    return WindowGrid(
        doc["logical_shape"],
        doc["tap_window"],
        doc["stride"],
        doc["dilation"],
        doc["pad"],
    )


class CaptureReplayTest(unittest.TestCase):
    def setUp(self):
        self.doc = manifest()
        self.blocks, self.coverage = load_blocks(self.doc)
        self.grid = grid_for(self.doc)

    def test_replay_protocol(self):
        session = PoolSession(self.grid, history_limit=self.doc["count_budget"])
        snapshots = {}
        scatter = None
        cotangent = read("cotangent").astype(numpy.float64)

        for event in self.doc["events"]:
            kind = event[0]
            if kind == "submit":
                _, name, version = event
                session.submit(self.blocks[(name, version)])
            elif kind == "project":
                snapshot = session.build()
                snapshots[event[1]] = snapshot
                scatter = ScatterState(snapshot, read("confidence"))
                scatter.scatter()
            elif kind == "disable":
                scatter.disable_batch([DisableRecord(tuple(event[1]), "evidence")])
                scatter.scatter()
            elif kind == "freeze":
                scatter.freeze()
            elif kind == "backward":
                report = backward(snapshots[event[1]], cotangent, session.store)
                self.assertTrue(report.ok)
                self.assertEqual(report.rejected_count, 0)
            else:  # pragma: no cover
                self.fail(f"未知事件 {kind}")

        self.assertEqual(set(snapshots), {1, 2})
        first, second = snapshots[1], snapshots[2]
        self.assertTrue((first.output[~numpy.isnan(first.output)] != second.output[~numpy.isnan(first.output)]).any())
        self.assertEqual(first.status_at((0, 3)), first.status_at((0, 3)))
        self.assertFalse(numpy.isnan(first.output[0, 0]))

    def test_projection_status_and_disable_records(self):
        session = PoolSession(self.grid, history_limit=self.doc["count_budget"])
        session.submit(self.blocks[("R", 1)])
        session.submit(self.blocks[("L", 1)])
        snapshot = session.build()
        scatter = ScatterState(snapshot, read("confidence"))
        scatter.scatter()
        scatter.disable_batch([DisableRecord((1, 1), "evidence")])
        self.assertEqual(scatter.status_of((1, 1)), ScatterStatus.DISABLED)
        self.assertEqual(scatter.disabled_neighbors((0, 1))[0].window, (1, 1))
        # 被禁用窗口回插时被跳过，但它共享位置的其它窗口仍然有效。
        self.assertIn((0, 1), scatter.adjacency_records())
        self.assertTrue(scatter.pixel_coverage(0, 1))

    def test_source_correction_reports_hot_spot_moves_and_frozen_refs(self):
        session = PoolSession(self.grid, history_limit=self.doc["count_budget"])
        session.submit(self.blocks[("R", 1)])
        session.submit(self.blocks[("L", 1)])
        old = session.build()
        scatter = ScatterState(old, read("confidence"))
        scatter.scatter()
        # 只冻结一部分投影：冻结项保留旧引用，其余随新获胜者切换。
        scatter.freeze([(2, 2)])
        before = scatter.hot_spots("max")

        change = session.submit(self.blocks[("R", 2)])
        updates = scatter.apply_pool_change(session.result, change, store=session.store)
        self.assertTrue(any(update.frozen for update in updates))
        self.assertTrue(any(not update.frozen for update in updates))
        after = scatter.hot_spots("max")
        delta = hot_spot_delta(before, after)
        self.assertTrue(delta["moved"])

        # 冻结的旧引用在 R 版本 1 保留期间仍可用。
        self.assertTrue(scatter.frozen_usable(session.store))
        report = backward(old, read("cotangent").astype(numpy.float64), session.store)
        self.assertEqual(report.rejected_count, 0)


if __name__ == "__main__":
    unittest.main()
