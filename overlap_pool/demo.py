"""按采集样本演示检测头 → 定位头的完整算子链。"""
from __future__ import annotations

from materials import manifest, read

from overlap_pool import (
    Block,
    DisableRecord,
    PoolSession,
    ScatterState,
    WindowGrid,
    backward,
    hot_spot_delta,
)


def load(events):
    coverage = {
        version: read(tensor).astype(bool)
        for version, tensor in events["block_coverage"].get("R", [])
    }
    blocks = {}
    for name, origin, version, priority, tensor in events["blocks"]:
        blocks[(name, version)] = Block(
            name,
            tuple(origin),
            version,
            priority,
            read(tensor),
            coverage.get(version) if name == "R" else None,
        )
    return blocks


def main():
    events = manifest()
    grid = WindowGrid(
        events["logical_shape"],
        events["tap_window"],
        events["stride"],
        events["dilation"],
        events["pad"],
    )
    blocks = load(events)
    session = PoolSession(grid, history_limit=events["count_budget"])
    session.submit(blocks[("R", 1)])
    session.submit(blocks[("L", 1)])
    old = session.build()
    print("池化输出")
    print(old.output)

    scatter = ScatterState(old, read("confidence"))
    scatter.scatter()
    scatter.disable_batch([DisableRecord((1, 1), "evidence")])
    print("聚合", scatter.aggregate())
    print("加权最大", {pixel: entry.score for pixel, entry in scatter.maximum().items()})

    change = session.submit(blocks[("R", 2)])
    print("增量重算窗口", len(change.recomputed), "位移", len(change.displaced))
    before = scatter.hot_spots("max")
    scatter.apply_pool_change(session.result, change, store=session.store)
    print("热区位移", hot_spot_delta(before, scatter.hot_spots("max"))["moved"])

    report = backward(old, read("cotangent"), session.store)
    print("反传", report.applied_count, "拒绝", report.rejected_count)


if __name__ == "__main__":
    main()
