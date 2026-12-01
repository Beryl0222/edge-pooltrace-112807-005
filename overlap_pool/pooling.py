"""最大池化：组合窗口、步长、膨胀、显式填充与稳定并列裁决。

* 虚拟填充位置只占位，不参选；窗口的 ``UNCOVERED`` / ``EMPTY`` / ``VALID``
  三种状态互相独立。
* 数值按最大池化选取；并列按全图逻辑坐标 (y, x) 字典序，较小者获胜。
* NaN 是产生方的缺值编码，不构成有效观测；±inf 仍是正常数值。
* 结果快照会记录每个窗口的获胜来源（块名、版本、局部坐标），供训练端
  针对旧池化引用的反传使用；来源解析失败时只拒绝对应窗口的反传。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Iterator, Mapping

import numpy

from .blocks import Block, BlockStore, Source
from .geometry import WindowGrid, WindowId


class WindowStatus(IntEnum):
    """窗口状态。数值在数组里保存，避免逐窗口对象开销。"""

    UNCOVERED = 0  # 窗口尚未覆盖：没有任何块提供有效覆盖位
    EMPTY = 1  # 已覆盖，但没有一个有效观测（全为 NaN）
    VALID = 2  # 至少一个有效观测

    @property
    def name_cn(self) -> str:
        return {
            WindowStatus.UNCOVERED: "尚未覆盖",
            WindowStatus.EMPTY: "覆盖后无有效像素",
            WindowStatus.VALID: "有效",
        }[self]


STATUS_NAMES = numpy.asarray(
    [status.name_cn for status in WindowStatus], dtype=object
)


@dataclass(frozen=True)
class WindowOutcome:
    """一个窗口的池化结果。``value`` 在非 VALID 时为 NaN。"""

    status: WindowStatus
    value: float
    source: Source | None = None

    @property
    def valid(self) -> bool:
        return self.status is WindowStatus.VALID

    @property
    def logical(self) -> tuple[int, int] | None:
        return None if self.source is None else self.source.logical

    @property
    def has_pixel(self) -> bool:
        return self.source is not None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WindowOutcome):
            return NotImplemented
        if self.status is not other.status:
            return False
        if self.status is not WindowStatus.VALID:
            return True
        if self.source is None or other.source is None:
            return self.source is other.source
        return (
            _same_number(self.value, other.value)
            and self.source.identity == other.source.identity
            and self.source.logical == other.source.logical
        )


def _same_number(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b


@dataclass(frozen=True)
class PoolResult:
    """一次池化的不可变快照。"""

    grid: WindowGrid
    output: numpy.ndarray
    status: numpy.ndarray
    winners: Mapping[WindowId, Source]

    def __post_init__(self) -> None:
        output = numpy.array(self.output, dtype=numpy.float64, copy=True)
        status = numpy.array(self.status, dtype=numpy.int8, copy=True)
        if output.shape != self.grid.output_shape:
            raise ValueError("输出维度与窗口网格不符")
        output.setflags(write=False)
        status.setflags(write=False)
        object.__setattr__(self, "output", output)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "winners", dict(self.winners))

    @property
    def output_shape(self) -> tuple[int, int]:
        return self.grid.output_shape

    def __getitem__(self, window: WindowId) -> WindowOutcome:
        row, column = window
        code = int(self.status[row, column])
        source = self.winners.get(window)
        return WindowOutcome(WindowStatus(code), float(self.output[row, column]), source)

    def status_at(self, window: WindowId) -> WindowStatus:
        return WindowStatus(int(self.status[window[0], window[1]]))

    def value_at(self, window: WindowId) -> float:
        return float(self.output[window[0], window[1]])

    def winner_at(self, window: WindowId) -> Source | None:
        return self.winners.get(window)

    def indices(self) -> Iterator[WindowId]:
        return self.grid.indices()

    def counts(self) -> dict[str, int]:
        counts = {status.name: 0 for status in WindowStatus}
        for code in self.status.ravel():
            counts[WindowStatus(int(code)).name] += 1
        return counts


@dataclass(frozen=True)
class WindowChange:
    """块更正只影响部分窗口；这里记录单个窗口前后的差异。"""

    window: WindowId
    before: WindowOutcome
    after: WindowOutcome

    @property
    def displaced(self) -> bool:
        """获胜逻辑位置是否改变。"""
        return self.before.logical != self.after.logical

    @property
    def source_changed(self) -> bool:
        before = None if self.before.source is None else self.before.source.identity
        after = None if self.after.source is None else self.after.source.identity
        return before != after

    @property
    def changed(self) -> bool:
        return self.before != self.after

    @property
    def value_changed(self) -> bool:
        return not _same_number(self.before.value, self.after.value)


@dataclass(frozen=True)
class PoolChange:
    """增量重算报告。"""

    recomputed: tuple[WindowId, ...]
    changes: tuple[WindowChange, ...]

    @property
    def moved(self) -> tuple[WindowChange, ...]:
        return tuple(change for change in self.changes if change.changed)

    @property
    def displaced(self) -> tuple[WindowChange, ...]:
        return tuple(change for change in self.changes if change.displaced)

    @property
    def moved_pixels(self) -> tuple[tuple[int, int], ...]:
        """获胜位置发生变化所涉及的全部逻辑坐标（旧位置和新位置）。"""
        pixels: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for change in self.moved:
            for position in (change.before.logical, change.after.logical):
                if position is not None and position not in seen:
                    seen.add(position)
                    pixels.append(position)
        return tuple(pixels)

    def changed_windows(self) -> tuple[WindowId, ...]:
        return tuple(change.window for change in self.changes)

    def __bool__(self) -> bool:
        return bool(self.changes)


class MissingReferenceError(LookupError):
    """旧池化引用的来源已不在工作区。"""

    def __init__(self, rejected: Iterable[tuple[WindowId, Source]]):
        self.rejected = tuple(rejected)
        windows = ", ".join(f"{window}" for window, _ in self.rejected)
        super().__init__(f"旧获胜引用缺失，拒绝这些窗口的反传: {windows}")


@dataclass(frozen=True)
class BackwardReport:
    """反传报告。梯度形状为逻辑特征图，只累加到旧获胜者位置。"""

    gradient: numpy.ndarray
    applied: tuple[WindowId, ...]
    rejected: tuple[tuple[WindowId, Source], ...]

    @property
    def ok(self) -> bool:
        return not self.rejected

    @property
    def applied_count(self) -> int:
        return len(self.applied)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)


def _better(value: float, y: int, x: int, best: tuple[float, int, int] | None) -> bool:
    """全图稳定并列：数值大者优先，同值取 (y, x) 字典序较小者。"""
    if best is None:
        return True
    best_value, best_y, best_x = best
    if value != best_value:
        return value > best_value
    return (y, x) < (best_y, best_x)


class PoolSession:
    """累计块提交并增量刷新池化状态。

    工作区只保留 ``pooler`` 的窗口状态和每个逻辑位置当前所属的窗口集合；
    块更正时只重算与更正矩形相交的窗口，撤销或重复提交都不会触发整图重做。
    """

    __slots__ = ("store", "pooler", "result", "_owners", "_initialized")

    def __init__(self, grid: WindowGrid, *, history_limit: int | None = None):
        self.store = BlockStore(history_limit=history_limit)
        self.pooler = Pooler(grid)
        self.result: PoolResult | None = None
        self._owners: dict[tuple[int, int], tuple[WindowId, ...]] = {}
        self._initialized = False

    @property
    def grid(self) -> WindowGrid:
        return self.pooler.grid

    def _owners_of(self, y: int, x: int) -> tuple[WindowId, ...]:
        windows = self._owners.get((y, x))
        if windows is None:
            windows = self.grid.windows_covering(y, x)
            if windows:
                self._owners[(y, x)] = windows
        return windows

    def submit(self, block: Block, *, recompute: bool = True) -> PoolChange | None:
        """提交一个块并刷新受影响的窗口。

        返回增量报告；同版本重复读取返回 ``None``（不增加任何贡献）。
        """
        outcome = self.store.submit(block)
        if not outcome.changed:
            return None
        if not self._initialized or not recompute:
            return None
        assert self.result is not None
        return self._refresh_rects(outcome.rects)

    def _refresh_rects(
        self, rects: Iterable[tuple[int, int, int, int]]
    ) -> PoolChange:
        windows: list[WindowId] = []
        seen: set[WindowId] = set()
        for top, left, bottom, right in rects:
            if top > bottom or left > right:
                continue
            for window in self.grid.windows_intersecting_rect(top, left, bottom, right):
                if window not in seen:
                    seen.add(window)
                    windows.append(window)
        changes: list[WindowChange] = []
        for window in windows:
            before = self.pooler.outcome(window)
            after = self.pooler.compute(self.store, window)
            if before != after:
                changes.append(WindowChange(window, before, after))
            self.pooler.set(window, after)
        self.result = self.pooler.snapshot()
        return PoolChange(tuple(windows), tuple(changes))

    def build(self) -> PoolResult:
        """全量计算（用于会话开始或工作区重新装载）。"""
        self.result = self.pooler.pool(self.store)
        self._initialized = True
        return self.result

    def refresh(self, rects: Iterable[tuple[int, int, int, int]]) -> PoolChange:
        """按给定逻辑矩形手工触发增量刷新。"""
        if not self._initialized or self.result is None:
            raise RuntimeError("尚未建立池化快照")
        return self._refresh_rects(tuple(rects))

    def windows_of(self, y: int, x: int) -> tuple[WindowId, ...]:
        return self._owners_of(y, x)

    def tool_blocks(self) -> tuple[Block, ...]:
        return self.store.entries()


class Pooler:
    """持有一份可增量更新的最大池化状态。

    ``pool`` 或 ``build`` 之后，``compute`` / ``set`` 可用于局部重算，避免
    撤销或块更正时重读整图。``snapshot`` 返回不可变快照供定位侧和训练端
    同时引用。
    """

    def __init__(self, grid: WindowGrid):
        self.grid = grid
        self._outcomes: dict[WindowId, WindowOutcome] = {}
        self._output = numpy.full(grid.output_shape, numpy.nan, dtype=numpy.float64)
        self._status = numpy.full(
            grid.output_shape, int(WindowStatus.UNCOVERED), dtype=numpy.int8
        )
        self._computed = False

    # ------------------------------------------------------------------ 计算
    def compute(self, store: BlockStore, window: WindowId) -> WindowOutcome:
        """计算单个窗口，不写回内部状态。"""
        grid = self.grid
        best: tuple[float, int, int] | None = None
        best_source: Source | None = None
        covered = False
        for y, x in grid.taps(window):
            if not grid.in_image(y, x):
                # 虚拟填充只占位，不参选。
                continue
            source = store.owner(y, x)
            if source is None:
                continue
            covered = True
            value = store.source_value(source)
            if value is None or math.isnan(value):
                # NaN 是缺值编码，不是有效观测。
                continue
            if _better(value, y, x, best):
                best = (value, y, x)
                best_source = source
        if best is not None:
            return WindowOutcome(WindowStatus.VALID, best[0], best_source)
        if covered:
            return WindowOutcome(WindowStatus.EMPTY, math.nan, None)
        return WindowOutcome(WindowStatus.UNCOVERED, math.nan, None)

    def set(self, window: WindowId, outcome: WindowOutcome) -> None:
        self._outcomes[window] = outcome
        row, column = window
        self._output[row, column] = outcome.value
        self._status[row, column] = int(outcome.status)

    def pool(self, store: BlockStore) -> PoolResult:
        """全量重算并返回快照。"""
        self._outcomes.clear()
        for window in self.grid.indices():
            self.set(window, self.compute(store, window))
        self._computed = True
        return self.snapshot()

    def snapshot(self) -> PoolResult:
        if not self._computed:
            raise RuntimeError("尚未执行池化")
        return PoolResult(
            grid=self.grid,
            output=self._output,
            status=self._status,
            winners={
                window: outcome.source
                for window, outcome in self._outcomes.items()
                if outcome.source is not None
            },
        )

    def outcome(self, window: WindowId) -> WindowOutcome:
        if not self._computed:
            raise RuntimeError("尚未执行池化")
        return self._outcomes[window]

    def refresh(
        self, store: BlockStore, rects: Iterable[tuple[int, int, int, int]]
    ) -> PoolChange:
        """重算与矩形相交的窗口，返回变化报告。"""
        if not self._computed:
            raise RuntimeError("尚未执行池化")
        windows: list[WindowId] = []
        seen: set[WindowId] = set()
        for top, left, bottom, right in rects:
            if top > bottom or left > right:
                continue
            for window in self.grid.windows_intersecting_rect(top, left, bottom, right):
                if window not in seen:
                    seen.add(window)
                    windows.append(window)
        changes: list[WindowChange] = []
        for window in windows:
            before = self._outcomes[window]
            after = self.compute(store, window)
            if before != after:
                changes.append(WindowChange(window, before, after))
            self.set(window, after)
        return PoolChange(tuple(windows), tuple(changes))


def max_pool(store: BlockStore, grid: WindowGrid) -> PoolResult:
    """一次性的全量最大池化。"""
    return Pooler(grid).pool(store)


def backward(
    result: PoolResult,
    cotangent: numpy.ndarray,
    store: BlockStore,
    *,
    strict: bool = False,
) -> BackwardReport:
    """把池化输出的余切向量送回该快照记录的旧获胜者。

    ``result`` 应是训练时使用的那份快照，其获胜来源不会被后续块更正改写，
    因此块所有者更正后，梯度仍会送给旧的获胜者。每个窗口独立解析旧来源；
    某个来源已不在工作区（例如被有限工作区逐出）时只拒绝该窗口的反传，
    其余窗口照常进行。``strict`` 为真时把拒绝项作为异常抛出。
    """
    cotangent = numpy.asarray(cotangent, dtype=numpy.float64)
    if cotangent.shape != result.output_shape:
        raise ValueError(
            f"余切形状 {cotangent.shape} 与池化输出 {result.output_shape} 不符"
        )
    height, width = result.grid.logical_shape
    gradient = numpy.zeros((height, width), dtype=numpy.float64)
    applied: list[WindowId] = []
    rejected: list[tuple[WindowId, Source]] = []
    for window in result.indices():
        source = result.winners.get(window)
        if source is None:
            continue
        block = store.resolve_source(source)
        if block is None:
            rejected.append((window, source))
            continue
        local_y, local_x = source.local
        height_b, width_b = block.shape
        if not (0 <= local_y < height_b and 0 <= local_x < width_b):
            rejected.append((window, source))
            continue
        y, x = source.logical
        if not (0 <= y < height and 0 <= x < width):
            rejected.append((window, source))
            continue
        gradient[y, x] += cotangent[window]
        applied.append(window)
    if strict and rejected:
        raise MissingReferenceError(rejected)
    return BackwardReport(gradient, tuple(applied), tuple(rejected))
