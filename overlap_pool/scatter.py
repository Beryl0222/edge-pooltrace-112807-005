"""定位侧解池化：按窗口可靠性回插到逻辑特征位置。

两种消费策略互不替代：

* ``aggregate``：按可靠性加权求和，保留有效覆盖与贡献身份（每个逻辑位置
  实际贡献了哪些窗口）。
* ``max``：按“可靠性 × 池化值”取最大，同分按较小窗口坐标；保留获胜贡献
  身份。撤销某个获胜窗口后，合格的次优贡献会浮出，不会留下假空洞。

覆盖位为 0 的位置表示没有实际覆盖，不会遮盖有覆盖位的 L。可靠性为 0 的
窗口未参与回插，这与“赢得一个数值恰好为零的窗口”不同：前者连贡献身份都
不记录，后者照常记录并可能成为最大者。

回插按批次进行；撤销部分窗口时只从这些窗口写入过的逻辑位置移除贡献，不会
重读整图。定位投影可冻结：块来源更正后，未冻结的投影同步切换到新获胜者，
冻结的投影保留旧引用，并可查询旧引用是否仍可解析。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Mapping

import numpy

from .blocks import BlockStore
from .geometry import WindowGrid, WindowId
from .pooling import PoolResult, WindowStatus


class ScatterStatus(IntEnum):
    """窗口在定位回插视角下的状态。

    调用方据此区分“窗口尚未覆盖”、“覆盖后无有效像素”和“回插时被禁用”。
    """

    UNCOVERED = 0  # 窗口尚未覆盖
    DISABLED = 1  # 回插时被禁用
    NO_VALID_PIXELS = 2  # 已覆盖，但没有有效像素
    ZERO_RELIABILITY = 3  # 可靠性为零，未参与回插
    PENDING = 4  # 有效但尚未回插
    SCATTERED = 5  # 已作为贡献回插
    WITHDRAWN = 6  # 回插后被撤销（不自动等同于禁用）

    @property
    def name_cn(self) -> str:
        return {
            ScatterStatus.UNCOVERED: "尚未覆盖",
            ScatterStatus.DISABLED: "回插时被禁用",
            ScatterStatus.NO_VALID_PIXELS: "覆盖后无有效像素",
            ScatterStatus.ZERO_RELIABILITY: "可靠性为零未参与",
            ScatterStatus.PENDING: "尚未回插",
            ScatterStatus.SCATTERED: "已回插",
            ScatterStatus.WITHDRAWN: "已撤销回插",
        }[self]


@dataclass(frozen=True)
class DisableRecord:
    """定位侧给出的窗口禁用记录。"""

    window: WindowId
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "window", (int(self.window[0]), int(self.window[1])))
        object.__setattr__(self, "reason", str(self.reason))


@dataclass(frozen=True)
class Contribution:
    """一个窗口对某个逻辑位置的贡献。"""

    window: WindowId
    source_block: str | None
    source_version: int | None
    source_logical: tuple[int, int] | None
    value: float
    reliability: float
    score: float
    frozen: bool = False

    @property
    def identity(self) -> tuple[WindowId, str | None, int | None, tuple[int, int] | None]:
        return (self.window, self.source_block, self.source_version, self.source_logical)

    def same_as(self, other: "Contribution") -> bool:
        return (
            self.identity == other.identity
            and _same(self.value, other.value)
            and _same(self.reliability, other.reliability)
            and _same(self.score, other.score)
            and self.frozen == other.frozen
        )


def _same(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _better(candidate: Contribution, current: Contribution) -> bool:
    """加权最大：分数大者优先，同分按较小窗口坐标。"""
    if candidate.score != current.score:
        return candidate.score > current.score
    return candidate.window < current.window


@dataclass(frozen=True)
class WindowReport:
    """单个窗口在定位侧全部可查询的状态。"""

    window: WindowId
    status: ScatterStatus
    pool_status: WindowStatus
    reliability: float
    disabled: bool
    frozen: bool
    scattered: bool
    projection: Contribution | None

    @property
    def participating(self) -> bool:
        return self.status is ScatterStatus.SCATTERED


@dataclass(frozen=True)
class ProjectionUpdate:
    """块更正后一个已回插窗口的投影切换。

    ``after`` 是同步后实际保留的投影。冻结项不会被改写；此时
    ``would_be`` 给出新快照下未冻结时会采用的贡献，便于调用方决定是否解除
    冻结。
    """

    window: WindowId
    before: Contribution | None
    after: Contribution | None
    frozen: bool
    would_be: Contribution | None = None

    @property
    def kept_old(self) -> bool:
        """冻结项保留旧引用，而新快照的获胜贡献已经不同。"""
        return self.frozen and self.would_be is not None and (
            self.before is None or not self.before.same_as(self.would_be)
        )

    @property
    def before_pixel(self) -> tuple[int, int] | None:
        return None if self.before is None else self.before.source_logical

    @property
    def after_pixel(self) -> tuple[int, int] | None:
        return None if self.after is None else self.after.source_logical

    @property
    def moved(self) -> bool:
        return self.before_pixel != self.after_pixel

    @property
    def changed(self) -> bool:
        if self.before is None or self.after is None:
            return self.before is not self.after
        return not self.before.same_as(self.after)


@dataclass(frozen=True)
class FrozenReference:
    """冻结投影及其旧引用可用性。"""

    window: WindowId
    contribution: Contribution
    usable: bool

    @property
    def source(self) -> tuple[str | None, int | None, tuple[int, int] | None]:
        return (
            self.contribution.source_block,
            self.contribution.source_version,
            self.contribution.source_logical,
        )


@dataclass(frozen=True)
class Consumption:
    """一种消费策略的结果。

    ``values`` 是逻辑位置到数值的映射；``coverage`` 是有效覆盖掩码；
    ``identities`` 保留贡献身份：聚合策略给出每个位置的全部贡献，加权最大
    策略给出每个位置的获胜贡献。
    """

    strategy: str
    shape: tuple[int, int]
    values: Mapping[tuple[int, int], float]
    coverage: numpy.ndarray
    identities: Mapping[tuple[int, int], tuple[Contribution, ...]]

    def array(self) -> numpy.ndarray:
        """回插后的逻辑特征图，未覆盖位置为 NaN。"""
        grid = numpy.full(self.shape, numpy.nan, dtype=numpy.float64)
        for (y, x), value in self.values.items():
            grid[y, x] = value
        return grid

    def winners(self) -> dict[tuple[int, int], Contribution]:
        """加权最大策略下每个位置的获胜贡献；其它策略取坐标最小的贡献。"""
        result = {}
        for pixel, contributions in self.identities.items():
            best = None
            for contribution in contributions:
                if best is None or _better(contribution, best):
                    best = contribution
            if best is not None:
                result[pixel] = best
        return result


class ScatterState:
    """一次定位回插会话。

    窗口集合、池化快照与可靠性在构造时确定。之后可以分批 ``scatter``、
    撤销部分窗口、冻结投影，并在块来源更正后调用 ``apply_pool_change``
    同步。内部按窗口保存投影、按逻辑位置保存贡献表，不保存整图。
    """

    def __init__(
        self,
        result: PoolResult,
        reliability: numpy.ndarray,
        *,
        disable_records: Iterable[DisableRecord | WindowId] = (),
    ):
        reliability = numpy.asarray(reliability, dtype=numpy.float64)
        if reliability.shape != result.output_shape:
            raise ValueError(
                f"可靠性形状 {reliability.shape} 与池化输出 {result.output_shape} 不符"
            )
        if numpy.any(~numpy.isfinite(reliability)) or numpy.any(reliability < 0):
            raise ValueError("可靠性必须是非负有限线性权")
        self.result = result
        self.reliability = reliability
        self._adjusted: dict[WindowId, float] = {}
        self._disabled: "dict[WindowId, str]" = {}
        self._frozen: dict[WindowId, Contribution] = {}
        # 每个请求过回插的窗口的贡献；None 表示没有贡献。
        self._projection: dict[WindowId, Contribution | None] = {}
        # 逻辑位置 -> 窗口 -> 贡献。
        self._pixels: dict[tuple[int, int], dict[WindowId, Contribution]] = {}
        # 窗口当前写入的逻辑位置，用于 O(1) 撤销。
        self._window_pixel: dict[WindowId, tuple[int, int]] = {}
        self._retired: set[WindowId] = set()
        # 已请求过回插的窗口（无论是否产生贡献），避免重复计入。
        self._requested: set[WindowId] = set()
        # 实际产生贡献的窗口。
        self._filled: set[WindowId] = set()
        for record in disable_records:
            if isinstance(record, DisableRecord):
                self._disabled[record.window] = record.reason
            else:
                self._disabled[(int(record[0]), int(record[1]))] = ""

    # ------------------------------------------------------------------ 状态
    @property
    def grid(self) -> WindowGrid:
        return self.result.grid

    @property
    def output_shape(self) -> tuple[int, int]:
        return self.result.output_shape

    @property
    def disabled(self) -> Mapping[WindowId, str]:
        """当前禁用记录：窗口坐标 -> 原因。"""
        return dict(self._disabled)

    def is_disabled(self, window: WindowId) -> bool:
        return window in self._disabled

    def is_frozen(self, window: WindowId) -> bool:
        return window in self._frozen

    def is_retired(self, window: WindowId) -> bool:
        """窗口是否已回插又被撤销（``withdraw``）。撤销不等同于禁用。"""
        return window in self._retired

    def reliability_of(self, window: WindowId) -> float:
        value = self._adjusted.get(window)
        if value is None:
            return float(self.reliability[window])
        return value

    def pool_status_of(self, window: WindowId) -> WindowStatus:
        return self.result.status_at(window)

    def status_of(self, window: WindowId) -> ScatterStatus:
        pool_status = self.result.status_at(window)
        if pool_status is WindowStatus.UNCOVERED:
            return ScatterStatus.UNCOVERED
        if window in self._disabled:
            return ScatterStatus.DISABLED
        if pool_status is WindowStatus.EMPTY:
            return ScatterStatus.NO_VALID_PIXELS
        if self.reliability_of(window) == 0.0:
            return ScatterStatus.ZERO_RELIABILITY
        if window in self._filled:
            return ScatterStatus.SCATTERED
        if window in self._retired:
            return ScatterStatus.WITHDRAWN
        return ScatterStatus.PENDING

    def report(self, window: WindowId) -> WindowReport:
        window = (int(window[0]), int(window[1]))
        projection = self._projection.get(window)
        return WindowReport(
            window=window,
            status=self.status_of(window),
            pool_status=self.result.status_at(window),
            reliability=self.reliability_of(window),
            disabled=window in self._disabled,
            frozen=window in self._frozen,
            scattered=projection is not None,
            projection=projection,
        )

    def reports(self) -> tuple[WindowReport, ...]:
        return tuple(self.report(window) for window in self.result.indices())

    def status_matrix(self) -> numpy.ndarray:
        """定位状态矩阵，形状为池化输出形状，值为 ``ScatterStatus``。"""
        matrix = numpy.empty(self.output_shape, dtype=numpy.int8)
        for window in self.result.indices():
            matrix[window] = int(self.status_of(window))
        return matrix

    def status_counts(self) -> dict[str, int]:
        counts = {status.name: 0 for status in ScatterStatus}
        for window in self.result.indices():
            counts[self.status_of(window).name] += 1
        return counts

    # ------------------------------------------------------------------ 禁用
    def disable(self, window: WindowId, reason: str = "") -> bool:
        """记录禁用并移除该窗口已有的回插贡献。返回是否为新禁用。"""
        window = (int(window[0]), int(window[1]))
        if window in self._disabled:
            return False
        self._disabled[window] = str(reason)
        self._drop(window, retire=False)
        self._requested.discard(window)
        return True

    def disable_batch(self, records: Iterable[DisableRecord | WindowId]) -> tuple[WindowId, ...]:
        added = []
        for record in records:
            ok = (
                self.disable(record.window, record.reason)
                if isinstance(record, DisableRecord)
                else self.disable(record)
            )
            if ok:
                added.append(record.window if isinstance(record, DisableRecord) else tuple(record))
        return tuple(added)

    def enable(self, window: WindowId) -> bool:
        """撤掉禁用记录，窗口回到可回插状态（不会自动回插）。"""
        window = (int(window[0]), int(window[1]))
        if window not in self._disabled:
            return False
        del self._disabled[window]
        return True

    def disabled_neighbors(self, window: WindowId) -> tuple[DisableRecord, ...]:
        """与本窗口共享逻辑像素、且被禁用的相邻窗口记录。"""
        window = (int(window[0]), int(window[1]))
        return tuple(
            DisableRecord(other, self._disabled[other])
            for other in self.grid.adjacent_windows(window)
            if other in self._disabled
        )

    def adjacency_records(self) -> dict[WindowId, tuple[DisableRecord, ...]]:
        """每个窗口的相邻禁用记录；没有相邻禁用的窗口不出现在结果里。"""
        return {
            window: records
            for window in self.result.indices()
            if (records := self.disabled_neighbors(window))
        }

    # ------------------------------------------------------------------ 回插
    def _contribution(self, window: WindowId) -> Contribution | None:
        if window in self._frozen:
            return self._frozen[window]
        return self._fresh(window)

    def _fresh(self, window: WindowId) -> Contribution | None:
        """按最新快照计算贡献，忽略冻结。"""
        if self.result.status_at(window) is not WindowStatus.VALID:
            return None
        reliability = self.reliability_of(window)
        if reliability == 0.0:
            return None
        source = self.result.winner_at(window)
        if source is None:
            return None
        value = self.result.value_at(window)
        return Contribution(
            window=window,
            source_block=source.block,
            source_version=source.version,
            source_logical=source.logical,
            value=value,
            reliability=reliability,
            score=reliability * value,
        )

    def _attach(self, contribution: Contribution) -> None:
        pixel = contribution.source_logical
        if pixel is None:
            return
        self._pixels.setdefault(pixel, {})[contribution.window] = contribution
        self._window_pixel[contribution.window] = pixel

    def _detach(self, window: WindowId) -> Contribution | None:
        pixel = self._window_pixel.pop(window, None)
        if pixel is None:
            return None
        entries = self._pixels.get(pixel)
        if entries is None:
            return None
        contribution = entries.pop(window, None)
        if not entries:
            del self._pixels[pixel]
        return contribution

    def _drop(self, window: WindowId, *, retire: bool) -> Contribution | None:
        contribution = self._detach(window)
        self._projection.pop(window, None)
        self._frozen.pop(window, None)
        self._filled.discard(window)
        self._requested.discard(window)
        if retire:
            self._retired.add(window)
        return contribution

    def _project(self, window: WindowId) -> Contribution | None:
        """按当前快照重建单个窗口的贡献。"""
        self._detach(window)
        contribution = self._contribution(window)
        self._projection[window] = contribution
        if contribution is not None:
            self._attach(contribution)
            self._filled.add(window)
        else:
            self._filled.discard(window)
        return contribution

    def set_reliability(self, window: WindowId, value: float) -> bool:
        """更正窗口可靠性。返回已有回插贡献是否因此改变。

        冻结的投影保留旧引用，不受可靠性更正影响。
        """
        window = (int(window[0]), int(window[1]))
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("可靠性必须是非负有限线性权")
        if float(self.reliability[window]) == value:
            self._adjusted.pop(window, None)
        else:
            self._adjusted[window] = value
        if window in self._frozen or window not in self._requested:
            return False
        before = self._projection[window]
        after = self._project(window)
        return not _same_contribution(before, after)

    def scatter(
        self,
        windows: Iterable[WindowId] | None = None,
        *,
        freeze: bool = False,
    ) -> tuple[WindowId, ...]:
        """回插一批窗口，返回本次实际产生贡献的窗口。

        未指定窗口时回插全部窗口。被禁用的窗口、可靠性为零的窗口、以及没有
        池化获胜者的窗口不会产生贡献。重复回插同一窗口不会增加贡献；这也
        对应同版本重复读取相同窗口的语义。撤销过的窗口可以再次回插。
        """
        batch = tuple(self.result.indices()) if windows is None else tuple(windows)
        written: list[WindowId] = []
        for window in batch:
            window = (int(window[0]), int(window[1]))
            if window in self._disabled:
                continue
            if window in self._requested:
                continue
            self._requested.add(window)
            self._retired.discard(window)
            contribution = self._contribution(window)
            self._projection[window] = contribution
            if contribution is None:
                continue
            if freeze:
                contribution = Contribution(**{**contribution.__dict__, "frozen": True})
                self._frozen[window] = contribution
                self._projection[window] = contribution
            self._attach(contribution)
            self._filled.add(window)
            written.append(window)
        return tuple(written)

    def withdraw(self, windows: Iterable[WindowId]) -> tuple[WindowId, ...]:
        """撤销部分窗口的回插贡献。

        撤销只移除这些窗口写入过的逻辑位置；其它窗口在同一位置的贡献继续
        参与，加权最大的次优贡献会随之浮出。撤销记录与禁用记录互相独立：
        被撤销的窗口状态为 ``WITHDRAWN``，可重新回插；被禁用的窗口状态为
        ``DISABLED``，回插时会被跳过。不重读整图。
        """
        removed = []
        for window in windows:
            window = (int(window[0]), int(window[1]))
            contribution = self._drop(window, retire=True)
            if contribution is not None:
                removed.append(window)
        return tuple(removed)

    def withdraw_where(self, predicate) -> tuple[WindowId, ...]:
        """按谓词撤销窗口（例如“撤销一批窗口里可靠性最低的几个”）。"""
        return self.withdraw(
            window for window in self.pixels_source_windows() if predicate(window)
        )

    def pixels_source_windows(self) -> tuple[WindowId, ...]:
        return tuple(sorted(self._window_pixel))

    # ------------------------------------------------------------------ 冻结
    def freeze(self, windows: Iterable[WindowId] | None = None) -> tuple[WindowId, ...]:
        """冻结投影的旧引用。未回插的窗口不会被冻结。"""
        batch = (
            tuple(self._projection)
            if windows is None
            else tuple((int(w[0]), int(w[1])) for w in windows)
        )
        frozen = []
        for window in batch:
            contribution = self._projection.get(window)
            if contribution is None:
                continue
            pinned = Contribution(**{**contribution.__dict__, "frozen": True})
            self._projection[window] = pinned
            if pinned.source_logical is not None:
                self._pixels[pinned.source_logical][window] = pinned
            self._frozen[window] = pinned
            frozen.append(window)
        return tuple(frozen)

    def unfreeze(self, windows: Iterable[WindowId] | None = None) -> tuple[WindowId, ...]:
        """解除冻结并按当前快照重新投影。"""
        batch = tuple(self._frozen) if windows is None else tuple(windows)
        released = []
        for window in batch:
            if self._frozen.pop(window, None) is not None:
                self._project(window)
                released.append(window)
        return tuple(released)

    def frozen_references(self, store: BlockStore) -> tuple[FrozenReference, ...]:
        """全部冻结引用及旧来源是否仍可解析。"""
        return tuple(
            FrozenReference(window, contribution, frozen_usable(store, contribution))
            for window, contribution in sorted(self._frozen.items())
        )

    def frozen_usable(self, store: BlockStore) -> tuple[WindowId, ...]:
        """块来源更正后，仍然可用的冻结引用窗口。"""
        return tuple(
            reference.window
            for reference in self.frozen_references(store)
            if reference.usable
        )

    def unusable_frozen(self, store: BlockStore) -> tuple[WindowId, ...]:
        return tuple(
            reference.window
            for reference in self.frozen_references(store)
            if not reference.usable
        )

    # ------------------------------------------------------------------ 同步
    def apply_pool_change(
        self,
        result: PoolResult,
        change,
        *,
        store: BlockStore | None = None,
    ) -> tuple[ProjectionUpdate, ...]:
        """块来源更正后，用新的池化快照同步已回插的窗口。

        未冻结的投影切换到新获胜者；冻结的投影保留旧引用。块更正只让部分
        窗口变化，这里也只处理这些窗口，不重读整图。``change`` 可以是
        ``PoolChange``，也可以是窗口坐标的可迭代对象。

        返回投影确实发生变化的更新项。若给出 ``store``，可用
        ``frozen_usable`` 进一步查询冻结旧引用的可用性。
        """
        if result.output_shape != self.output_shape:
            raise ValueError("新池化快照的形状与定位会话不符")
        windows = getattr(change, "changed_windows", None)
        batch = windows() if callable(windows) else tuple(change)
        # 快照切到新版本；冻结贡献仍按旧引用保留。
        self.result = result
        updates: list[ProjectionUpdate] = []
        for window in batch:
            window = (int(window[0]), int(window[1]))
            if window not in self._projection and window not in self._frozen:
                continue
            before = self._projection.get(window)
            if window in self._frozen:
                pinned = self._frozen[window]
                self._projection[window] = pinned
                fresh = self._fresh(window)
                if fresh is None or fresh.same_as(pinned):
                    continue
                updates.append(
                    ProjectionUpdate(window, before, pinned, True, would_be=fresh)
                )
                continue
            after = self._project(window)
            if _same_contribution(before, after):
                continue
            updates.append(ProjectionUpdate(window, before, after, False))
        return tuple(updates)

    def refresh_result(self, result: PoolResult) -> PoolResult:
        """只替换快照（窗口集合不变），不改变任何投影。"""
        if result.output_shape != self.output_shape:
            raise ValueError("新池化快照的形状与定位会话不符")
        self.result = result
        return result

    # ------------------------------------------------------------------ 消费
    def _pixel_entries(self) -> dict[tuple[int, int], tuple[Contribution, ...]]:
        return {
            pixel: tuple(entries[window] for window in sorted(entries))
            for pixel, entries in sorted(self._pixels.items())
        }

    def consume(self, strategy: str = "max") -> Consumption:
        """按指定消费策略给出回插结果。"""
        if strategy not in ("aggregate", "max"):
            raise ValueError(f"未知消费策略 {strategy!r}")
        height, width = self.grid.logical_shape
        coverage = numpy.zeros((height, width), dtype=bool)
        values: dict[tuple[int, int], float] = {}
        identities = self._pixel_entries()
        for pixel, contributions in identities.items():
            coverage[pixel] = True
            if strategy == "aggregate":
                values[pixel] = math.fsum(entry.score for entry in contributions)
            else:
                best = None
                for entry in contributions:
                    if best is None or _better(entry, best):
                        best = entry
                values[pixel] = best.score if best is not None else math.nan
        return Consumption(
            strategy=strategy,
            shape=(height, width),
            values=values,
            coverage=coverage,
            identities=identities,
        )

    def aggregate(self) -> dict[tuple[int, int], float]:
        """按可靠性加权求和。"""
        return {
            pixel: math.fsum(entry.score for entry in entries)
            for pixel, entries in self._pixel_entries().items()
        }

    def maximum(self) -> dict[tuple[int, int], Contribution]:
        """加权最大，保留获胜贡献身份。"""
        result = {}
        for pixel, entries in self._pixel_entries().items():
            best = None
            for entry in entries:
                if best is None or _better(entry, best):
                    best = entry
            if best is not None:
                result[pixel] = best
        return result

    def hot_spots(self, strategy: str = "max") -> dict[tuple[int, int], float]:
        """当前消费策略下的热点映射。"""
        if strategy == "aggregate":
            return self.aggregate()
        if strategy == "max":
            return {pixel: entry.score for pixel, entry in self.maximum().items()}
        raise ValueError(f"未知消费策略 {strategy!r}")

    def pixel_coverage(self, y: int, x: int) -> bool:
        """有效覆盖：逻辑位置是否有任何非零可靠性的贡献。"""
        return (int(y), int(x)) in self._pixels

    def coverage(self) -> numpy.ndarray:
        return self.consume().coverage

    def contributions(self, y: int, x: int) -> tuple[Contribution, ...]:
        """该位置全部贡献身份，按窗口坐标排序。"""
        entries = self._pixels.get((int(y), int(x)), {})
        return tuple(entries[window] for window in sorted(entries))

    def contribution_map(self) -> dict[tuple[int, int], tuple[Contribution, ...]]:
        return self._pixel_entries()

    def fingerprint(self, strategy: str = "max") -> tuple:
        """回插状态摘要，用于核对重复回插不增加贡献。"""
        consumption = self.consume(strategy)
        return (
            strategy,
            tuple(sorted(consumption.values.items())),
            tuple(sorted(consumption.identities)),
        )


def _same_contribution(a: Contribution | None, b: Contribution | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.same_as(b)


def frozen_usable(store: BlockStore, contribution: Contribution) -> bool:
    """冻结贡献的旧来源是否仍能从工作区解析。"""
    if contribution.source_block is None or contribution.source_version is None:
        return False
    if contribution.source_logical is None:
        return False
    block = store.resolve(contribution.source_block, contribution.source_version)
    if block is None:
        return False
    y, x = contribution.source_logical
    local_y, local_x = y - block.origin[0], x - block.origin[1]
    height, width = block.shape
    return 0 <= local_y < height and 0 <= local_x < width


def hot_spot_delta(
    before: Mapping[tuple[int, int], float],
    after: Mapping[tuple[int, int], float],
    *,
    atol: float = 0.0,
) -> dict[str, dict]:
    """比较两份热点映射。

    返回 ``appeared``（新生热区）、``vanished``（消失热区）、``changed``
    （数值变化量）和 ``moved``（涉及位置的前后数值），便于调用方在块来源
    更正后报告哪些热区位移。
    """
    keys = set(before) | set(after)
    appeared: dict[tuple[int, int], float] = {}
    vanished: dict[tuple[int, int], float] = {}
    changed: dict[tuple[int, int], float] = {}
    for key in sorted(keys):
        old = before.get(key)
        new = after.get(key)
        if old is None:
            appeared[key] = new  # type: ignore[assignment]
        elif new is None:
            vanished[key] = old
        elif abs(old - new) > atol:
            changed[key] = new - old
    moved = set(appeared) | set(vanished) | set(changed)
    return {
        "appeared": appeared,
        "vanished": vanished,
        "changed": changed,
        "moved": {key: (before.get(key), after.get(key)) for key in sorted(moved)},
    }
