"""重叠输入块的采集协议与逻辑像素归属。

每个块给出名字、局部原点（逻辑 YX 坐标）、来源版本、优先级和数值。
优先级高者拥有逻辑像素；同优先级取版本较新者；仍相同则按名字的字典序
取较大者，保证结果可复现。``coverage`` 为假的位置表示该块没有采到像素，
保留未覆盖语义，不会遮住其它块。值为 NaN 表示产生方给出的缺值编码。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator

import numpy


def _origin(value) -> tuple[int, int]:
    y, x = (int(v) for v in value)
    return (y, x)


def _same(a: numpy.ndarray, b: numpy.ndarray) -> bool:
    return bool(numpy.array_equal(a, b, equal_nan=True))


@dataclass(frozen=True)
class Block:
    """一块局部输入。

    ``values`` 的形状是块的局部高宽；逻辑位置为 ``origin + 局部坐标``。
    """

    name: str
    origin: tuple[int, int]
    version: int
    priority: int
    values: numpy.ndarray
    coverage: numpy.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("块名必须是非空字符串")
        object.__setattr__(self, "origin", _origin(self.origin))
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "priority", int(self.priority))
        values = numpy.array(self.values, dtype=numpy.float64, copy=True)
        if values.ndim != 2:
            raise ValueError("块数值必须是二维")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        if self.coverage is None:
            coverage = numpy.ones(values.shape, dtype=bool)
        else:
            coverage = numpy.array(self.coverage, dtype=bool, copy=True)
            if coverage.shape != values.shape:
                raise ValueError("coverage 必须与 values 同形")
        coverage.setflags(write=False)
        object.__setattr__(self, "coverage", coverage)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))

    @property
    def rect(self) -> tuple[int, int, int, int]:
        """逻辑坐标下的闭区间 (上, 左, 下, 右)。"""
        top, left = self.origin
        height, width = self.shape
        return (top, left, top + height - 1, left + width - 1)

    def local(self, y: int, x: int) -> tuple[int, int]:
        return (y - self.origin[0], x - self.origin[1])

    def covers(self, y: int, x: int) -> bool:
        ly, lx = self.local(y, x)
        height, width = self.shape
        if not (0 <= ly < height and 0 <= lx < width):
            return False
        return bool(self.coverage[ly, lx])

    def value_at(self, y: int, x: int) -> float | None:
        if not self.covers(y, x):
            return None
        ly, lx = self.local(y, x)
        return float(self.values[ly, lx])

    def same_as(self, other: "Block") -> bool:
        return (
            self.origin == other.origin
            and self.priority == other.priority
            and _same(self.values, other.values)
            and numpy.array_equal(self.coverage, other.coverage)
        )


@dataclass(frozen=True)
class Source:
    """一个逻辑像素的获胜来源。"""

    block: str
    version: int
    priority: int
    y: int
    x: int
    local_y: int
    local_x: int

    @property
    def logical(self) -> tuple[int, int]:
        return (self.y, self.x)

    @property
    def local(self) -> tuple[int, int]:
        return (self.local_y, self.local_x)

    @property
    def identity(self) -> tuple[str, int, int, int]:
        """稳定的来源身份：(块名, 版本, 局部 y, 局部 x)。"""
        return (self.block, self.version, self.local_y, self.local_x)


@dataclass(frozen=True)
class SubmitOutcome:
    """``BlockStore.submit`` 的结果，供增量重算使用。"""

    block: Block
    previous: Block | None
    replaced: bool
    changed: bool
    rects: tuple[tuple[int, int, int, int], ...]

    @property
    def unchanged(self) -> bool:
        return not self.changed


class BlockStore:
    """当前块集合与有限的旧版本参考。

    ``history_limit`` 限制额外保留的旧版本数量（当前块总是可解析）。旧版本
    只用于核对旧的获胜引用，例如训练端针对旧池化结果的反传；被逐出的旧
    版本会让对应反传被单独拒绝。
    """

    def __init__(self, *, history_limit: int | None = None):
        if history_limit is not None and history_limit < 0:
            raise ValueError("history_limit 不能为负")
        self._current: dict[str, Block] = {}
        self._history: "OrderedDict[tuple[str, int], Block]" = OrderedDict()
        self._history_limit = history_limit
        self._sequence = 0

    # ------------------------------------------------------------------ 查询
    def __getitem__(self, name: str) -> Block:
        return self._current[name]

    def __contains__(self, name: object) -> bool:
        return name in self._current

    def __iter__(self) -> Iterator[Block]:
        return iter(self._current.values())

    def __len__(self) -> int:
        return len(self._current)

    def names(self) -> tuple[str, ...]:
        return tuple(self._current)

    @property
    def history_limit(self) -> int | None:
        return self._history_limit

    def current(self, name: str) -> Block | None:
        return self._current.get(name)

    def entries(self) -> tuple[Block, ...]:
        """当前块，按提交顺序。"""
        return tuple(self._current.values())

    def resolve(self, name: str, version: int) -> Block | None:
        """取当前或保留的旧版本，用于旧获胜来源引用。"""
        block = self._current.get(name)
        if block is not None and block.version == int(version):
            return block
        return self._history.get((name, int(version)))

    def resolve_source(self, source: Source) -> Block | None:
        return self.resolve(source.block, source.version)

    def source_value(self, source: Source) -> float | None:
        block = self.resolve_source(source)
        if block is None:
            return None
        height, width = block.shape
        if not (0 <= source.local_y < height and 0 <= source.local_x < width):
            return None
        return float(block.values[source.local_y, source.local_x])

    def footprint(self, y: int, x: int) -> bool:
        """逻辑像素是否落在任一当前块的局部范围内（不看 coverage）。"""
        for block in self._current.values():
            top, left = block.origin
            height, width = block.shape
            if top <= y < top + height and left <= x < left + width:
                return True
        return False

    def owner(self, y: int, x: int) -> Source | None:
        """按采集协议裁定逻辑像素的拥有者。"""
        best_rank: tuple[int, int, str] | None = None
        best: Source | None = None
        for block in self._current.values():
            if not block.covers(y, x):
                continue
            rank = (block.priority, block.version, block.name)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = Source(
                    block=block.name,
                    version=block.version,
                    priority=block.priority,
                    y=y,
                    x=x,
                    local_y=y - block.origin[0],
                    local_x=x - block.origin[1],
                )
        return best

    def value(self, y: int, x: int) -> float | None:
        source = self.owner(y, x)
        if source is None:
            return None
        return self.source_value(source)

    def retained(self) -> tuple[tuple[str, int], ...]:
        """仍可解析的旧版本键，按保留顺序。"""
        return tuple(self._history)

    # ------------------------------------------------------------------ 提交
    def submit(self, block: Block) -> SubmitOutcome:
        """提交一个块。新版本替换旧版本，相同版本重复读取不改变状态。"""
        previous = self._current.get(block.name)
        if previous is not None:
            if block.version < previous.version:
                raise ValueError(
                    f"块 {block.name} 的版本 {block.version} 早于当前版本 "
                    f"{previous.version}"
                )
            if block.version == previous.version:
                if previous.same_as(block):
                    return SubmitOutcome(
                        block=previous,
                        previous=None,
                        replaced=False,
                        changed=False,
                        rects=(),
                    )
                raise ValueError(
                    f"块 {block.name} 的版本 {block.version} 已被读取，内容却不同"
                )

        if previous is None:
            rects = (block.rect,)
        else:
            rects = (previous.rect, block.rect)
            self._history[(previous.name, previous.version)] = previous
            self._trim_history()
        self._current[block.name] = block
        self._sequence += 1
        return SubmitOutcome(
            block=block,
            previous=previous,
            replaced=previous is not None,
            changed=True,
            rects=rects,
        )

    def _trim_history(self) -> None:
        if self._history_limit is None:
            return
        while len(self._history) > self._history_limit:
            self._history.popitem(last=False)

    def evict(self, name: str, version: int) -> bool:
        """显式逐出某个旧版本参考，用于模拟有限工作区。"""
        return self._history.pop((name, int(version)), None) is not None
