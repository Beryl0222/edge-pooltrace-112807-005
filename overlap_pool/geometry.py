"""窗口几何：组合窗口、步长、膨胀和显式填充。

逻辑坐标轴为 YX。``pad`` 按 (上, 下, 左, 右) 给出。输出网格只包含
全部核点都落在扩展框内的窗口；扩展框内、逻辑框外的位置是虚拟填充，
它们只占位，不参与池化。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

WindowId = tuple[int, int]  # 输出网格中的 (行, 列)
Origin = tuple[int, int]  # 窗口左上角的逻辑坐标 (y0, x0)


def _pair(value, *, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return (value, value)
    values = tuple(int(v) for v in value)
    if len(values) != 2:
        raise ValueError(f"{name} 必须是二元组")
    return values


def _quad(value) -> tuple[int, int, int, int]:
    values = tuple(int(v) for v in value)
    if len(values) != 4:
        raise ValueError("pad 必须是 (上, 下, 左, 右)")
    return values


@dataclass(frozen=True)
class WindowGrid:
    """一组池化窗口的几何定义。

    ``logical_shape`` 是原图 (H, W)。窗口原点的逻辑坐标可能为负，表示
    窗口覆盖到左/上填充区。所有核点（包含膨胀间隔）都必须留在扩展框内。
    """

    logical_shape: tuple[int, int]
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "logical_shape", _pair(self.logical_shape, name="logical_shape"))
        object.__setattr__(self, "kernel", _pair(self.kernel, name="kernel"))
        object.__setattr__(self, "stride", _pair(self.stride, name="stride"))
        object.__setattr__(self, "dilation", _pair(self.dilation, name="dilation"))
        object.__setattr__(self, "pad", _quad(self.pad))
        height, width = self.logical_shape
        kernel_y, kernel_x = self.kernel
        stride_y, stride_x = self.stride
        dilation_y, dilation_x = self.dilation
        top, bottom, left, right = self.pad
        if height <= 0 or width <= 0:
            raise ValueError("logical_shape 必须为正")
        if kernel_y <= 0 or kernel_x <= 0:
            raise ValueError("kernel 必须为正")
        if stride_y <= 0 or stride_x <= 0:
            raise ValueError("stride 必须为正")
        if dilation_y <= 0 or dilation_x <= 0:
            raise ValueError("dilation 必须为正")
        if min(self.pad) < 0:
            raise ValueError("pad 不能为负")

        extent_y = (kernel_y - 1) * dilation_y + 1
        extent_x = (kernel_x - 1) * dilation_x + 1
        # 扩展框的行范围是 [-top, height-1+bottom]，窗口完全落入扩展框。
        self_y = tuple(range(-top, height + bottom - extent_y + 1, stride_y))
        self_x = tuple(range(-left, width + right - extent_x + 1, stride_x))
        object.__setattr__(self, "_y_origins", self_y)
        object.__setattr__(self, "_x_origins", self_x)

    @property
    def output_shape(self) -> tuple[int, int]:
        return (len(self._y_origins), len(self._x_origins))

    @property
    def y_origins(self) -> tuple[int, ...]:
        return self._y_origins

    @property
    def x_origins(self) -> tuple[int, ...]:
        return self._x_origins

    @property
    def effective_extent(self) -> tuple[int, int]:
        return (
            (self.kernel[0] - 1) * self.dilation[0] + 1,
            (self.kernel[1] - 1) * self.dilation[1] + 1,
        )

    def indices(self) -> Iterator[WindowId]:
        for row in range(self.output_shape[0]):
            for column in range(self.output_shape[1]):
                yield (row, column)

    def origin(self, window: WindowId) -> Origin:
        row, column = window
        try:
            return (self._y_origins[row], self._x_origins[column])
        except IndexError as exc:
            raise IndexError(f"窗口索引越界: {window}") from exc

    def index_of_origin(self, origin: Origin) -> WindowId | None:
        y0, x0 = origin
        stride_y, stride_x = self.stride
        top, _, left, _ = self.pad
        dy = y0 + top
        dx = x0 + left
        if dy % stride_y or dx % stride_x:
            return None
        row = dy // stride_y
        column = dx // stride_x
        if not (0 <= row < self.output_shape[0] and 0 <= column < self.output_shape[1]):
            return None
        return (row, column)

    def taps(self, window: WindowId) -> Iterator[tuple[int, int]]:
        """按行优先给出窗口全部核点的逻辑坐标（包含虚拟填充位置）。"""
        y0, x0 = self.origin(window)
        kernel_y, kernel_x = self.kernel
        dilation_y, dilation_x = self.dilation
        for ky in range(kernel_y):
            y = y0 + ky * dilation_y
            for kx in range(kernel_x):
                yield (y, x0 + kx * dilation_x)

    def in_image(self, y: int, x: int) -> bool:
        height, width = self.logical_shape
        return 0 <= y < height and 0 <= x < width

    def _row_index(self, y0: int) -> int | None:
        top, _, _, _ = self.pad
        stride_y, _ = self.stride
        delta = y0 + top
        if delta % stride_y:
            return None
        row = delta // stride_y
        if 0 <= row < self.output_shape[0]:
            return row
        return None

    def _column_index(self, x0: int) -> int | None:
        _, _, left, _ = self.pad
        _, stride_x = self.stride
        delta = x0 + left
        if delta % stride_x:
            return None
        column = delta // stride_x
        if 0 <= column < self.output_shape[1]:
            return column
        return None

    def windows_covering(self, y: int, x: int) -> tuple[WindowId, ...]:
        """覆盖逻辑像素 (y, x) 的全部窗口。虚拟填充位置不算覆盖。"""
        if not self.in_image(y, x):
            return ()
        kernel_y, kernel_x = self.kernel
        dilation_y, dilation_x = self.dilation
        rows: list[int] = []
        for ky in range(kernel_y):
            row = self._row_index(y - ky * dilation_y)
            if row is not None and row not in rows:
                rows.append(row)
        columns: list[int] = []
        for kx in range(kernel_x):
            column = self._column_index(x - kx * dilation_x)
            if column is not None and column not in columns:
                columns.append(column)
        return tuple((row, column) for row in rows for column in columns)

    def adjacent_windows(self, window: WindowId) -> tuple[WindowId, ...]:
        """与本窗口至少共享一个逻辑像素的其它窗口。"""
        result: list[WindowId] = []
        seen: set[WindowId] = {window}
        for y, x in self.taps(window):
            if not self.in_image(y, x):
                continue
            for other in self.windows_covering(y, x):
                if other not in seen:
                    seen.add(other)
                    result.append(other)
        return tuple(result)

    def window_intersects_rect(
        self, window: WindowId, top: int, left: int, bottom: int, right: int
    ) -> bool:
        """窗口是否有任一核点落在闭区间矩形内。"""
        for y, x in self.taps(window):
            if top <= y <= bottom and left <= x <= right:
                return True
        return False

    def windows_intersecting_rect(
        self, top: int, left: int, bottom: int, right: int
    ) -> tuple[WindowId, ...]:
        """与闭区间矩形至少共享一个核点的窗口。

        只按矩形覆盖的像素反查候选窗口，代价与矩形面积和窗口核点数相关，
        不随整图窗口数增长，因此块更正后的刷新不必重扫全图。
        """
        if top > bottom or left > right:
            return ()
        height, width = self.logical_shape
        top = max(top, 0)
        left = max(left, 0)
        bottom = min(bottom, height - 1)
        right = min(right, width - 1)
        if top > bottom or left > right:
            return ()
        rows: list[int] = []
        for y in range(top, bottom + 1):
            for ky in range(self.kernel[0]):
                row = self._row_index(y - ky * self.dilation[0])
                if row is not None and row not in rows:
                    rows.append(row)
        columns: list[int] = []
        for x in range(left, right + 1):
            for kx in range(self.kernel[1]):
                column = self._column_index(x - kx * self.dilation[1])
                if column is not None and column not in columns:
                    columns.append(column)
        return tuple((row, column) for row in rows for column in columns)

    def __repr__(self) -> str:  # pragma: no cover - 便于交互排查
        return (
            "WindowGrid("
            f"logical_shape={self.logical_shape}, kernel={self.kernel}, "
            f"stride={self.stride}, dilation={self.dilation}, pad={self.pad}, "
            f"output_shape={self.output_shape})"
        )
