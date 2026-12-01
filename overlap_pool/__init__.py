"""检测头与定位头共用的池化 / 解池化算子。

检测头这一侧（``overlap_pool.pooling``）：

* ``WindowGrid``：组合窗口、步长、膨胀与显式填充的几何。
* ``BlockStore``：重叠输入块与逻辑像素归属。
* ``PoolSession`` / ``Pooler``：最大池化、增量重算与获胜来源。
* ``backward``：针对旧池化快照的反传路由。

定位头这一侧（``overlap_pool.scatter``）：

* ``ScatterState``：窗口可靠性与禁用记录、分批回插、撤销、冻结投影。
* ``hot_spot_delta``：块来源更正前后的热区位移比较。
"""
from .blocks import (
    Block,
    BlockStore,
    Source,
    SubmitOutcome,
)
from .geometry import WindowGrid, WindowId
from .pooling import (
    BackwardReport,
    MissingReferenceError,
    PoolChange,
    Pooler,
    PoolResult,
    PoolSession,
    WindowChange,
    WindowOutcome,
    WindowStatus,
    backward,
    max_pool,
)
from .scatter import (
    Consumption,
    Contribution,
    DisableRecord,
    FrozenReference,
    ProjectionUpdate,
    ScatterState,
    ScatterStatus,
    WindowReport,
    frozen_usable,
    hot_spot_delta,
)

__all__ = [
    "BackwardReport",
    "Block",
    "BlockStore",
    "Consumption",
    "Contribution",
    "DisableRecord",
    "FrozenReference",
    "MissingReferenceError",
    "PoolChange",
    "PoolResult",
    "PoolSession",
    "Pooler",
    "ProjectionUpdate",
    "ScatterState",
    "ScatterStatus",
    "Source",
    "SubmitOutcome",
    "WindowChange",
    "WindowGrid",
    "WindowId",
    "WindowOutcome",
    "WindowReport",
    "WindowStatus",
    "backward",
    "frozen_usable",
    "hot_spot_delta",
    "max_pool",
]
