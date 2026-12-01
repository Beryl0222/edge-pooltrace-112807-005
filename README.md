# 重叠池化的获胜坐标与可撤销解池化

原图轴 YX。tap_window 的顺序为高、宽，stride 和 dilation 同轴。pad 按上、下、左、右，输出网格只取全部核点位于扩展框内的窗口。最大池化的并列坐标按 y、x 的字典序，较小坐标优先。块给出局部原点、来源版本和优先级，优先级高者拥有逻辑像素，同优先级取版本较新者，缺像素时保留未覆盖语义。可靠性是非负线性权，最大消费策略比较可靠性乘池化值，同分按较小窗口坐标。聚合策略使用可靠性加权和。NaN 按产生方缺值编码解释。  coverage 与 R 的本地坐标对应。覆盖位为 0 的 R 位不会遮盖有覆盖位的 L。同版本重新读相同窗口不增加回插贡献。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m overlap_pool.demo
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。

## 算子

`overlap_pool` 提供检测头与定位头可直接调用的算子。

检测头（`overlap_pool.pooling`）：

* `WindowGrid(logical_shape, kernel, stride, dilation, pad)`：窗口几何。虚拟填充只占位，不参选。
* `Block(name, origin, version, priority, values, coverage)` 与 `BlockStore`：重叠输入块。优先级高者拥有逻辑像素，同优先级取较新版本，再同则按块名字典序。覆盖位为 0 或超出块范围的像素保留未覆盖语义。
* `PoolSession.submit(block)`：提交块并增量重算，只刷新与更正矩形相交的窗口；同版本重复读取返回 `None` 且不改变任何状态。
* `PoolResult`：输出值、窗口状态（`UNCOVERED` / `EMPTY` / `VALID`）以及每个窗口的获胜来源 `Source`（块名、版本、局部坐标、逻辑坐标）。
* `backward(result, cotangent, store)`：针对旧池化快照反传。梯度按快照里的旧获胜来源投递；某个旧来源已不在工作区时只拒绝该窗口，`strict=True` 时抛出 `MissingReferenceError`。

定位头（`overlap_pool.scatter`）：

* `ScatterState(result, reliability, disable_records=...)`：一次回插会话。
* `scatter(windows, freeze=False)`：分批回插。被禁用、可靠性为零、无有效像素的窗口不产生贡献；重复回插不累加。
* `withdraw(windows)`：撤销部分窗口的贡献。只触碰这些窗口写入的位置，其它窗口的贡献继续参与，加权最大策略下合格的次优贡献会浮出；撤销不等同于禁用。
* `disable` / `enable` / `disabled_neighbors` / `adjacency_records`：窗口禁用记录与相邻禁用查询。
* `consume("aggregate" | "max")`：两种消费策略。`aggregate` 给出可靠性加权和与全部贡献身份；`max` 给出可靠性乘池化值最大者及获胜身份，同分按较小窗口坐标。
* `status_of(window)`：区分 `UNCOVERED`、`NO_VALID_PIXELS`、`DISABLED`、`ZERO_RELIABILITY`、`PENDING`、`SCATTERED`、`WITHDRAWN`。
* `freeze` / `unfreeze` / `frozen_references(store)`：冻结投影的旧引用并查询其是否仍可解析。
* `apply_pool_change(result, change, store=...)`：块来源更正后同步投影。未冻结的投影切换到新获胜者；冻结的投影保留旧引用，并通过 `ProjectionUpdate.would_be` 报告新快照下的候选贡献。
* `hot_spots(strategy)` 与 `hot_spot_delta(before, after)`：报告更正后哪些热区新增、消失或数值变化。

工作区只保存窗口状态、每个逻辑位置当前所属的窗口集合，以及定位侧按窗口的投影与按位置的贡献表；块更正和撤销都不会重读整图。
