# 重叠池化的获胜坐标与可撤销解池化

原图轴 YX。tap_window 的顺序为高、宽，stride 和 dilation 同轴。pad 按上、下、左、右，输出网格只取全部核点位于扩展框内的窗口。最大池化的并列坐标按 y、x 的字典序，较小坐标优先。块给出局部原点、来源版本和优先级，优先级高者拥有逻辑像素，同优先级取版本较新者，缺像素时保留未覆盖语义。可靠性是非负线性权，最大消费策略比较可靠性乘池化值，同分按较小窗口坐标。聚合策略使用可靠性加权和。NaN 按产生方缺值编码解释。  coverage 与 R 的本地坐标对应。覆盖位为 0 的 R 位不会遮盖有覆盖位的 L。同版本重新读相同窗口不增加回插贡献。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
