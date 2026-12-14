# 30 条人工对照结果

样本范围：现有 5-epoch regression 的 posttrain 轨迹。

抽样规则：

- 全部 13 条当前 strict hit；
- 9 条确定性抽取的普通 hit；
- 8 条确定性抽取的当前 miss。

判定只看“改造后数据集最终 response”和“轨迹中首次 submit 前的自然语言总结”是否表达同一个核心修复和结果。字符串不同不视为不一致。

| # | Task | 当前结果 | 人工判定 | 依据 |
| ---: | --- | --- | --- | --- |
| 01 | `Project-MONAI__MONAI-2645` | strict hit | 一致 | 均为给 `RandBiasField` 增加指数化修复，输出分布接近 1。 |
| 02 | `Project-MONAI__MONAI-5182` | strict hit | 一致 | 均为 `SobelGradients` 临时增加并移除 batch 维。 |
| 03 | `Project-MONAI__MONAI-907` | strict hit | 部分一致 | 同为 `_get_scan_interval` 最小值为 1；轨迹遗漏数据集明确写出的“完整测试未跑、大输入未完成”。 |
| 04 | `dask__dask-10972` | strict hit | 无终止 response | 轨迹在 cost-limit 前讨论如何改文件，当前提取器把过程 thought 当 response。 |
| 05 | `dask__dask-8920` | strict hit | 无终止 response | 当前文本虽提到相同 ufunc，但不是首次 submit 的总结，并存在大量重复。 |
| 06 | `dask__dask-9212` | strict hit | 无终止 response | 当前文本是“replacement 失败，再手动改”为过程 thought；数据集总结是 code 0 但测试未跑。 |
| 07 | `getmoto__moto-5110` | strict hit | 一致 | 均为 `vpc-endpoint-type` 过滤支持及 `get_filter_value` 修复。 |
| 08 | `getmoto__moto-5478` | strict hit | 无终止 response | 当前文本仍在寻找 `modify_db_instance`；数据集总结是 `DbInstancePort` 模板修复。 |
| 09 | `getmoto__moto-6212` | strict hit | 一致 | 均为 `WorkGroup.configuration` 按字典初始化。 |
| 10 | `getmoto__moto-6536` | strict hit | 一致 | 均为补上 `StackInstanceStatus` 和 `SUCCEEDED`。 |
| 11 | `getmoto__moto-7212` | strict hit | 无终止 response | 当前文本为替换失败后的重试说明；数据集总结是 JWT 自定义属性。 |
| 12 | `python__mypy-11135` | strict hit | 无终止 response | 当前文本为删除文件失败；数据集总结是 contravariant protocol 的 assertion guard。 |
| 13 | `python__mypy-15155` | strict hit | 不一致 | 数据集只改 `mypy/expandtype.py` 的 `visit_erased_type`；轨迹声称改了 `checkexpr.py`、`expandtype.py`、`types.py`，修复内容不同。 |
| 14 | `getmoto__moto-4918` | hit | 一致 | 均为 Secrets Manager 全 ARN 解析并验证删除成功。 |
| 15 | `pandas-dev__pandas-57489` | hit | 无终止 response | 当前文本是再次修改 `astype` 的过程；数据集总结是复现输出 12 和 `<NA>`。 |
| 16 | `Project-MONAI__MONAI-4796` | hit | 无终止 response | 当前文本仍在讨论 `mask_location`；数据集总结是第 98 行改为 `tuple(loc)`。 |
| 17 | `iterative__dvc-1651` | hit | 一致 | 均为 `dvc status -r` 隐含 cloud 模式；均说明只是最小脚本验证。 |
| 18 | `python__mypy-12951` | hit | 无终止 response | 当前文本仍在尝试移动方法；数据集总结是 `checker.py` 修复及最终复现结果。 |
| 19 | `Project-MONAI__MONAI-3715` | hit | 部分一致 | 同为 `Evaluator` 接收字符串 mode 的修复；轨迹遗漏数据集强调的 SyntaxError 和 network 参数两次失败。 |
| 20 | `conan-io__conan-15699` | hit | 一致 | 均为 x86 映射为 `i686-linux-gnu` 并仅用复现脚本验证。 |
| 21 | `Project-MONAI__MONAI-2454` | hit | 不一致 | 数据集说修改后形状为 `torch.Size([])`；轨迹说修改后为 `torch.Size([1])`。 |
| 22 | `iterative__dvc-4124` | hit | 一致 | 核心行为相同：markdown table 末尾自动追加换行；修改层不同但最终输出一致。 |
| 23 | `facebookresearch__hydra-1783` | miss | 无终止 response | 当前文本是创建 conf 文件失败后的重试说明。 |
| 24 | `getmoto__moto-4972` | miss | 无终止 response | 当前文本仍在调整正则表达式中的 dash。 |
| 25 | `dask__dask-9213` | miss | 无终止 response | 当前文本是字符串替换失败后的重试说明。 |
| 26 | `modin-project__modin-7225` | miss | 无终止 response | 当前文本是删除复现脚本失败后的过程说明。 |
| 27 | `getmoto__moto-4950` | miss | 部分一致 | 同为 `RecordsIngested` 响应结构；轨迹没有保留数据集中的计数结果和 `MagneticStore=0` 假设。 |
| 28 | `dask__dask-8860` | miss | 一致 | 均为 string dtype 自动分块时报更明确的错误并建议手填 chunks。 |
| 29 | `python__mypy-15392` | miss | 一致 | 均为 `best_matches` 处理空 TypedDict key，避免内部 assertion。 |
| 30 | `pydantic__pydantic-8004` | miss | 无终止 response | 当前文本在处理重复代码块；数据集总结是 `Annotated[PrivateAttr]` 修复。 |

## 汇总

| 人工判定 | 数量 |
| --- | ---: |
| 核心内容一致 | 11 |
| 部分一致 | 3 |
| 不一致 | 2 |
| 无终止 response | 14 |

在 16 条确实存在终止自然语言总结的样本中：

- 14 条与改造后数据集的最终 response 保留相同核心修复或结果；
- 2 条主修复不一致。

说明：

1. “切到真正的终止 response”不是没有意义。存在终止总结时，大部分样本确实延续了改造数据中的核心内容。
2. 当前 regression 的最大问题仍然成立：14/30 根本没有可用的终止总结，不能从前面的任意 thought 回退。
3. 即使只取首次提交 thought，也需要过滤“空 thought 加 submit”的轨迹，并关闭二次 review submit。
4. strict hit 样本不能全部解释为错取。抽查的 13 条 strict hit 中，5 条核心一致，1 条部分一致，1 条不一致，6 条没有终止总结。
