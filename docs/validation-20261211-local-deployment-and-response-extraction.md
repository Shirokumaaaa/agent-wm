# TODO 两项可行性验证

日期：2026-12-11

## 1. Docker 转本地部署

### 已完成

- 在 `/root/autodl-tmp/agentwm/local-envs/` 下建立了 Pydantic 独立 Python 环境，没有写入系统盘。
- 使用 `LocalDeploymentConfig` 从本地仓库副本启动 SWE-agent，没有 Docker。
- 修复了两个本地链路问题：
  1. SWE-ReX 中断后会在根目录遗留仓库副本和 `/root/tools`，再次运行会因目录已存在而失败；测试前需要把对应残留移到 `/tmp`。
  2. 工具配置如果覆盖 `PATH`，会移除后续安装的工具目录。应通过 `env.post_startup_commands` 只设置 `VIRTUAL_ENV` 和前置 `PATH`，不要在 `agent.tools.env_variables.PATH` 中覆盖。
- 使用 DeepSeek Flash 完成了一条真实的本地 smoke 轨迹：
  - 输出：`/root/autodl-tmp/agentwm/local-envs/runs/local-deepseek-smoke5/`
  - 17 个模型步骤，产生 patch 的自动提交流程可执行。
  - 环境和工具状态正常，工作目录正确识别为 `/pydantic-9193`。
  - 该模型在调试中循环，最终因调用上限退出，没有解决任务；这验证的是基础设施，不是模型能力。

### Qwen3-Coder 当前阻塞

- 当前容器没有 NVIDIA 设备：`/dev/nvidia*` 不存在，`nvidia-smi` 无执行权限。
- 原 vLLM 运行环境 `swesmith-local/envs/vllm` 没有被迁移过来。
- 已准备本地 Qwen 入口：
  `local-envs/config-local-qwen-coder-smoke.yaml`
- 恢复双卡 GPU 和 vLLM 环境后，可直接运行：

```bash
cd /root/autodl-tmp/agentwm/agent-wm
bash SWE-agent/config/serve_swegym_qwen3_coder_h100.sh
../.venv/bin/sweagent run-batch \
  --config SWE-agent/config/default.yaml \
  --config /root/autodl-tmp/agentwm/local-envs/config-local-qwen-coder-smoke.yaml
```

## 2. 回归 response 是否取错

审计对象：现有 Qwen3-Coder 5-epoch 回归中的 239 个已评分模型结果。

审计脚本：

```bash
python SWE-smith/scripts/audit_swegym_response_extraction.py \
  --run-dir artifacts/swegym-qwen3-coder-30b-pilot/regression-164-e2e-5ep-v1 \
  --output-dir artifacts/swegym-qwen3-coder-30b-pilot/response-extraction-audit-20261211
```

审计输出：

- `artifacts/swegym-qwen3-coder-30b-pilot/response-extraction-audit-20261211/summary.json`
- `artifacts/swegym-qwen3-coder-30b-pilot/response-extraction-audit-20261211/rows.jsonl`
- `artifacts/swegym-qwen3-coder-30b-pilot/response-extraction-audit-20261211/report.md`

### 结果

| 项目 | 数量 |
| --- | ---: |
| 已评分结果 | 239 |
| `last_nonempty_thought` 回退 | 186 |
| `terminal_submit_thought` | 53 |
| 存在至少一个结构性提取问题 | 220 |
| 当前 hits | 54 |
| 当前 strict hits | 17 |
| 结构存疑结果中的 hits | 50 |
| 结构存疑结果中的 strict hits | 17 |

当前文本分类：

| 文本类别 | 数量 |
| --- | ---: |
| 过程 thought | 162 |
| 提交后复审/重新提交文字 | 32 |
| 其他 | 19 |
| 类最终总结 | 26 |

其中：

- 186 条没有提交动作，提取器使用了最后一个非空 thought；这些 thought 多数是 `Let me...`、`Now let's...`、`The script...` 等过程文字。
- 34 条 posttrain 轨迹有两个 submit。回归代码取最后一个 submit 的 thought，而第二个 submit 通常对应 `review_on_submit_m` 的复审提示，是“再次提交”的过程说明。
- 当前所有 17 个 strict hit 都位于结构存疑文本中。基于这些文本的 strict-hit 提升不能作为最终结论。

### 原因

训练数据中的 response 是终止控制动作前的用户可见总结。例如：

```text
Here is a summary of the work on this task.

...

<function=finish>
</function>
```

其中 response span 不包含 `<function=finish>`。

但回归使用 SWE-agent `default.yaml`，它会：

1. 模型第一次 submit 后插入复审提示；
2. 要求移除复现脚本并再次 submit；
3. 当前提取器选择最后一次 submit 的 thought。

此外，达到 `per_instance_call_limit=20` 时触发 autosubmission，轨迹中通常没有独立最终总结。当前提取器仍向前寻找最后一个非空 thought 并打分。

### 结论

当前问题同时包含两类：

1. **协议问题**：部分回归轨迹确实没有生成用户可见的最终 response，尤其 baseline 在 cost-limit 自动提交时。
2. **误用问题**：对存在 thought 的轨迹，现有提取器没有取终止态用户 response，而是取了过程 thought 或第二次复审 submit 的 thought。

现有 5-epoch 回归结果不能直接用于论证水印迁移。应先修复 response 采集协议，再用小规模 Qwen3-Coder 任务重跑验证。

建议冻结的新协议：

1. 回归时关闭 `review_on_submit_m`，避免同一轨迹出现第二次过程性 submit。
2. 在任务模板中明确要求：最终 submit 前先输出用户可见总结。
3. 只接受以下两类 response：
   - 终止 `submit` 动作对应的自然语言 thought；
   - 无动作的最终自然语言文本。
4. 对 cost-limit、context-limit、无最终文本的轨迹标记为 response missing，不允许回退到任意中间 thought。
5. 写入和检测共用同一个 `extract_terminal_response`，并保存 response source 和原始 step index。

## 3. 全部 240 条回归轨迹的 response 覆盖

审计脚本：

```bash
python SWE-smith/scripts/audit_all_swegym_responses.py \
  --run-dir artifacts/swegym-qwen3-coder-30b-pilot/regression-164-e2e-5ep-v1 \
  --output-dir artifacts/swegym-qwen3-coder-30b-pilot/all-trajectory-response-audit-20261211
```

这里的“有 response”采用结构定义：存在首次 submit 的非控制自然语言内容，或在无动作结束消息中存在非控制自然语言内容。不向前回退到任意中间 thought。

| 模型 | 轨迹数 | 有终止 response | 无终止 response | 缺失率 | 类总结 response |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 120 | 4 | 116 | 96.7% | 3 |
| posttrain | 120 | 76 | 44 | 36.7% | 72 |
| 合计 | 240 | 80 | 160 | 66.7% | 75 |

160 条缺失中：

- 159 条由 cost limit 终止，最后只有 `Exit due to cost limit`，没有用户可见总结；
- 1 条以空终止消息结束。

终止状态：

- `submitted (exit_cost)`：175；
- `exit_cost`：8；
- `submitted`：56；
- `submitted (exit_error)`：1。

结论：base 几乎全部被 `per_instance_call_limit=20` 截断，尚未进入正常总结和 submit；posttrain 明显更常主动 submit，但仍有 44/120 缺失。必须修改 harness 的终止协议，而不能继续从过程 thought 回退。

## 4. 原始 491 条 SWE-Gym 轨迹的 response 覆盖

审计脚本：

```bash
../.venv/bin/python SWE-smith/scripts/audit_original_swegym_responses.py \
  --source artifacts/swegym-qwen3-coder-30b-pilot/data/train.success.oss-00000-of-00001.parquet \
  --output-dir artifacts/swegym-qwen3-coder-30b-pilot/original-response-audit-20261211
```

定义：

- 先去掉 assistant 内容中的 `<function=...>...</function>` 控制标记；
- 最后一条 assistant 若仍有自然语言，记为直接 response；
- 若最后一条只有 `finish`，则向前回退到最近一条具有自然语言的 assistant 消息；
- 不回退到 user 或工具观察。

| 项目 | 数量 |
| --- | ---: |
| 原始成功轨迹 | 491 |
| 最后一条 assistant 直接包含 response | 200 |
| `finish`-only，需要回退一条 assistant | 289 |
| 回退一次后存在 response | 489 |
| 回退后仍缺失 | 2 |
| 覆盖率和 | 99.6% |
| summary-like response | 452 |

因此，原始成功数据本身就有 289/491 依赖“回退一条 assistant”。回退不是异常补丁，而是原始 OpenHands 轨迹中常见的终止格式。

回退文本质量也与直接 response 接近：

| 来源 | 数量 | 长度 P50 | 长度 P90 | summary-like |
| --- | ---: | ---: | ---: | ---: |
| 最后一条 assistant | 200 | 1112.5 | 1572 | 178 |
| 前一条 assistant | 289 | 975 | 1298 | 274 |

因此，regression 中可以对缺失 response 使用一次性 fallback，但必须满足：

1. 只回退到最近一条 assistant 自然语言内容；
2. 跳过空内容和纯控制消息；
3. 记录 `response_source=fallback_assistant` 和原始 step index；
4. 主分析仍分别报告 direct、fallback 和 missing，避免把覆盖率混成一个无法解释的数字。
