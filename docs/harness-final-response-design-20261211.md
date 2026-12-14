# SWE-agent final response harness 设计

日期：2026-12-11

## 1. 当前 harness

当前 regression 的调用链是：

```text
run_swegym_watermark_regression.py
  -> sweagent run-batch
  -> DefaultAgent.run
  -> DefaultAgent.step
  -> DefaultAgent.forward
  -> LiteLLMModel.query
  -> parse action
  -> handle_action
  -> submit 或 autosubmit
```

关键位置：

| 位置 | 当前行为 |
| --- | --- |
| `SWE-agent/sweagent/agent/agents.py:1308` | 循环调用普通 agent step，直到 `done` |
| `SWE-agent/sweagent/agent/agents.py:1066` | 每步把完整历史交给同一个工具调用模型 |
| `SWE-agent/sweagent/agent/agents.py:1076` | 解析 thought/action 后立即执行工具 |
| `SWE-agent/sweagent/agent/agents.py:1206` | cost limit 转成 `exit_cost` |
| `SWE-agent/sweagent/agent/agents.py:845` | 错误后执行 autosubmit，只保存 patch |
| `SWE-agent/sweagent/agent/agents.py:892` | 检测 submission marker，结束 agent |
| `SWE-agent/config/default.yaml:44` | 默认加载 `review_on_submit_m` |
| `SWE-agent/tools/review_on_submit_m/bin/submit:36` | 首次 submit 只注入 review 消息，不结束 |
| `SWE-smith/scripts/run_swegym_watermark_regression.py:744` | 事后从轨迹猜 response，最后 submit 优先，再回退 thought |
| `SWE-smith/scripts/run_swegym_watermark_regression.py:723` | 每个任务只有 20 次模型调用，没有为最终 response 预留调用 |

因此当前没有独立的 final-response 阶段。response 只是普通 action step 的副产品；预算耗尽时，
harness 直接保存 patch，模型没有机会输出总结。

## 2. 推荐方案

推荐在 regression wrapper 中增加一个独立的 `final_response` pass。它不替代 agent，
而是在 agent 结束或接近预算上限时，用同一个已部署模型生成最终回答。

### 2.1 核心约束

1. 最终调用必须关闭 tools，设置 `tool_choice="none"`。
2. final response 必须使用与 agent 相同的 base 或 posttrain model alias。
3. 每个任务正常执行阶段预留 2 次调用：
   - 1 次最终回答；
   - 1 次空回答/格式失败重试。
4. 最终调用使用紧凑上下文，不依赖完整长历史：
   - problem statement；
   - patch/diff；
   - 最近若干动作和观察；
   - 已执行测试及结果；
   - 明确要求“只返回用户可见总结，不调用工具”。
5. 结果必须写入一个独立字段，不能继续从提交 review 的 thought 中猜。
6. 最终调用失败时才允许 fallback 到最后一个非控制 thought。

### 2.2 建议的最终 prompt

```text
You have finished working on the task. Do not call any tools.

Write the final user-facing response for the user.
Use only evidence present in the problem, patch, actions, and observations.
Summarize:
- the root cause;
- the source files and behavior changed;
- tests or reproduction commands actually run;
- any tests, edge cases, or limitations not verified.

Do not output a plan, an action, or text such as "Let me..." or
"I will now...". Return one natural-language response only.
```

这个 prompt 与原始 OpenHands 的“send your answer to user, then finish”目标一致，
同时可以复用已有回归轨迹，不需要重新执行代码。

## 3. 最小改动：wrapper 级 finalization

修改 `SWE-smith/scripts/run_swegym_watermark_regression.py`：

1. 新增 `generate_final_response(sample, model, trajectory_data, endpoint)`。
2. 在 `trajectory_result()` 返回后、`score_response()` 前调用。
3. 使用 OpenAI-compatible endpoint，不传 tools。
4. 把结果加入 evaluation row：

```json
{
  "final_response": "...",
  "final_response_source": "forced_model_response",
  "final_response_model": "qwen3-coder-30b-h100-watermarked",
  "final_response_prompt_version": "v1",
  "final_response_attempts": 1,
  "final_response_error": null
}
```

5. 如果最终调用为空或失败：

```text
forced_model_response
  -> forced_model_retry
  -> latest_noncontrol_thought
  -> missing
```

注意：fallback 时保留 `response_source=fallback_thought`，不能伪装成 final response。

### 优点

- 不修改 SWE-agent core。
- 可以离线补跑已有 240 条轨迹，只调用模型，不需要重新拉镜像或执行代码。
- base 和 posttrain 使用完全相同的 final prompt。
- 可以把 coverage、direct/forced/fallback/missing 分开报告。

### 缺点

- final response 发生在 agent 进程结束之后，不是原 SWE-agent 轨迹的一部分。
- 需要在最终输出 sidecar 中明确它是由后处理 phase 生成的。

## 4. 更完整的 core 集成

若要把 final response 变成 agent 原生行为，在 `DefaultAgent` 增加：

```python
class FinalResponseConfig(BaseModel):
    enabled: bool = True
    reserve_calls: int = 2
    max_attempts: int = 2
    max_output_tokens: int = 1024
    temperature: float = 0.0
    recent_steps: int = 12
    fallback_to_last_thought: bool = True
```

触发条件：

1. 模型选择了 `submit`；
2. `api_calls >= per_instance_call_limit - reserve_calls`；
3. 剩余执行时间不足；
4. context/API error 发生后，但 compact context 仍可发送；
5. agent 主动 `finish`/`exit`。

处理流程：

```text
停止执行新工具
  -> 冻结 patch 和最近观察
  -> 无 tools 的 final_response 调用
  -> 非空校验
  -> 保存最终回答
  -> 执行 patch autosubmission
  -> done
```

推荐在 `DefaultAgent.run` 的循环中，在普通 `step` 前检查剩余预算。
不要等 `_update_stats()` 抛 cost limit 后再尝试，因为那时最后一次调用预算已经被消耗。

## 5. review_on_submit 的处理

regression 不应使用 `review_on_submit_m`。原因是：

- 它会制造第二次 submit；
- 第二次 submit 的 thought 是复审过程，不是用户回答；
- 它额外消耗调用预算；
- posttrain 有 56 条轨迹因此出现两个 submit。

建议 regression 配置不要继承 `default.yaml` 的该 bundle，而是使用一个专用的
`regression_sweagent.yaml`：

```yaml
agent:
  tools:
    bundles:
      - path: tools/registry
      - path: tools/edit_anthropic
    # no review_on_submit_m
```

## 6. 验收指标

每次运行至少记录：

- `final_response_coverage`
- `final_response_attempts`
- `final_response_empty_rate`
- `final_response_source`
- `fallback_rate`
- `missing_rate`
- response 字符数分布
- direct/forced/fallback 三组各自的 hit 与 strict hit

主要指标仍应同时给出：

- forced final response hit；
- 全 response（forced + fallback）hit；
- task accuracy / patch pass rate；
- fallback 是否改变 paired 比较结论。

## 7. 最小验证顺序

1. 用 mock model 测：submit 后一定执行 final response 阶段。
2. 用 mock model 测：达到 `limit - reserve_calls` 时不再执行工具。
3. 用已有轨迹离线补 final response，检查 10 条，不重跑环境。
4. GPU 恢复后跑 2 条 Qwen3-Coder 任务。
5. 两条都满足 forced response 后再扩大到 30 条。

## 8. 结论

最稳妥的近期方案不是继续修改 thought 提取规则，而是：

**agent 正常执行 + 独立无工具 final_response pass + 明确 fallback。**

它既能为缺失 response 的 trajectory 补出稳定文本，也能避免二次 review submit、
预算耗尽和中途 thought 混入最终水印载体。

## 9. 第一版实现状态

已新增：

- `SWE-smith/scripts/response_harness.py`
  - 只用 `problem + trajectory + patch` 生成 final response；
  - 不传 tools；
  - 失败时只返回 `failed/missing`，绝不自行回退；
  - detection-side selector 才允许回退到最后一个非控制 thought。
- `SWE-smith/scripts/run_response_harness_api_smoke.py`
  - 可直接读取已有 trajectory；
  - 用 API 模型补 final response；
  - 不重跑 agent，不需要 GPU。
- `SWE-smith/tests/test_response_harness.py`
  - 验证 harness 失败不会自动 fallback；
  - 验证 detector 优先 final response；
  - 验证 detector 可显式启用/关闭 thought fallback。

原 harness 保持不变：

- SWE-agent core 未修改；
- `run_swegym_watermark_regression.py` 默认 `SWEGYM_RESPONSE_HARNESS_MODE=legacy`；
- 只有显式设置 `SWEGYM_RESPONSE_HARNESS_MODE=completion` 才启用新路径。

新路径相关环境变量：

```text
SWEGYM_RESPONSE_HARNESS_MODE=completion
SWEGYM_FINAL_RESPONSE_ENDPOINT=...
SWEGYM_FINAL_RESPONSE_MODEL=...
SWEGYM_FINAL_RESPONSE_API_KEY_ENV=...
SWEGYM_FINAL_RESPONSE_MAX_TOKENS=1200
SWEGYM_FINAL_RESPONSE_ATTEMPTS=2
SWEGYM_DETECTION_ALLOW_FALLBACK=1
```

## 10. API 模型 smoke 结果

实验对象是 5 条已有 posttrain 轨迹：

1. `Project-MONAI__MONAI-2645`
2. `Project-MONAI__MONAI-907`
3. `python__mypy-15155`
4. `dask__dask-10972`
5. `getmoto__moto-4972`

使用仓库当前可访问的 API 模型：

- `deepseek-flash`
- `deepseek-v4-pro`

结果：

| 模型 | API 成功 | summary-like | detector fallback |
| --- | ---: | ---: | ---: |
| deepseek-flash | 5/5 | 5/5 | 0 |
| deepseek-v4-pro | 5/5 | 5/5 | 0 |

人工核对结果：

- `MONAI-2645`：正确描述 `RandBiasField` 的 `np.exp` 修复，并说明实际验证和未跑测试。
- `MONAI-907`：正确描述 scan interval 最小值为 1，并指出完整测试未运行。
- `mypy-15155`：正确识别实际 patch 是三处 defensive guard，与改造数据集中的描述不同，并说明原 crash 未复现。
- `dask-10972`：正确识别 patch 修改了 test 文件且 UTF-16 复现仍失败，没有强行声称成功。
- `moto-4972`：正确识别 patch 没有解决 `InvalidParameterException`，并说明最终由 cost limit 退出。

因此，新 final-response harness 达到了预期：

- 能稳定产出自然语言终止回答；
- 不调用工具；
- 能区分成功和失败；
- 不会掩盖实际轨迹中的错误；
- harness 本身不 fallback；
- 只有检测端在 final response 缺失时才使用 thought fallback。

OpenAI API 在本次容器中被网络拒绝，`api.openai.com:443` 无法连接，因此 `gpt-4.1-mini`
本次未完成在线验证；代码已支持该 OpenAI-compatible 配置。
