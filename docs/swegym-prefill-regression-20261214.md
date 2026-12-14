# SWE-Gym prefill regression

日期：2026-12-14

## 冻结的协议

### 训练

全量 SWE-Gym 轨迹继续用于 SFT。训练数据、action/patch/observation 和原有
LoRA 训练配置均不因本协议改变。

### 水印回归

回归不再启动 Docker、ROOTFS 或 SWE-agent 环境。

对每条原始轨迹：

```text
messages[:response_span.message_index]
  -> 添加无工具 final-response 指令
  -> Chat Completions 生成 response
  -> 保存到标准 response 字段
  -> 独立进行水印检测
```

目标 response 之后的原始消息不会进入 prompt，包括后续的 `continue` 用户消息和
`finish` 工具调用。

200 条原始轨迹的边界统计：

- 目标位置全部是 assistant 消息；
- 前缀消息数中位数为 33；
- 前缀字符数中位数约 5.2 万；
- 前缀字符数 P90 约 10 万；
- 最大前缀约 19.7 万字符，低于 Qwen 128k-token 服务配置。

## 入口

```bash
python SWE-smith/scripts/swegym_prefill_regression.py \
  --candidates artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1/candidates.jsonl \
  --output-dir artifacts/swegym-qwen3-coder-30b-pilot/prefill-regression-large-200 \
  --endpoint http://127.0.0.1:8012/v1/chat/completions \
  --model qwen3-coder-30b-h100-watermarked \
  --api-key-env SWEGYM_QWEN_API_KEY \
  --workers 4
```

base 和 posttrain 使用完全相同的 prefix、instruction、采样参数和最大输出长度。
模型调用禁用 tools，并要求只返回自然语言最终回答。

`responses.jsonl` 直接包含：

- `problem_statement`
- `response`
- `response_source=prefill_model_response`
- `original_response`
- `target_message_index`
- `prefix_message_count`
- `prefix_characters`
- `usage`
- `finish_reason`

因此可以直接交给 `watermark-pipeline semantic-detect`。

## 可行性 smoke

DeepSeek Flash 在 `Project-MONAI__MONAI-4745` 上完成 1/1 成功调用：

- 输入 64 条前缀消息；
- 前缀约 71,333 字符、18,858 prompt tokens；
- 输出 1,440 字符最终回答；
- 无 tools；
- 无 Docker；
- 一次成功，finish_reason=`stop`。

生成结果正确描述了 `ConcatItemsD` 对 `MetaTensor` 的修复、实际运行过的验证，
以及未运行完整测试套件的限制。

## 不评测的部分

本协议只生成用于水印检测的最终 response，不评价模型重新解决任务的能力。

- 不生成新 patch；
- 不执行 FAIL_TO_PASS/PASS_TO_PASS；
- 不计算新的 Pass@1；
- 不改变已保存的 base/adapter 参数。

模型解决问题能力应在后续独立 benchmark 中测评。

## 镜像任务状态

由于水印回归不再需要 Docker/ROOTFS，200 镜像预取已停止。停止时已完成
13/200 个镜像和约 21.77 GiB 去重 OCI 数据；这些数据保留，不影响训练或新的
prefill 回归协议。
