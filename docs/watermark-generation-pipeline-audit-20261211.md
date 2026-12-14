# 水印改造 Pipeline 审计

日期：2026-12-11

## 审计对象

- `watermark-pipeline/src/watermark_pipeline/core/swegym_continuation.py`
- `SWE-smith/scripts/run_swegym_operator_search.py`
- `watermark-pipeline/src/watermark_pipeline/core/detection/semantic_hyperplane.py`
- `watermark-pipeline/src/watermark_pipeline/core/embeddings/bge.py`
- `watermark-pipeline/src/watermark_pipeline/core/response_rewriter.py`

## 与 pilot 一致的部分

以下核心算法一致：

1. 使用完整 problem statement 的 BGE-small-en-v1.5 384 维向量。
2. query embedding 按小端 float32 序列化，经 HMAC-SHA256 选择水印位。
3. 每个 bit 位置由秘密密钥和位置派生 0..P-1 的 code。
4. code 经 HMAC + NumPy PCG64 生成多个 384 维高斯法向量。
5. response 按句子编码，逐句投影后取算术平均。
6. 两平面目标符号为有序 `+-`。
7. strict hit 要求两个目标方向的最小 margin ≥ 0.02。
8. continuation 路径对候选句子先做单句符号过滤，再用 tanh 水印分数、重复度、语义相似度和新词比例做 softmax 抽样。

这些部分可以作为新实验的算法核心继续使用。

## 不一致或不可直接复用

### 1. 仍然是 8-bit

当前代码和配置使用：

```text
WATERMARK_MESSAGE = "01010101"
```

正式实验要求 16-bit。所有新生成配置必须改为 16 位消息，例如：

```text
0101010101010101
```

“扩展为 16 位”不仅是把字符串变长，还会改变：

- bit position 取值范围；
- query HMAC 取模结果；
- 每个任务选中的 code；
- 对应超平面；
- 全部 baseline / watermarked response 的 score。

所以旧的 8-bit 结果不能和新 16-bit 结果混用。

### 2. continuation harness 仍限制最多 30 条

`run_swegym_continuation()`：

```python
if not 1 <= limit <= 30:
    raise ValueError(...)
```

这与 200-task 正式实验不符。

### 3. continuation 依赖旧 pilot 的 `results.jsonl`

当前入口从旧 pilot 读取：

- `previous[record_id]["original_response"]`
- `previous[...]["before"]["selected_index"]`
- `previous[...]["before"]["encoded_code"]`

它本质上是“对旧 pilot 的 200 条已评分结果扩展”，不能直接面向新 `large-200-v1/candidates.jsonl` 从头生成。

### 4. operator-search 依赖已归档的旧批次

`run_swegym_operator_search.py` 的 `BATCH_SOURCES` 指向旧 continuation 批次。
这些目录已在 2026-12-11 被归档，因此该入口当前不能作为正式生成器运行。

同时它只选择旧 200 条中的 36 条 miss，不是在 200 条上重新生成。

### 5. fidelity judge 默认走不可访问的 OpenAI

operator-search 使用：

- generator：`deepseek-flash`
- fidelity judge：`gpt-4.1-mini`

当前网络无法连接 `api.openai.com`。正式实验应改为可访问的 API 模型，例如：

- generator：`deepseek-flash`
- judge：`deepseek-v4-pro`

或提供一个显式可配置的 judge profile，并在 preflight 失败时停止。

### 6. 旧脚本路径仍指向 `/data1/home/cky`

部分 artifact 脚本仍使用 `/data1/home/cky/agentwm/...`。当前迁移后的路径是
`/root/autodl-tmp/agentwm/...`。

`swegym_continuation.py` 本身路径较新，但调用它的旧 runner 仍硬编码旧路径。

### 7. 正式 response carrier 尚未接入生成入口

新的 response harness 已实现：

- harness 生成终止 response；
- 检测缺失时才 fallback。

但当前 continuation 入口仍读取旧 pilot 的 `original_response`。新的 200-task 正式运行应先：

```text
original trajectory
  -> harness final response
  -> score baseline
  -> continuation/rewrite
  -> strict sign + margin acceptance
  -> replace terminal response
```

## 性能审计

### continuation 路径

优点：

- 每轮一次 API 请求取回最多 64 个候选句；
- 64 个候选句一次性编码；
- 整段 response 的均值通过拼接候选 embedding 更新，不需要重新编码全部 response。

缺点：

- `run_swegym_continuation` 固定 `ThreadPoolExecutor(max_workers=1)`；
- 达到 `max_new_sentences` 前不会根据当前 strict hit 提前停止；
- 不同 record 之间没有批量 BGE；
- 每个任务独立调用 API，无法与下一个任务预取并行。

### operator-search 路径

主要低效点：

- 每个候选都调用 `score_text()`，重新分句并编码整段 response；
- 48 个候选/record 时，重复计算大量未变化的句子；
- 每个候选都要调用 fidelity judge；
- 当前依赖旧结果文件和不可访问的 OpenAI。

因此新 200-task 正式实验应优先复用 continuation 的句子级增量算法，而不是
operator-search 的全段重编码路径。

## BGE-small CPU 部署结论

CPU 完全可部署。已验证 Qdrant 的 `BAAI/bge-small-en-v1.5` ONNX 版本：

- 模型大小约 67MiB；
- 输出 384 维单位向量；
- 原生 tokenizer 支持 512-token 截断；
- 不需要 GPU。

代码已在 `BGEEncoder` 中加入 `fastembed` CPU 后端：

- CPU 默认优先 ONNX Runtime；
- GPU 仍可使用 SentenceTransformers；
- 支持 `WATERMARK_BGE_THREADS` 和 `WATERMARK_BGE_BATCH_SIZE`。

当前无卡容器的实际资源只有：

- 0.5 CPU core；
- 2GiB cgroup memory。

在这个受限环境下实测 batch=1：

- 17.5 sentences/s；
- 57.2 ms/sentence；
- 200 response 的中位句子数为 14；
- 若每任务 48 个候选，约 134,400 个句子 embedding；
- 当前 0.5 CPU 环境约需 2.13 小时。

目标机器为 25 vCPU。假设批处理和线程扩展正常，预计 BGE 计算约 5–15 分钟。
相对 LLM 候选生成、fidelity judge 和代码执行，BGE CPU 不会成为主瓶颈。

## 正式 200-task 生成器需要修改的内容

1. 新建独立入口，不再改动旧 pilot runner。
2. 输入固定为 `large-200-v1/candidates.jsonl`。
3. watermark message 固定为 16-bit。
4. 每任务先通过 response harness 得到最终 response。
5. 使用 continuation 算法从最终 response 构造 watermarked response。
6. 接受条件固定为 sign `+-` 且 weakest target margin ≥ 0.02。
7. 记录 baseline、watermarked、sentence spans、projections、margins、API usage 和响应来源。
8. 失败轨迹必须保留原因，不能把未达标 response 混入训练集。
9. clean 与 watermarked 使用同一 task、同一 patch、同一上下文，只替换终态 response。
10. 生成后进行 30 条人工/自动保真检查，再跑 200 条。

## 结论

现有 pipeline 的核心数学实现与 pilot 一致，但不能原样用于新的正式实验。

必须完成的核心修改是：

- 8-bit -> 16-bit；
- 旧 pilot 结果依赖 -> 从 200-task 新入口直接生成；
- 旧 thought response -> harness final response；
- 旧 OpenAI judge -> 当前可用 API judge；
- 单 worker -> API 执行与 BGE 计算解耦；
- 全段重复 embedding -> 增量/批量 embedding。
