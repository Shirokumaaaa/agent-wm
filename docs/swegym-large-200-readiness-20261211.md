# SWE-Gym 200-task large experiment readiness

日期：2026-12-11

## 已完成

### 数据与清理

- 正式实验载体数更新为 200。
- 200 个 record ID、instance ID 和镜像名已固定：
  - `artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1/record-ids.txt`
  - `artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1/candidates.jsonl`
  - `artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1/images.json`
  - `artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1/summary.json`
- 200 条来自历史 pilot 的最终 200-task 集合，200 个唯一 task、200 个唯一 source row、200 个唯一镜像。
- 旧水印输出和旧派生训练集已移到：
  `agentwm/archive/old-watermark-artifacts-20261211/`
- 原始数据、候选输入、base model、历史审计报告和旧模型权重未删除。

### Response 协议

- 原始 491 条轨迹：直接 response 200，回退一条 assistant 后 489/491 有 response。
- 旧 240 条 regression 轨迹：160/240 无终止 response。
- 旧 regression 中 220/239 个可评分结果存在 response 提取问题，所有 17 个 strict hit 均位于存疑文本。
- harness final-response pass 与 detection fallback 已分离实现。
- DeepSeek Flash 和 DeepSeek V4 Pro 在 5 条已有轨迹上完成 10/10 API smoke，全部生成 summary-like 文本，未触发 detector fallback。

### 镜像

- 200 个镜像 manifest 全部可经 `docker.1ms.run` 获取。
- 逐镜像压缩大小合计约 483.2GiB。
- 去重后 647 个 layer，合计约 290.9GiB。
- 单镜像约 0.96–7.62GiB。
- 已生成 16 个滚动预取批次，单批最多约 39.5GiB：
  `large-200-v1/prefetch-batches.json`

## 当前阻塞

1. **没有 Docker CLI 和 socket**
   - 当前容器不能执行 `docker pull`。
   - 预取脚本已验证：会明确返回 “没有 docker CLI”。
   - 需要切换到具备 Docker daemon 的宿主机/GPU 环境。

2. **Docker 存储空间不足**
   - 当前 `/root/autodl-tmp` 可用约 184GiB。
   - 200 镜像的唯一压缩 layer 已约 291GiB，尚未计入解压后的 image/container 层。
   - 不能全量常驻，只能滚动缓存，或增加数据盘后修改 Docker `data-root`。

3. **vLLM runtime 缺失**
   - `swesmith-local/envs/vllm` 当前不存在。
   - 需要恢复与 Qwen3-Coder 兼容的 vLLM + CUDA 环境。

4. **当前无 GPU**
   - `/dev/nvidia*` 不存在。
   - 仅能整理数据、镜像和协议，不能跑 Qwen。

## 启动前必须冻结的设计

### 1. 训练集与标记比例

论文草稿提议 marked fraction `rho = 10%`。但 200 条全部作为水印载体时：

- 200 marked + 291 clean = 491 条，`rho = 40.7%`；
- 200 marked + 200 matched clean = 400 条，`rho = 50%`。

因此必须在以下方案中选择，并同步修改论文：

1. 接受 SWE-Gym pilot 的 `rho=40.7%`；
2. 增加 clean corpus 以维持 10%；
3. 将“200 个任务作为载体”解释为 challenge set，而不是训练集规模。

### 2. Clean/watermarked 配对方式

需要明确每个任务的训练样本：

- 只保留 watermarked variant；
- 同时保留 original/clean 和 watermarked；
- 或者在不同实验组分别训练。

主实验建议保持同任务同上下文，只替换终态 response，避免 action、patch、observation 同时变化。

### 3. Seen 与 held-out split

旧 pilot 在训练载体相同任务上做回归，只能说明“同任务记忆/迁移”。论文要求 unseen task family 的 model audit。

正式实验至少需要：

- 200 个 training carrier tasks；
- 独立 calibration tasks；
- 独立 held-out challenge tasks；
- clean-model null controls；
- 按 task family 和 repository 分组切分，避免近重复泄漏。

### 4. 水印参数

当前文档存在三个不同设置：

- 历史 pilot：8-bit `01010101`；
- TODO：计划改为 16-bit，两平面 `+-`；
- 论文草稿：`L=32`、`P=2^32`。

启动训练前必须冻结唯一的 `L`、`P`、`M`、target signs、margin 和 query routing。

### 5. Response 指标口径

必须同时报告：

- `harness_final_response`；
- `detector_fallback_last_thought`；
- `missing`；
- direct/fallback 各自 hit；
- merged hit；
- task Pass@1 与 response coverage。

不能只报告 merged hit，否则无法判断提升来自水印还是 fallback 文本分布。

### 6. 训练配置

论文建议 LoRA rank 64、scale 128、dropout 0.05、lr 2e-5、effective batch 16、context 8192。需要在正式运行前冻结：

- 实际 context budget；
- LoRA target modules；
- epoch 数与 checkpoint 选择；
- Qwen chat template 和 tool schema；
- 有效 batch 与显存峰值；
- 训练结束 checkpoint，而不是按检测结果挑选。

## 推荐执行顺序

1. 冻结 200-task train/calibration/held-out 划分。
2. 冻结水印参数和 clean/watermarked 数据构造。
3. 按新 response 标准生成 200 条水印载体。
4. 对生成结果做直接 response coverage、fallback coverage 和人工抽检。
5. 构造训练快照并核对逐条 source row/message span。
6. 在 Docker 环境预取 batch 1，跑 2 条 Qwen smoke。
7. 跑 30 条 agent + finalizer + detector 验证。
8. 冻结后跑 200 条主实验和独立 held-out audit。
9. 最后再做删除、改写、数据集混合、对比方法和参数消融。

## 镜像预取命令

在有 Docker daemon 的机器上：

```bash
python SWE-smith/scripts/prefetch_swegym_images.py \
  --run artifacts/swegym-qwen3-coder-30b-pilot/large-200-v1 \
  --batch-index 1 \
  --workers 2 \
  --timeout 5400 \
  --disk-path /path/to/docker-storage \
  --min-free-gb 40 \
  --mirror docker.1ms.run
```

跑完一批并确认镜像已经进入持久化 cache 后，再进入下一批。不要在磁盘不足时无限等待。
