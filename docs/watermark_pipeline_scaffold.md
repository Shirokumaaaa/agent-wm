# watermark-pipeline 插件化 Scaffold

## 目标与边界

`watermark-pipeline` 是唯一需要安装和启动的工程。它负责读取任务、调度模型与 harness、收集运行产物、计算检测结果并生成报告。SWE-agent、SWE-smith 不作为核心 Python 依赖；用户提供任务产物、harness 命令或接口、模型 endpoint 和运行环境，由 pipeline 内的插件统一适配。

后续任务域不局限于软件工程。computer-use 等新领域应通过新增任务来源、harness、环境和 key builder 插件接入；key builder 从运行产物中提取可观测结果，并与 problem key 组合成检测 key。核心检测代码不绑定 repo、patch 或 SWE 工具。

## 核心输入与输出

### 输入

1. **模型接口**：可调用的模型 endpoint 或模型后端配置。Harness 通过标准模型绑定拿到推理入口和参数。
2. **Harness 接口**：用户提供的 harness 命令、服务或运行环境。对应插件负责把统一执行请求转换成该 harness 接受的参数，并把输出转换成通用运行产物。
3. **Problem 文件**：由任务来源插件读取。插件保留源格式字段，并转换成通用任务记录；harness 插件负责适配目标 harness 的 problem 格式。
4. **Problem key**：用于选择当前任务的水印位。优先从 problem 文件读取；如缺失，必须指定 key resolver 插件，否则 preflight 失败，不静默猜测。
5. **水印参数**：水印 message、密钥引用、各阶段哈希模数、目标余数和运行配置。密钥通过环境变量或 secret store 引用，不放在明文配置和模型输入中。

### 输出

1. **检测准确率与结论**：逐任务 hit 状态、有效运行覆盖率、条件命中率、端到端命中率、随机基线对比及最终结论。
2. **检测证据**：保存参与计算的派生 key 值和中间结果，例如 problem key、选择的 message index、编码值、规范化 outcome/key material 和 predicate 余数。原始秘密密钥只保存引用或标识，不写入报告。
3. **运行产物**：保留 harness 轨迹、原始输出和提取后的 outcome，具体格式由插件决定。

输出目录采用用户给出的命名模式：

```text
runs/1024-1-{harness_name}-{model_name}/
├── manifest.json
├── run_artifacts.jsonl
├── trigger_results.jsonl
├── key_evidence.jsonl
├── summary.json
├── report.md
└── trajectories/{task_id}/...
```

目录名中的 `1024-1` 是用户指定的实验标识；可在模板中使用 `{date}`、`{harness_name}` 和 `{model_name}`。harness 和 model 名称会转义成合法路径片段。`run_artifacts.jsonl` 保存任务记录和相对 artifact 引用，供离线 `detect` 重算；逐任务检测文件保留派生 key 值，汇总文件给出分母、触发率和结论。

## 插件化边界

所有外部能力都实现 `plugin_api/interfaces.py` 中对应的 Protocol，并提供 `PluginDescriptor`。配置通过 `category`、`id` 和 `factory = "module.path:create"` 选择插件；registry 按需加载。Preflight 检查配置、插件 API 版本、必需方法和插件支持的任务类型。新增插件只需新增实现模块和配置项，不修改核心调度与检测逻辑。

| 插件类别 | 统一职责 | 当前/预留插件 |
|---|---|---|
| `task_sources` | 读取 problem 文件并产出通用任务记录 | JSONL、SWE-smith 导出文件、未来 computer-use 任务 |
| `model_backends` | 解析模型 endpoint、凭据引用和生成参数 | OpenAI-compatible endpoint、本地推理服务 |
| `harnesses` | 执行统一请求并返回通用运行产物 | 通用命令、SWE-agent 命令、未来 computer-use harness |
| `environments` | 准备与回收隔离运行环境 | 用户提供的 Docker 镜像；未来浏览器/桌面环境 |
| `problem_key_resolvers` | 从任务记录取得 problem key | payload 字段读取；缺少 key 且未配置 resolver 时失败 |
| `key_builders` | 从运行产物提取可观测结果，并与 problem key 组合成统一检测 key | problem + patch、规范化 action chain；未来截图或 UI 状态 |

核心只依赖通用记录：`TaskRecord` 的 `payload` 保留领域原生字段，`RunArtifact` 以 artifact refs 表示轨迹、日志和输出；key builder 读取所需 artifact 和 problem key，直接产出 `KeyMaterial`。SWE 任务的 repo/commit 放在 payload 中；computer-use 任务可放 URL、初始页面或设备配置，不需要改 `TaskRecord`。

SWE-smith 插件只解析用户提供的产物，不导入 SWE-smith。SWE-agent 插件只调用用户提供的命令或服务，不导入 SWE-agent。类似地，Docker 插件调用用户环境中的 Docker CLI，不要求安装 Docker SDK。

## 检测计算步骤

当前算法的具体参数见 [方法文档](trajectory_watermark_method.md)。核心检测保持三步：

1. 从 `problem_key` 和密钥选择水印 message index，并得到对应编码；Problem key 缺失时由 resolver 补齐，或在 preflight 时报错。
2. key builder 从运行产物提取并规范化结果，将其与 problem key 编码为 `KeyMaterial`，再由 predicate 执行单样本哈希判定。当前首选 builder 是 problem + patch；中间 action chain 可替换接入。
3. 汇总有效样本的命中数和命中率，同时报告全部 triggers 上的端到端命中率、harness 有效率，并与 `1 / detection_modulus` 随机基线比较，生成水印结论。

检测核心不假设 outcome 一定是 patch；patch 是当前 SWE key builder 使用的一种结果。computer-use builder 可以使用屏幕状态或动作链，检测器仍消费同一类 `KeyMaterial`。

## 语义超平面实验路径

语义超平面实验通过独立的 `semantic-watermark` 和 `semantic-detect` 命令运行，不替换上面的 `run` / `detect` 头尾 patch 哈希路径。它从 JSON/JSONL 输入读取 problem/query 与 response；可直接处理 pipeline 的 `run_artifacts.jsonl`，从 `task.payload.problem_statement` 取 query，并从 `run_artifact.artifact_refs.trajectory` 指向的 `.traj` 读取最终 `trajectory[-1].response`。

该路径使用 `core/detection/semantic_hyperplane.py` 生成秘密编码、按 query embedding 选码、派生有序超平面，并以逐句投影的平均值判定 response。`core/embeddings/bge.py` 提供可选 BGE embedding，`core/sentence_segmentation.py` 负责分句，`core/response_rewriter.py` 在 `semantic-watermark` 阶段调用配置的 OpenAI-compatible endpoint 为缺口最大的句子生成候选；候选只有在实际 embedding 分数改善整体目标缺口时才会被接受。最多改写 10 轮，仍未达到目标区间的轨迹不会进入水印输出集，并在报告中标记为 rejected。检测命中由句子平均投影得到的有序目标符号决定，最小间隔只用于生成阶段筛选。代码与示例配置见 `watermark-pipeline/configs/semantic_hyperplane.example.toml`，该路径的安装与运行说明见 `watermark-pipeline/README.md`。

语义实验的 NumPy 与 Sentence Transformers 依赖放在 `semantic` optional extra 中。旧 CLI 延迟加载这条路径，因此原有 patch 哈希 `run` / `detect` 不要求安装 embedding 依赖。

## Scaffold 目录结构

```text
watermark-pipeline/
├── README.md
├── pyproject.toml
├── configs/
│   └── detect.example.toml
└── src/watermark_pipeline/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py
    ├── core/
    │   ├── __init__.py
    │   ├── contracts.py
    │   ├── config.py
    │   ├── registry.py
    │   ├── orchestrator.py
    │   ├── execution.py
    │   ├── detection/
    │   │   ├── __init__.py
    │   │   ├── bit_selection.py
    │   │   ├── predicate.py
    │   │   ├── semantic_hyperplane.py
    │   │   └── aggregate.py
    │   ├── embeddings/
    │   │   └── bge.py
    │   ├── semantic_pipeline.py
    │   ├── semantic_records.py
    │   ├── sentence_segmentation.py
    │   ├── response_rewriter.py
    │   └── reporting/
    │       ├── __init__.py
    │       └── report.py
    ├── plugin_api/
    │   ├── __init__.py
    │   └── interfaces.py
    └── plugins/
        ├── __init__.py
        ├── task_sources/
        │   ├── __init__.py
        │   ├── jsonl.py
        │   └── swesmith.py
        ├── model_backends/
        │   ├── __init__.py
        │   └── openai_compatible.py
        ├── harnesses/
        │   ├── __init__.py
        │   ├── command.py
        │   └── sweagent.py
        ├── environments/
        │   ├── __init__.py
        │   └── docker_cli.py
        ├── problem_key_resolvers/
        │   ├── __init__.py
        │   └── payload_field.py
        └── key_builders/
            ├── __init__.py
            ├── problem_patch.py
            └── action_chain.py
```

### 文件职责

| 文件/模块 | 职责 |
|---|---|
| `core/contracts.py` | 定义领域无关的任务、模型、环境、插件描述符、运行产物、key material 和检测参数。 |
| `core/registry.py` | 按插件类别和 factory 引用加载实现；不导入 SWE-agent/SWE-smith。 |
| `core/orchestrator.py` | 组装配置选中的插件，调度执行或离线检测。 |
| `core/execution.py` | 管理执行生命周期、运行状态和 artifacts。 |
| `core/detection/bit_selection.py` | 旧 patch 哈希路径根据 problem key 选择水印位。 |
| `core/detection/semantic_hyperplane.py` | 语义超平面路径的秘密编码、query 选码、法向量派生和逐句平均投影判定。 |
| `core/embeddings/bge.py` | 语义路径的可选 BGE sentence embedding。 |
| `core/semantic_pipeline.py` | `semantic-watermark` / `semantic-detect` 的 JSON/JSONL 工作流。 |
| `core/semantic_records.py` | 语义工作流的记录字段读取、轨迹 response 提取和 JSONL 输出。 |
| `core/sentence_segmentation.py` | 将 response 拆成可投影的句子片段，并保留原文替换位置。 |
| `core/response_rewriter.py` | 语义水印生成时的 OpenAI-compatible 句子候选改写请求。 |
| `core/detection/predicate.py` | 对插件输出的 `KeyMaterial` 做单样本命中判定。 |
| `core/detection/aggregate.py` | 汇总覆盖率、触发率、随机基线和统计量。 |
| `plugin_api/interfaces.py` | 任务源、模型后端、harness、环境、problem key 和 key builder 的协议。 |
| `plugins/task_sources/*` | 任务文件适配器；将 Smith 或其他来源转成 `TaskRecord`。 |
| `plugins/model_backends/*` | 模型 endpoint 适配器；提供标准 `ModelBinding`。 |
| `plugins/harnesses/*` | 将统一执行请求映射到外部 harness 命令/服务，并归一化运行状态。 |
| `plugins/environments/*` | 环境准备和清理，例如 Docker image、挂载和隔离工作目录。 |
| `plugins/problem_key_resolvers/*` | 从任务 payload 获取或计算 problem key。 |
| `plugins/key_builders/*` | 从 trajectory / output 提取并规范化可观测结果，与 problem key 组合为统一 `KeyMaterial`。 |
| `cli.py`、`core/config.py` | 命令行入口和 TOML 配置加载/校验。 |

## 阶段进度

插件目录和 Protocol 边界按 `core / plugin_api / plugins` 分层。第一阶段已接入原生 SWE-agent：`plugins/harnesses/sweagent.py` 调用用户提供的 `sweagent run-batch --config <runtime-yaml>`，不导入 SWE-agent 或 SWE-smith 的 Python API。

适配器把通用任务记录转换为 SWE-agent `InstancesFromFile` 使用的 `SimpleBatchInstance` 字段（`instance_id`、`problem_statement`、`image_name`、`repo_name`、`base_commit`、`extra_fields`），同时保留原生 deployment 设置和可选过滤参数。模型名、endpoint 和凭据环境变量通过 `ModelBinding` 映射到原生 `agent.model` 字段；明文 API key 会被拒绝。运行配置写入本次输出目录，不改用户提供的基础配置。

每个任务完成后校验 `run_batch_exit_statuses.yaml`、`<id>/<id>.traj` 的身份和退出状态，并登记可选 `<id>.patch`、stdout 和 stderr。批次 status 覆盖、重复/多余 ID、损坏轨迹等问题会写入 `trajectories/batch_validation.json` 和逐任务 `RunArtifact`。

容器启动仍由 SWE-agent/SWE-ReX 原生负责。Docker environment 插件只把选中的镜像和 deployment 参数传给 harness，不自行维护容器生命周期。若用户提供的镜像没有 `swerex-remote`，SWE-agent 会尝试在容器内安装 SWE-ReX；此时容器需能访问包源，或在原生 SWE-agent YAML 的 `instances.deployment.docker_args` 中配置宿主代理。已有 SWE-smith 镜像 smoke 验证了 `host.docker.internal:host-gateway` 与宿主 `17895` 代理的配置方式。镜像若已含合适 Python，可以用原生 `python_standalone_dir: ""` 跳过额外的 standalone Python 镜像准备。

第二阶段已接入 JSON/JSONL 任务导入：支持 JSON 数组、单对象、常见 records envelope、JSONL 和显式多文件列表；原始字段完整保存在 `TaskRecord.payload`，导入器校验 ID、记录格式和跨文件重复 ID。SWE-smith 适配器默认读取 `instance_id`，并要求可供 SWE-agent 执行的非空 `problem_statement`；`repo`、`patch`、测试列表等仍作为原生元数据保留。导入不自动把 SWE-smith 的 `repo` 映射成 SWE-agent `repo_name`，该字段的运行时含义由 harness/environment 配置决定。CLI 的 `import-tasks` 可单独生成保留原生字段的 JSONL 任务包；在线 run 和离线 detect 已由 orchestrator 组装。

第三阶段已接入 OpenAI-compatible model backend：将 model name、HTTP(S) base URL、可选 API key 环境变量名和模型选项转换为 `ModelBinding`，不依赖 OpenAI SDK，也不在 backend 内主动发请求。SWE-agent harness 通过 `model_fields` 将 binding 写入原生 `agent.model`；未配置 API key 环境变量时会清除基础 YAML 中继承的 `api_key`，避免误用旧凭据。endpoint 可达性仍需在模型服务配置后通过运行时 smoke 确认。

第四阶段已实现头尾检测核心：`plugins/key_builders/problem_patch.py` 从 `RunArtifact.artifact_refs["patch"]` 读取 SWE-agent patch，统一换行并固定一个结尾换行，再将 patch 与 problem key 用带版本号的 canonical JSON 编码为 `KeyMaterial`。提取和 key 组合由同一个 builder 完成；缺失/空 patch 标为不可用，不会作为哈希命中样本。

第五阶段已实现哈希判定与统计报告：SHA-256 使用八字节长度前缀及独立 hash domain；`K`、`K1`、`K2` 分别从密钥环境变量引用读取。检测输出包括逐任务位选择、编码、谓词余数和 hit 状态；不额外计算 patch/key 指纹。汇总提供有效覆盖率、条件/端到端触发率、Wilson 95% 区间，以及相对 `1 / detection_modulus` 均匀随机基线的单侧二项检验。报告模块写 `summary.json`、`trigger_results.jsonl`、`key_evidence.jsonl`、`report.md` 和可选 `manifest.json`。

problem-key resolver、Docker environment plugin、配置 preflight，以及在线 `run`/离线 `detect` orchestration 已接入。启动实验前仍需准备 config 中的本地路径、可用的模型 endpoint、Docker 镜像和密钥环境变量；本轮没有启动模型或 Docker 任务，完整 pipeline 的运行时 smoke 仍待执行。

第六阶段已增加独立的语义超平面实验工作流：支持从 run artifact 读取最终 response、逐句 embedding 与平均投影判定、按目标缺口排序并通过候选评分闭环改写，最多 10 轮；仍未达标的轨迹从水印输出集中剔除并记录为 rejected。该路径的 BGE 模型与 prompt endpoint 尚未下载或调用，运行前需要安装 `.[semantic]`、配置实际模型 endpoint 与输入路径。

原 `watermark-pipeline/runs/` 历史轨迹与实验产物保留原位。
