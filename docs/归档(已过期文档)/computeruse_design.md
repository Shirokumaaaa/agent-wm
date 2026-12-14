
你现在是一名负责 AI Computer-Use Agent、任务合成系统和多模态训练数据工程的高级研究工程师。

请直接开始检查环境、部署项目和实施必要的代码修改，不要仅仅给出方案。目标是建立一条可以在 Ubuntu Headless 服务器上运行的 Computer-Use 训练轨迹生产流水线。

项目仓库：
https://github.com/echo0715/OpenComputer

一、研究背景与最终目标

我们之前已经在 SWE 场景中完成了：

SWE-smith 生成任务
→ SWE-agent 执行任务
→ 收集成功轨迹
→ 构建 SFT Dataset
→ 模型 SFT
→ 使用相同任务对 Baseline 与 Post-train 进行回放比较。

现在需要将同样的实验思想迁移到 Computer-Use 场景。

目前确定：

1. 使用 OpenComputer 作为任务工厂和执行 Harness。
2. 运行环境是 Ubuntu Server，没有宿主机图形桌面。
3. 优先使用本地 Docker
6. 任务必须具有可恢复的初始环境、可靠的验证器和可检查的最终结果。

本次目标是建立：

Task Generation
→ Verifier Validation
→ Environment Initialization
→ GUI Agent Rollout
→ Success Evaluation
→ Trajectory Storage
→ Multimodal SFT Export


三、获取并审查 OpenComputer

如果本地不存在仓库，请克隆：

https://github.com/echo0715/OpenComputer

必须先阅读实际仓库中的：

- README.md
- CLAUDE.md
- task_generator/CLAUDE.md
- task_generator/LESSONS.md
- verifiers/CLAUDE.md
- smoke/README.md
- computer_env/README.md
- evaluation/run_eval.py
- agents/registry.py
- agents/base.py

以及 Docker 构建与环境后端相关源码。

不要直接假定本文提到的路径、函数和参数一定与当前仓库完全一致。

所有实现必须以检出的实际源码为准。

先确认：

1. Task Factory 当前如何工作；
2. Task JSON 的实际 Schema；
3. Verifier 如何执行；
4. Smoke Test 是否强依赖 E2B；
5. Docker 环境如何启动；
6. Agent 如何获取截图；
7. Agent 如何发送鼠标键盘动作；
8. 轨迹如何保存；
9. 任务成功率如何计算；
10. 当前能否直接在 Docker 后端运行新合成的任务。

四、部署本地 Docker Harness

优先复用 OpenComputer 原生 Docker 实现。

如果官方已有可用的镜像构建脚本，则使用官方实现，不要重新写整套桌面环境。

确认容器具备：

- 虚拟显示器；
- XFCE 桌面；
- LibreOffice Calc；
- 截图能力；
- 鼠标键盘控制；
- 文件读写能力；
- 应用状态检查能力。

确保不依赖物理显示器。

如官方提供 noVNC，可保留为可选调试接口，但正常执行不依赖人工打开浏览器。

验证 Docker 容器可启动 LibreOffice Calc 并获得有效截图。

所有测试输出保存在独立实验目录。

五、让 Task Factory 支持本地 Docker

这是本次开发最重要的工作。

官方任务合成流程可能默认使用 E2B。

请先检查实际代码，判断哪些生成、验证和 Smoke Test 组件耦合 E2B。

优先复用项目已有的环境抽象和 Docker Backend。

如果必须修改，请以最小侵入方式新增或完善本地 Docker 支持，而不是重写任务生成器。

要求：

1. Coding Agent 可以在 Ubuntu 上驱动任务合成。
2. Task Factory 可以生成新的任务描述。
3. 可以生成实际输入文件。
4. 可以检查任务文件是否合法。
5. Verifier 可以在 Docker GUI 环境中运行。
6. 可以验证任务是否存在有效解决方案。
7. 任务可以直接送入 OpenComputer 的 Evaluation Harness。
8. E2B 仍然保持可选，不破坏原有云端支持。

必须遵循官方任务合成原则：

Verifier
→ Verifier Tests
→ Smoke Tests
→ Task Proposal
→ Task Evaluation
→ Verification Matching
→ Environment Synthesis

不要绕过验证器质量检查，直接批量生成任务。

如果某个官方 Smoke Test 实现只能在 E2B 运行，请提供等效的 Docker 执行适配，并说明与官方流程的差异。

六、生成第一批新任务

本次只选择：

LibreOffice Calc

请创建 3 个新的、彼此不同的 Task。

优先选择可验证且不依赖网络的任务类型，例如：

任务 A：
读取已有工作簿，根据指定列计算公式结果并保存。

任务 B：
根据指定条件筛选、整理或标记数据，生成新的工作表。

任务 C：
基于给定数据建立汇总结果，并完成指定格式或图表操作。

上述只是建议，正式任务必须结合现有 Verifier 能力确定。

每条任务必须包含：

- 唯一 Task ID；
- 自然语言 Instruction；
- 必要的输入文件；
- 初始桌面状态；
- 文件部署位置；
- Expected Outcome；
- Verifier 配置；
- 任务生成参数；
- 随机种子；
- 可复现的环境配置。

真正生成 XLSX、CSV 或其他所需文件，不得只输出文字描述。

任务必须满足：

1. 初始文件实际存在。
2. 文件可以正常打开。
3. 任务描述与实际输入一致。
4. 任务可以通过 Calc 的 GUI 完成。
5. 有明确的成功标准。
6. 未执行时不会错误地通过验证。
7. 正确结果能够通过验证。
8. 明显错误的结果不能通过验证。

如可行，请编写 Reference Solver，生成一个独立的正确参考产物，用于验证任务是否可解。

但是 Reference Solver 只能用于校验，不能代替 GUI Agent 产生训练轨迹。

七、执行一次最小端到端实验

完成上述代码后，先使用一个新生成的任务执行完整 PoC。

要求：

- 新建干净桌面环境；
- 初始化任务输入文件；
- 启动 LibreOffice Calc；
- 将 Instruction 和截图交给视觉 Agent；
- Agent 自主执行鼠标和键盘操作；
- 保存每一次模型响应和工具调用；
- 获取任务执行后的真实状态；
- 执行 Verifier；
- 输出最终结果。

模型方面：

优先检查当前是否存在已配置、支持图像输入的 Qwen-VL 或其他视觉 GUI Agent。

若已有可用服务，优先复用。

若未配置模型 API，不要下载大型模型，也不要尝试使用纯文本 Qwen3-8B 直接处理截图。

应该先完成 Harness 和任务生成部分，保留可配置的视觉 Agent 接口。

不得编造 GUI Agent 成功执行的结果。

为控制成本：

- 首轮只运行 1 条真实 GUI 轨迹；
- 并发数量为 1；
- 设置最大操作步数；
- 设置超时与失败终止；
- 不自动无限重试；
- 不启动大规模任务生成。

八、完整保存 GUI 轨迹

这是研究必须保留的信息。

每个任务至少保存：

task_id
instruction
initial_state
environment_config
model_name
model_config
model_turn_id
step_number
observation_before
screenshot_before
assistant_response
tool_call
tool_arguments
tool_execution_status
tool_execution_error
observation_after
screenshot_after
final_state
verification_results
success
trajectory_path

注意：

模型回合与工具动作必须分开编号。

一次模型响应可能包含多个动作，不能因此重复记录模型生成内容并造成 SFT Loss 重复计算。

保存截图的真实文件路径与必要元数据。

不要把图片强制塞进一个巨大的 JSONL 文本字段。

确保能将同一次执行的截图、工具调用、观察结果严格对应起来。

九、导出多模态 SFT 数据

开发一个独立的导出模块。

输入：
OpenComputer 原生成功轨迹。

输出：
用于 Qwen3-VL 多模态 SFT 的标准化中间数据。

要求保留：

- User Task Instruction；
- 每步 Screenshot；
- Assistant Action；
- Tool Execution Result；
- 后续 Observation；
- 结束动作；
- 最终评估结果作为独立元数据。

务必区分：

1. 训练时模型可以看到的信息；
2. 工具执行后才能看到的信息；
3. 仅用于评分的隐藏信息。

不得把 Reference Solution、隐藏 Verifier 条件或未来截图泄漏到模型当前步骤的输入里。

优先提供可审计的中间 Schema，再根据实际 Qwen3-VL Chat Template 进行转换。

仅实现和验证数据格式，不执行 SFT 训练。

十、为后续研究预留行为指纹接口

我们此前在 SWE 中发现：

Post-train 与 Dataset 的首次 File Editor Diff 一致率约 62%。

最终 Patch 一致率约 43%。

现在要在 CU 中研究对应现象。

因此请在数据结构中预留：

first_meaningful_action
first_meaningful_edit
final_artifact
final_state_delta
normalized_action
normalized_state_change

不过这次不需要实现完整的行为指纹检测算法。

只需要保留将来计算这些指标所需的原始证据和结构化数据。

尤其要保留：

- 第一次真正修改应用数据的操作；
- 最终保存的文件；
- 执行前后的文件状态；
- 应用状态变化；
- 每一步操作是否真正生效。

不得把普通鼠标点击数量直接当作有效编辑次数。

十一、失败处理与备用方案

请尽可能自主推进，不要在普通依赖错误、Python 环境冲突、相对路径问题、Docker 配置问题上直接停止。

按照以下顺序处理：

方案 A：
使用 OpenComputer 原生 Docker Backend。

方案 B：
对官方现有环境抽象做最小兼容修复，让 Task Generator 和 Smoke Test 能调用 Docker Backend。

方案 C：
如果服务器确实禁止 Docker 或缺少关键系统权限，就完成任务工厂、Verifier、数据 Schema、导出模块和运行脚本，留下清晰的环境阻塞报告。

不要未经授权切换到付费 E2B、AWS 或其他云服务。

不要把演示用 Mock 轨迹当作真实 Agent 结果。

不得把 API Key、Token 或其他密钥写入日志、提交到 Git，或输出到最终报告。

任何无法验证成功的步骤，必须标记为未验证。

十二、最终交付

请在本地生成：

1. ENVIRONMENT_REPORT.md
   环境检查和部署结果。

2. ARCHITECTURE.md
   OpenComputer 原生组件与本次新增组件的关系。

3. TASK_FACTORY_REPORT.md
   Task Factory 如何生成任务、采用哪些 Verifier、生成了哪些文件。

4. TRAJECTORY_SCHEMA.md
   轨迹结构及模型回合与工具动作的对应规则。

5. RUNBOOK.md
   后续如何启动任务生成、运行 GUI Agent、查看结果和导出 SFT。

6. 3 条新生成任务及其真实输入文件。

7. 可以重复运行的脚本：
   - 环境检查；
   - 任务生成；
   - Verifier 检查；
   - 单任务 Agent 执行；
   - 轨迹导出。

8. 如果环境与模型均满足要求，再完成 1 次真实 GUI Agent PoC，保存完整执行结果。

最终回复请明确说明：

- OpenComputer 是否成功部署；
- Docker 虚拟桌面是否正常；
- Task Factory 是否已经实现本地运行；
- 成功生成了几条新的任务；
- Verifier 是否通过；
- GUI Agent 是否真实执行；
- 是否获得成功轨迹；
- SFT 导出是否可用；
- 哪些步骤尚未验证；
- 修改了哪些文件；
- 如何复现当前结果。

工作原则：

尽可能复用 OpenComputer 官方代码。

不要重写已经存在的功能。

不要启动批量生产。

不要进行模型训练。

不要因为一个非关键功能失败而放弃其他可完成的部分。

先完成最小、真实、可复现的端到端闭环，再为扩大规模保留接口。

现在开始检查当前工作目录与 Ubuntu 环境，并执行上述开发任务。
