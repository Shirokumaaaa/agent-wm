# 语义超平面水印：实验方法方案

## 1. 核心设计

水印 bit 序列先转换为秘密编码。problem/query 用于从这些编码中选出一个；选中的编码再决定 response 所对应的一组超平面。response 按句子分别 embedding，各句子的投影平均值用于命中判定。

整体流程：

1. 为每个水印 bit 生成一个秘密编码。
2. 根据 query 选择其中一个秘密编码。
3. 根据该编码派生超平面及其法向量。
4. 将 response 的每个句子 embedding 投影到各超平面，按超平面分别取平均，并比较有序符号序列。

本实验把密钥直接写入配置文件。哈希、HMAC 和随机数生成用于保证同一配置下结果可复现，不作为安全保证。

## 2. 文本表示与秘密编码

### 2.1 Embedding

problem/query 和 response 使用同一个英文句向量模型：BAAI/bge-small-en-v1.5。模型输出维度为 384，最大序列长度为 512 tokens；超过上限的输入按 tokenizer 规则截断。query 整段编码；response 按句子切分，每个句子分别编码。记 embedding 函数为 $E$：

$$
x_q = E(q), \qquad z_t = E(s_t) \in \mathbb{R}^{d_y},\quad t=1,\ldots,N.
$$

其中 $q$ 是 problem/query，$s_t$ 是 response 中第 $t$ 个句子，$N$ 是句子数，$d_y$ 是 embedding 维度；当前模型下 $d_y=384$。每个向量均按模型输出归一化。Markdown 围栏代码块作为一个固定文本单元参与平均，不作为改写候选；标题也参与平均但不改写。

### 2.2 水印 bit 到秘密编码

设水印 bit 序列为 $b_0,\ldots,b_{L-1}$。每个 bit 位置对应一个秘密编码：

$$
c_i = H(b_i \mid K_{\mathrm{secret}} \mid i) \bmod P,
\qquad i=0,\ldots,L-1.
$$

其中 $H$ 是确定性哈希函数，$K_{\mathrm{secret}}$ 是秘密密钥，$P$ 是编码模数。每个 $c_i$ 都是 $0$ 到 $P-1$ 之间的整数。

### 2.3 根据 query 选择秘密编码

使用 query embedding 选择水印 bit 的位置，再取出该位置对应的秘密编码：

$$
j = \operatorname{HMAC}(K_{\mathrm{query}},x_q) \bmod L,
\qquad
c^* = c_j.
$$

HMAC 的结果按实现约定转换为整数后取模。query embedding 用于稳定地选择编码；超平面投影和命中判断只使用 response 的句子 embedding。

## 3. Response 超平面与检测

### 3.1 派生超平面

预先设定超平面数量 $M$。对每个超平面编号 $l$，使用所选秘密编码生成 seed，再由 GaussianPRG 生成法向量：

$$
\begin{aligned}
\operatorname{seed}_l
&= \operatorname{HMAC}(K_{\mathrm{response}},c^*,l),\\
g_l
&= \operatorname{GaussianPRG}(\operatorname{seed}_l,d_y),\\
n_l
&= \frac{g_l}{\lVert g_l\rVert_2},
\qquad l=0,\ldots,M-1.
\end{aligned}
$$

由 $n_l$ 定义的超平面经过原点：

$$
\mathcal{H}_l
=
\{z\in\mathbb{R}^{d_y}: n_l^\top z=0\}.
$$

在当前实验中 $M=2$。相同的密钥、秘密编码和超平面编号会得到相同的 seed 与法向量。

### 3.2 有序符号命中规则

设预先指定的目标符号序列为 $\tau=(\tau_0,\ldots,\tau_{M-1})$，其中每个 $\tau_l\in\{-1,+1\}$。先分别计算每个句子在超平面上的投影，再对句子取平均：

$$
\bar p_l = \frac{1}{N}\sum_{t=1}^{N} n_l^\top z_t,
\qquad
\sigma_l(y)=\operatorname{sgn}(\bar p_l).
$$

当且仅当平均投影得到的有序符号序列与目标序列逐位、按位置完全一致时命中：

$$
\operatorname{Hit}(q,y)
\iff
(\sigma_0(y),\ldots,\sigma_{M-1}(y))=\tau.
$$

当前目标为 $\tau=(+1,-1)$，即配置中的 target_signs="+-"。交换两个符号的位置不命中；零平均投影按未命中处理。若各超平面方向相互独立且随机，固定 $M$ 个符号的随机命中概率为 $2^{-M}$；当前 $M=2$ 时为 $1/4$。

### 3.3 最小间隔与 response 改写

最小间隔 $\gamma_y$ 暂由运行配置决定。令每个目标方向上的句子平均投影为 $\bar m_l=\tau_l\bar p_l$。生成阶段要求平均投影落在每个目标符号一侧，并达到最小间隔：

$$
\bar m_l=\frac{1}{N}\sum_{t=1}^{N}\tau_l(n_l^\top z_t)\ge\gamma_y,
\qquad l=0,\ldots,M-1.
$$

未配置最小间隔时取 $\gamma_y=0$，同时仍要求严格命中目标符号。若平均值不满足条件，生成器对句子按缺口排序：

$$
d_t=\sum_{l=0}^{M-1}\max\left(0,\gamma_y-\tau_l(n_l^\top z_t)\right).
$$

每轮优先改写 $d_t$ 最大的 3 句。对每句生成多个保持原意的候选，重新编码候选并用整体平均投影计算缺口 $J=\sum_l\max(0,\gamma_y-\bar m_l)$；只接受能降低 $J$，或在 $J$ 相同时提高最差目标间隔的候选。这样用实际 embedding 分数形成闭环，避免把随机超平面的坐标误当成语言语义方向，也避免无反馈地随机游走。每轮结束后重新排序，最多 10 轮。检测阶段使用同一分句、句子投影平均和符号判定；最小间隔只用于生成筛选。10 轮后仍不满足目标条件的轨迹会从生成输出集中剔除，并记入报告的 rejected 结果。

## 4. 实验实现约定

公式中的 $H$、HMAC 和 GaussianPRG 表示各阶段的抽象操作；具体库和数值表示由实现配置固定，不展开到公式中。

| 项目 | 当前实验约定 |
|---|---|
| 哈希 $H$ | 使用仓库已有的 SHA-256 组件哈希函数 |
| Query/response embedding $E$ | BAAI/bge-small-en-v1.5，384 维，最大长度 512 tokens；query 整段编码，response 分句编码并平均投影 |
| Query 编码选择 | 使用 $K_{\mathrm{query}}$ 对 query embedding 做 HMAC，再对 $L$ 取模 |
| Response 超平面 | 使用 $K_{\mathrm{response}}$、所选编码和超平面编号派生 seed |
| GaussianPRG | NumPy PCG64，生成 $d_y$ 维标准正态向量并归一化 |
| 超平面数与目标符号 | $M=2$，target_signs="+-"，顺序固定 |
| 密钥 | $K_{\mathrm{secret}}$、$K_{\mathrm{query}}$、$K_{\mathrm{response}}$ 直接写入实验配置 |
| 最小间隔与改写 | 最小间隔在运行时配置；最多 10 轮，每轮排序后处理缺口最大的 3 句，并以 embedding 评分筛选候选 |

示例配置位于 [watermark-pipeline/configs/semantic_hyperplane.example.toml](../watermark-pipeline/configs/semantic_hyperplane.example.toml)。运行前安装 watermark-pipeline 的 semantic optional extra，并准备 Sentence Transformers/PyTorch 依赖及 BGE 权重。
