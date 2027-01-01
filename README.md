<div align="center">

# ReinforcementLearning

<p>
  <img src="https://img.shields.io/badge/Python-3.14.5-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.12.0+cu132-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Gymnasium-1.4.0-0081A5?style=flat-square" />
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/Algorithms-MC%20%7C%20TD%20%7C%20DQN%20%7C%20A2C%20%7C%20PPO%20%7C%20GRPO-8A2BE2?style=flat-square" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
</p>

<p>基于 NumPy + PyTorch + HuggingFace 的强化学习实战系列</p>
<p>以 <b>有模型方法 → 蒙特卡洛 → 时序差分 → 值函数近似 → 策略梯度 → PPO / GRPO</b> 为主线，循序渐进覆盖强化学习核心技术栈</p>
<p>每个系列配有一篇中文笔记与配套 Notebook，适合强化学习入门与进阶学习</p>

</div>

---

## 📋 目录

- [项目概览](#-项目概览)
- [目录结构](#-目录结构)
- [笔记与 Notebook 介绍](#-笔记与-notebook-介绍)
- [数据集与环境](#-数据集与环境)
- [学习路径](#-学习路径)
- [环境依赖](#️-环境依赖)
- [快速开始](#-快速开始)

---

## 🗺 项目概览

> **六个系列一览**
>
> 每个系列由一篇笔记和配套代码组成，点击笔记名称可直接阅读。
>
> ---

| #   | 笔记 | 核心技术 | 亮点 |
| --- | --- | --- | --- |
| 01 | [有模型方法](01.ModelBased_ValueAndBellman.md) | MDP · 贝尔曼公式 · 贝尔曼最优公式 · 值迭代 · 策略迭代 · 截断策略迭代 | 从零实现网格世界，用已知模型直接规划最优策略 |
| 02 | [蒙特卡洛](02.ModelFree_MonteCarlo.md) | 大数定律 · MC Basic · Exploring Starts · $\varepsilon$-Greedy | 三个算法逐步递进，从有模型过渡到无模型 |
| 03 | [时序差分](03.ModelFree_TemporalDifference.md) | Robbins-Monro · TD(0) · SARSA · Expected SARSA · n-step SARSA · Q-learning | 从随机近似推到 TD，对比同策略与异策略、在线与离线 |
| 04 | [值函数近似](04.ModelFree_TDWithValueFunctionApproximation.md) | 神经网络拟合价值 · 经验回放 · 目标网络 · DQN | 从表格过渡到网络，DQN 覆盖网格世界与 CartPole |
| 05 | [策略梯度](05.ModelFree_PolicyGradient.md) | 策略梯度定理 · REINFORCE · 基线 · Actor-Critic · A2C | 表格 $\varepsilon$-greedy、表格 softmax、神经网络三种 REINFORCE 对照 |
| 06 | [PPO 与 GRPO](06.ModelFree_PPO_GRPO.md) | 重要性采样 · PPO-Clip · 组相对优势 · KL 惩罚 · GSM8K | 从网格世界的 PPO 到大语言模型数学推理微调 |

---

## 📁 目录结构

```
ReinforcementLearning/
├── 📄 01.ModelBased_ValueAndBellman.md              # 笔记（一）：有模型方法
├── 🐍 01.1.ModelBased_Env_GridWorld.py              # 环境：网格世界 v1（确定性策略）
├── 📓 01.2.ModelBased_ValueIteration.ipynb          # 实验：值迭代
├── 📓 01.3.ModelBased_PolicyIteration.ipynb         # 实验：策略迭代与截断策略评估
│
├── 📄 02.ModelFree_MonteCarlo.md                    # 笔记（二）：蒙特卡洛
├── 🐍 02.1.ModelFree_Env_GridWorldV2.py             # 环境：网格世界 v2（随机策略 + 轨迹采样）
├── 📓 02.2.ModelFree_MC_Basic.ipynb                 # 实验：MC Basic
├── 📓 02.3.ModelFree_MC_ExploringStarts.ipynb       # 实验：MC Exploring Starts
├── 📓 02.4.ModelFree_MC_EpsilonGreedy.ipynb         # 实验：MC ε-Greedy 与增量更新改进版
│
├── 📄 03.ModelFree_TemporalDifference.md            # 笔记（三）：随机近似与时序差分
├── 📓 03.1.RobbinsMonro.ipynb                       # 实验：Robbins-Monro 算法
├── 📓 03.2.ModelFree_TD.ipynb                       # 实验：TD(0) 价值估计与策略更新
├── 📓 03.3.ModelFree_SARSA.ipynb                    # 实验：SARSA
├── 📓 03.4.ModelFree_ExpectedSARSA.ipynb            # 实验：Expected SARSA
├── 📓 03.5.ModelFree_NStepSARSA.ipynb               # 实验：n-step SARSA
├── 📓 03.6.ModelFree_QLearningOnPolicy.ipynb        # 实验：Q-learning（在线）
├── 📓 03.7.ModelFree_QLearningOffPolicy.ipynb       # 实验：Q-learning（离线 + 经验回放）
│
├── 📄 04.ModelFree_TDWithValueFunctionApproximation.md    # 笔记（四）：值函数近似
├── 🐍 04.0.ModelFree_Util_Draw.py                   # 工具：状态价值与策略绘图
├── 🐍 04.0.ModelFree_Util_ExperienceReplayBuffer.py # 工具：经验回放池
├── 🐍 04.1.ModelFree_Env_GridWorldV3.py             # 环境：网格世界 v3（终止标志）
├── 🐍 04.1.ModelFree_Env_GridWorldV4.py             # 环境：网格世界 v4（reset / step 接口）
├── 📓 04.2.ModelFree_ValueFunctionApproximationWithNN_TD.ipynb # 实验：TD 拟合状态价值
├── 📓 04.3.ModelFree_ValueFunctionApproximationWithNN_ExpPool_TD.ipynb # 实验：SARSA 拟合动作价值
├── 📓 04.4.ModelFree_DQN_GridWorld.ipynb            # 实验：DQN：网格世界
├── 📓 04.5.ModelFree_DQN_CartPole.ipynb             # 实验：DQN：CartPole
│
├── 📄 05.ModelFree_PolicyGradient.md                # 笔记（五）：策略梯度与 Actor-Critic
├── 🐍 05.0.ModelFree_Util_Draw.py                   # 工具：价值与动作概率绘图
├── 🐍 05.0.ModelFree_Util_Excel.py                  # 工具：超参数与结果图写入 Excel
├── 🐍 05.1.ModelFree_Env_GridWorldV5.py             # 环境：网格世界 v5（坐标状态 + 4/5 动作）
├── 📓 05.2.ModelFree_REINFORCE_Tabular_EpsilonGreedy.ipynb # 实验：表格 REINFORCE：ε-greedy
├── 📓 05.3.ModelFree_REINFORCE_Tabular_Softmax.ipynb # 实验：表格 REINFORCE：softmax
├── 📓 05.4.ModelFree_REINFORCE_CartPole.ipynb       # 实验：神经网络 REINFORCE：CartPole
├── 📓 05.5.ModelFree_A2C_Tabular.ipynb              # 实验：表格 A2C
│
├── 📄 06.ModelFree_PPO_GRPO.md                      # 笔记（六）：PPO 与 GRPO
├── 🐍 06.0.ModelFree_Util_Draw.py                   # 工具：价值与策略绘图
├── 🐍 06.1.ModelFree_Env_GridWorldV6.py             # 环境：网格世界 v6
├── 📓 06.2.ModelFree_PPO_MC.ipynb                   # 实验：PPO-Clip：网格世界
├── 📓 06.3.ModelFree_GRPO_Qwen.ipynb                # 实验：GRPO：Qwen 数学推理微调
│
├── 📂 output/                                       # 已生成的实验结果
│   ├── 04.5.ModelFree_DQN_CartPole/                 # CartPole 演示动图
│   ├── 05.2.ModelFree_REINFORCE_Tabular_EpsilonGreedy/    # 结果图与 Excel
│   ├── 05.3.ModelFree_REINFORCE_Tabular_Softmax/    # 各训练阶段结果图与 Excel
│   ├── 05.4.ModelFree_REINFORCE_CartPole/           # CartPole 演示动图
│   └── 05.5.ModelFree_A2C_Tabular/                  # 结果图与 Excel
│
├── 📄 .gitignore
├── 📄 LICENSE
└── 📄 README.md
```

---

## 📚 笔记与 Notebook 介绍

### 01. 有模型方法：价值函数与贝尔曼方程

> **环境已知时的直接规划**
>
> 笔记：`01.ModelBased_ValueAndBellman.md`
>
> 环境的转移概率 $p(s'\mid s,a)$ 与奖励概率 $p(r\mid s,a)$ 已知时，直接用公式迭代求解**最优策略**。笔记依次讲解基本概念、状态价值与动作价值、贝尔曼公式、贝尔曼最优公式，以及值迭代与策略迭代。
>
> ---

| 代码 | 内容 |
| --- | --- |
| `01.1` 网格世界 v1 | 普通格、目标格、禁止格与边界的奖励规则 · 策略可视化 |
| `01.2` 值迭代 | 基于贝尔曼最优公式迭代更新价值与策略 |
| `01.3` 策略迭代 | 策略评估与策略改进交替进行 · 截断策略评估版本 |

> **贝尔曼最优公式**
>
> $$
> v(s)=\max_{\pi}\sum_a\pi(a\mid s)q(s,a)
> $$
>
> 右端是压缩映射，因此从任意初值反复迭代都会收敛到唯一解 $v^{\ast}$。

---

### 02. 无模型方法：蒙特卡洛

> **用采样代替模型**
>
> 笔记：`02.ModelFree_MonteCarlo.md`
>
> 模型未知时，与环境交互采样轨迹，用回报的**样本平均**估计动作价值 $q_\pi(s,a)$。
>
> ---

| 代码 | 内容 |
| --- | --- |
| `02.2` MC Basic | Exploring Starts + Initial-visit · 把策略迭代中的模型换成采样 |
| `02.3` MC Exploring Starts | Every-visit 与 First-visit 两种实现 · 提高数据利用率 |
| `02.4` MC $\varepsilon$-Greedy | 用软策略取代 Exploring Starts · 回合制增量更新改进版 |

> **蒙特卡洛估计**
>
> $$
> q_\pi(s,a)=\mathbb{E}[G_t\mid S_t=s,A_t=a]
> $$
>
> 样本足够多时，由大数定律可用回报的平均值逼近期望。

---

### 03. 随机近似与时序差分

> **从随机近似到时序差分**
>
> 笔记：`03.ModelFree_TemporalDifference.md`
>
> 从迭代均值估计与 **Robbins-Monro** 算法出发，过渡到每走一步就能更新的**时序差分**方法。
>
> ---

| 代码 | 内容 |
| --- | --- |
| `03.1` Robbins-Monro | 均值估计的定义式与迭代式 · 三个求根示例 |
| `03.2` TD(0) | 状态价值估计 · 由状态价值推导动作价值并更新策略 |
| `03.3` SARSA | 同策略在线控制 |
| `03.4` Expected SARSA | 对下一动作按策略求期望 |
| `03.5` n-step SARSA | $n=1$ 是 SARSA， $n\to\infty$ 就是蒙特卡洛 |
| `03.6` Q-learning（在线） | 行为策略为当前的 $\varepsilon$-greedy 策略，边采样边更新 |
| `03.7` Q-learning（离线） | 均匀随机行为策略预先采样 · 经验回放 · 贪心目标策略 |

> **TD 算法的统一形式**
>
> $$
> \text{新估计}\leftarrow\text{当前估计}-\alpha\times(\text{当前估计}-\text{TD 目标})
> $$
>
> 其中 $\alpha$ 是步长。各算法的差别几乎只在 TD 目标的写法。

---

### 04. 值函数近似与 DQN

> **用函数代替表格**
>
> 笔记：`04.ModelFree_TDWithValueFunctionApproximation.md`
>
> 用带参数 $w$ 的函数代替表格，解决状态太多存不下、未访问状态无法泛化的问题。
>
> ---

| 代码 | 内容 |
| --- | --- |
| `04.2` TD + 神经网络 | 经验回放 + TD 目标拟合状态价值 $\hat v(s,w)$ |
| `04.3` SARSA + 神经网络 | 经验回放 + SARSA 目标拟合动作价值 $\hat q(s,a,w)$ |
| `04.4` DQN（网格世界） | Q 网络 · 经验回放 · 目标网络 · 价值与策略可视化 |
| `04.5` DQN（CartPole） | `CartPole-v0` 连续状态控制 · 回报曲线 · 录制小车演示 |

> **DQN 的两个关键设计**
>
> **目标网络**让 TD 目标在一段时间内保持固定；**经验回放**打乱样本之间的相关性，并让数据可以重复利用。

---

### 05. 策略梯度与 Actor-Critic

> **直接优化策略**
>
> 笔记：`05.ModelFree_PolicyGradient.md`
>
> 直接用参数 $\theta$ 表示策略 $\pi(a\mid s;\theta)$ ，通过**梯度上升**最大化期望回报。
>
> ---

| 代码 | 内容 |
| --- | --- |
| `05.2` 表格 REINFORCE | 概率表当参数 · $\varepsilon$-greedy · 把 $\nabla\ln\pi$ 简化为 $1$ |
| `05.3` 表格 REINFORCE | softmax 偏好 · 手写 softmax 梯度 |
| `05.4` 神经网络 REINFORCE | CartPole · `log_prob` 反向传播 · 模型保存与视频录制 |
| `05.5` 表格 A2C | 表格 Actor + 表格 Critic · 用 TD 误差作优势 |

> **更新权重的演进**
>
> REINFORCE 用回报 $G_t$ ，带基线版本用 $G_t-b(s_t)$ ，QAC 用 Critic 估计的 $q(s_t,a_t;w)$ ，A2C 用 TD 误差 $\delta_t$。

---

### 06. PPO 与 GRPO

> **复用旧样本**
>
> 笔记：`06.ModelFree_PPO_GRPO.md`
>
> 用新旧策略的**概率比**校正旧样本，并用**裁剪**限制更新动力，使同一批数据可以训练多轮。

#### 06.2 PPO-Clip：网格世界

> **Actor-Critic 结构的 PPO**
>
> 代码：`06.2.ModelFree_PPO_MC.ipynb`
>
> ---

| 章节 | 内容 |
| --- | --- |
| 网络结构 | 策略网络（Actor）+ 价值网络（Critic） |
| 优势估计 | 蒙特卡洛回报减价值： $A_t=G_t-v(s_t;w)$ |
| 损失设计 | 裁剪替代目标 + 熵正则 · 价值损失 |
| 训练流程 | 状态独热编码 · 轨迹收集 · 小批量多轮更新 · 回报折线图 |

#### 06.3 GRPO：Qwen2.5-1.5B-Instruct 数学推理微调

> **组内相对优势**
>
> 代码：`06.3.ModelFree_GRPO_Qwen.ipynb`
>
> 不训练价值网络，对同一个提示采样多条回答，用**组内奖励标准化**得到优势，同时用 **KL 惩罚**约束模型不偏离参考模型太远。
>
> ---

| 章节 | 内容 |
| --- | --- |
| 数据准备 | 从 ModelScope 下载 GSM8K · 构建系统提示 · 提取标准答案 |
| 奖励函数 | 答案正确性奖励 + 格式标签奖励 |
| 从零实现 GRPO | 对数概率计算 · 组采样 · GRPO 损失 · 训练循环 |
| 训练与评估 | 单 GPU 训练 · 微调前后准确率对比 · 模型保存与推理 |

> **单 GPU 实测结果**
>
> 在 $30$ 道评估题上，准确率从微调前的 $23.33\%$ （7/30）提高到微调后的 $60.00\%$ （18/30）。评估题数量较少，该结果只用于观察训练效果。
>
> 参考教程：[theLMbook · GRPO](https://github.com/aburkov/theLMbook/blob/main/GRPO_Qwen_0_5_Instruct.ipynb)

---

## 🗃 数据集与环境

> **网格世界**
>
> 主要实验使用自行实现的 $5\times5$ 网格环境，`.` 为普通格，`#` 为禁止格，`T` 为目标格。奖励数值与动作个数随 Notebook 的设置而不同。
>
> ```
> .....
> .##..
> ..#..
> .#T#.
> .#...
> ```
>
> 环境版本随算法需要逐步扩展：
>
> ---

| 版本 | 主要变化 | 使用者 |
| --- | --- | --- |
| v1 | 确定性策略 | `01.2`、`01.3` |
| v2 | 随机策略与轨迹采样 | `02.2` 至 `02.4`、`03.2` 至 `03.7` |
| v3 | 轨迹的每一步带终止标志 | `04.2`、`04.3` |
| v4 | Gym 风格的 `reset` / `step` 接口 | `04.4` |
| v5 | 状态改为（行, 列）坐标，动作个数可选 $4$ 或 $5$ | `05.2`、`05.3`、`05.5` |
| v6 | 可设置踏入禁止格即终止回合，随机地图也支持 `reset` / `step` | `06.2` |

> **CartPole-v0：小车倒立摆控制环境**
>
> ---

| 属性 | 详情 |
| --- | --- |
| 任务 | 左右推动小车，让杆保持直立（单回合最多 $200$ 步） |
| 获取方式 | **随依赖安装** · 由 `gymnasium` 提供，无需手动下载 |
| 用途 | Notebook 04.5 DQN · Notebook 05.4 REINFORCE |

> **GSM8K：小学数学应用题数据集**
>
> ---

| 属性 | 详情 |
| --- | --- |
| 任务 | 输入数学应用题 → 输出推理过程与最终答案 |
| 数据规模 | 共约 8.5K 题 |
| 获取方式 | **自动下载** · 运行 Notebook 06.3 时从 ModelScope（`AI-ModelScope/gsm8k`）下载 |
| 用途 | Notebook 06.3 GRPO 微调 `Qwen/Qwen2.5-1.5B-Instruct` |

---

## 🛤 学习路径

```
有模型层
  01 贝尔曼公式 → 值迭代 / 策略迭代
       ↓  问题：环境模型通常未知
无模型表格层
  02 蒙特卡洛（MC Basic → Exploring Starts → ε-Greedy）
       ↓  问题：要等回合结束才能更新，方差大
  03 时序差分（TD → SARSA → Q-learning）
       ↓  问题：表格存不下大状态空间，也不能泛化
值函数近似层
  04 神经网络拟合价值 → DQN
       ↓  问题：策略只能由价值间接得到
策略梯度层
  05 REINFORCE → 基线 → Actor-Critic（A2C）
       ↓  问题：样本利用率低，步长难控制
近端优化与大模型对齐层
  06 PPO-Clip → GRPO
```

> **学习顺序建议**
>
> 建议按编号顺序学习：每个系列先阅读笔记，再运行配套 Notebook。**01 至 03 是理论基础，04 与 05 分别代表价值方法和策略方法两条路线，06 在 05 的基础上进一步走向大模型强化学习。**

---

## ⚙️ 环境依赖

> **两套环境**
>
> `01` 至 `06.2` 共用本地环境，`06.3` 需要带 NVIDIA GPU 的独立环境。以下只列直接依赖。

> **Notebook 01 至 06.2** · Python 3.14.5
>
> ---

| 包名 | 版本 | 用途 |
| --- | --- | --- |
| `numpy` | 2.4.6 | 价值表、策略矩阵等数值计算 |
| `scipy` | 1.17.1 | softmax 计算（Notebook 05.3 / 06.2） |
| `matplotlib` | 3.10.9 | 价值曲面、热力图与回报曲线 |
| `tqdm` | 4.68.2 | 训练进度条 |
| `torch` | 2.12.0+cu132 | 神经网络与自动求导（CUDA 13.2） |
| `gymnasium` | 1.4.0 | CartPole 环境（Notebook 04.5 / 05.4） |
| `pygame-ce` | 2.5.8 | CartPole 画面渲染 |
| `moviepy` | 2.2.1 | 录制演示视频 |
| `gym` | 0.25.2 | Notebook 06.2 中导入 |
| `openpyxl` | 3.1.5 | 实验结果写入 Excel（Notebook 05.2 / 05.3 / 05.5） |
| `pillow` | 11.3.0 | 读取结果图尺寸 |
| `ipython` | 9.14.0 | Notebook 输出清理与视频展示 |
| `jupyter` | 1.1.1 | 运行 Notebook |

> **Notebook 06.3** · Linux + NVIDIA GPU · Python 3.10.12
>
> ---

| 包名 | 用途 |
| --- | --- |
| `torch` | 模型训练 |
| `transformers` | 加载模型与分词器 |
| `datasets` | 加载 GSM8K |
| `accelerate` | 支持 `device_map` 参数 |
| `modelscope` | 下载模型与数据集 |
| `numpy` | 数值计算与随机种子设置 |

---

## 🚀 快速开始

**1. 克隆仓库**

```bash
# git clone：通过 SSH 把远程仓库复制到当前目录下的同名文件夹
$ git clone git@github.com:lisirui-ai/ReinforcementLearning.git
# cd：进入项目根目录
$ cd ReinforcementLearning
```

**2. 安装依赖（按需选择）**

Notebook 01 至 06.2：

```bash
# 安装 CUDA 13.2 版 PyTorch；== 固定版本，--index-url 指定从 PyTorch 官方 wheel 源下载
$ pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu132
# 安装数值计算、绘图与进度条依赖
$ pip install numpy==2.4.6 scipy==1.17.1 matplotlib==3.10.9 tqdm==4.68.2
# 安装强化学习环境，以及 CartPole 渲染和录制视频的依赖
$ pip install gymnasium==1.4.0 gym==0.25.2 pygame-ce==2.5.8 moviepy==2.2.1
# 安装 Excel 导出、图片读取与 Notebook 运行依赖
$ pip install openpyxl==3.1.5 pillow==11.3.0 ipython==9.14.0 jupyter==1.1.1
```

Notebook 06.3（建议使用独立的 conda 环境）：

```bash
# conda create：新建虚拟环境；-n 指定环境名 grpo，python=3.10 指定 Python 版本
$ conda create -n grpo python=3.10
# conda activate：激活该环境，之后的包都安装到这个环境中
$ conda activate grpo
# pip install：安装 GRPO 训练依赖与 Jupyter，未固定版本时安装可用的最新版
$ pip install torch transformers datasets accelerate modelscope numpy jupyter
```

> **版本提示**
>
> ⚠️ `torch` 如需 CPU 版本或其他 CUDA 版本，请参考 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)替换。`06.3` 的命令未固定版本，新版本的接口可能与代码编写时不同。

**3. 启动 Jupyter**

```bash
# 启动 Jupyter Notebook 服务，启动时所在的目录即页面里的根目录
$ jupyter notebook
```

> **启动位置**
>
> 请在项目根目录启动（Notebook 按相对路径加载 `.py` 模块并写入 `output/`），按编号顺序打开笔记与 Notebook 开始学习即可。

---

## 📄 License

[MIT](LICENSE) © 2026
