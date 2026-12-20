# 这是我的强化学习仓库

## 阶段总结

围绕西湖大学赵世钰老师《强化学习的数学原理》课程与强化学习算法路线，仓库记录了从**数学原理推导**、**网格世界表格型方法验证**到**深度强化学习核心算法独立手写实现**的完整学习过程。

![网课里的那个网格世界](image/网课里的那个网格世界.png)

第一阶段先在 3×3 网格世界里从零实现了值迭代和策略迭代，再用 Gymnasium 封装成标准环境，对比验证了蒙特卡洛（MC）、表格型 Q-learning 以及 Stable-Baselines3 的 PPO，并对固定/随机起点、随机种子、撞墙惩罚和回合步数上限进行了消融分析。

第二阶段跟完了课程全部 10 章数学原理推导，脱离高层封装库，基于 `PyTorch + Gymnasium` 统一代码框架，从零手写复现了价值学习（`DQN`、`Double DQN`、`Dueling DQN`）与策略学习（`REINFORCE`、`AC`、`A2C`、`TRPO`、`PPO`）共 8 个核心深度强化学习算法。

---

### 目前的学习进度

- **西湖大学《强化学习的数学原理》全 10 章（含 10 篇分章笔记 + 1 篇总纲清单）**
  - 总纲整理：[数学原理自用清单](study%20note/RL/数学原理自用清单.md)
  - 第 1–4 章：基础概念、贝尔曼公式、贝尔曼最优公式、值迭代与策略迭代
  - 第 5–7 章：蒙特卡洛方法、随机近似（Robbins-Monro）与随机梯度下降、时序差分方法（SARSA / Q-learning）
  - 第 8–10 章：值函数近似（DQN / Double / Dueling）、策略梯度方法（REINFORCE）、Actor-Critic 与近端策略优化（QAC / A2C / TRPO / PPO）
- **核心算法手写复现（`basic_RL_algorithm/`）**
  - 价值学习系列：`DQN`、`Double DQN`、`Dueling DQN`
  - 策略梯度与 Actor-Critic 系列：`REINFORCE`、`QAC (AC)`、`A2C`、`TRPO`（共轭梯度 + KL 线性搜索）、`PPO-Clip`（GAE + 重要性采样 + 截断）
- **表格型实验与环境封装（`gridworld/` & `gym_gridworld/`）**
  - 自定义 Gymnasium 环境封装、值迭代 / 策略迭代、MC Basic / MC $`\varepsilon`$-greedy、Tabular Q-learning 与 DQN 误差热力图对比
- **MuJoCo 物理仿真准备（`external/`）**
  - 下载并初步了解全身肌肉骨骼模型 `MS-Human-700`

![下载下来的肌肉骨骼模型](image/下载下来的肌肉骨骼模型.png)

**后续计划**：在更多离散与连续控制基准环境（`FrozenLake`、`Pendulum` 等）上完成对比实验，继续推进连续动作空间的确定性策略梯度与最大熵强化学习算法（`DDPG`、`SAC`、`HER`）以及世界模型相关论文学习。

---

## 仓库目录与代码清单

### 1. 基础深度强化学习算法库（`basic_RL_algorithm/`）

所有脚本均采用统一的五段式结构（`Config 超参数` → `Net 与 Buffer 组件` → `Agent 核心更新` → `train 主循环` → `Return / Loss 可视化`），严格区分 Gymnasium 的 `terminated`（真实终止）与 `truncated`（超时截断）：

| 文件 | 算法类型 | 核心机制与实现要点 |
| --- | :---: | --- |
| [`basic_RL_algorithm/DQN.py`](basic_RL_algorithm/DQN.py) | Off-policy 价值学习 | 经验回放池（Replay Buffer）打破时序相关性 + 延迟更新目标网络（Target Network）稳定自举目标 |
| [`basic_RL_algorithm/DoubleDQN.py`](basic_RL_algorithm/DoubleDQN.py) | Off-policy 价值学习 | 在线网络选动作 $`\arg\max`$、目标网络估价值，解耦动作选择与评估以缓解最大化高估偏差 |
| [`basic_RL_algorithm/DuelingDQN.py`](basic_RL_algorithm/DuelingDQN.py) | Off-policy 价值学习 | 网络末端拆分为状态价值 $`V(s)`$ 与优势函数 $`A(s,a)`$ 双分支，通过减去动作优势均值解决可辨识性问题 |
| [`basic_RL_algorithm/Reinforce.py`](basic_RL_algorithm/Reinforce.py) | On-policy 策略梯度 | 采样完整回合轨迹，用蒙特卡洛折扣回报 $`G_t`$ 作为策略梯度 $`\nabla_{\theta} \log \pi_{\theta}(a\mid s)`$ 的权重 |
| [`basic_RL_algorithm/AC.py`](basic_RL_algorithm/AC.py) | On-policy Actor-Critic | 引入 Critic 拟合动作价值 $`Q(s,a)`$，用单步 SARSA 式 TD 目标更新 Critic，替代蒙特卡洛回报 |
| [`basic_RL_algorithm/A2C.py`](basic_RL_algorithm/A2C.py) | On-policy Actor-Critic | Critic 仅拟合状态价值 $`V(s)`$，以 TD 误差 $`\delta_t = r + \gamma V(s') - V(s)`$ 作为优势估计，降低策略梯度方差 |
| [`basic_RL_algorithm/TRPO.py`](basic_RL_algorithm/TRPO.py) | On-policy 信任域策略 | 引入 GAE 广义优势估计；用 Fisher 矩阵海森向量积（HVP）+ 共轭梯度求更新方向，配合 KL 散度硬约束回溯线搜索 |
| [`basic_RL_algorithm/PPO.py`](basic_RL_algorithm/PPO.py) | On-policy 近端策略优化 | 一阶 Adam 优化 + GAE 优势估计 + 重要性采样多轮复用轨迹 + Ratio Clip $`[1-\epsilon, 1+\epsilon]`$ 限制更新步幅 |

### 2. 网格世界与早期探索代码顺序（`gridworld/` & `gym_gridworld/`）

| 阶段 | 文件 | 内容 |
| --- | --- | --- |
| 1 | [`gridworld/return_random.py`](gridworld/return_random.py) | 随机走一条路计算折扣回报，把网课抽象概念落到代码上 |
| 2 | [`gridworld/The_world.py`](gridworld/The_world.py) | 将网格世界的状态、边界与奖励设定单独抽离为模块 |
| 3 | [`gridworld/just_try.py`](gridworld/just_try.py) | 随机采样 1000 条轨迹寻找最大回报，验证最优路径理论值 |
| 4 | [`gridworld/value_iteration.py`](gridworld/value_iteration.py) | 实现动态规划值迭代算法并验证收敛状态价值 |
| 5 | [`gridworld/policy_iteration.py`](gridworld/policy_iteration.py) | 实现策略迭代算法，对比总状态价值更新次数与外层迭代轮数 |
| 6 | [`gym_gridworld/gridworld_env.py`](gym_gridworld/gridworld_env.py) | 参照 [Gymnasium Env 文档](https://gymnasium.org.cn/api/env/) 将自定义网格世界封装为标准环境 |
| 7 | [`gym_gridworld/grid_try.py`](gym_gridworld/grid_try.py) | 调用自定义 Gymnasium 环境测试固定路线交互与返回值 |
| 8 | [`gym_gridworld/grid_try_fail.py`](gym_gridworld/grid_try_fail.py) | 尝试基于无模型 `step()` 接口强写值迭代，体会 Model-based 与 Model-free 环境接口的差异 |
| 9 | [`gym_basics/train_cartpole.py`](gym_basics/train_cartpole.py) | 在标准 `CartPole-v1` 环境跑通训练与评估流程 |
| 10 | [`gym_gridworld/gridworld_random_env.py`](gym_gridworld/gridworld_random_env.py) | 扩展支持随机起点、可配置陷阱与步数上限的网格世界环境 |
| 11 | [`gym_gridworld/PPO_gridworld.py`](gym_gridworld/PPO_gridworld.py) | 在自定义网格世界上训练 PPO 并可视化各格动作概率与状态价值 |
| 12 | [`gym_gridworld/MC_basic.py`](gym_gridworld/MC_basic.py) | 实现基础 Exploring Starts 蒙特卡洛策略学习 |
| 13 | [`gym_gridworld/MC_eps.py`](gym_gridworld/MC_eps.py) | 实现基于 $`\varepsilon`$-greedy 探索的 On-policy 蒙特卡洛方法 |
| 14 | [`gym_gridworld/Qlearning_table.py`](gym_gridworld/Qlearning_table.py) | 实现表格型 Off-policy Q-learning 算法并统计成功率与步数 |
| 15 | [`gym_gridworld/compare.py`](gym_gridworld/compare.py) | 对比不同训练轮数下 Tabular Q-learning 与 DQN 的 $`\lvert Q - Q^{\ast} \rvert`$ 误差热力图 |

### 3. 理论学习笔记目录（`study note/`）

- **总纲归纳**：[数学原理自用清单.md](study%20note/RL/数学原理自用清单.md)
- **分章听课笔记**：
  - [第一章 基础概念](study%20note/RL/第一章%20基础概念.md) | [第二章 贝尔曼公式](study%20note/RL/第二章%20贝尔曼公式.md) | [第三章 贝尔曼最优公式](study%20note/RL/第三章%20贝尔曼最优公式.md) | [第四章 值迭代与策略迭代](study%20note/RL/第四章%20值迭代与策略迭代.md) | [第五章 蒙特卡洛方法](study%20note/RL/第五章%20蒙特卡洛方法.md)
  - [第六章 随机近似与随机梯度下降](study%20note/RL/第六章%20随机近似（逼近）%20和%20随机梯度下降.md) | [第七章 时序差分方法](study%20note/RL/第七章%20时序差分方法.md) | [第八章 值函数近似](study%20note/RL/第八章%20值函数近似.md) | [第九章 策略梯度方法](study%20note/RL/第九章%20策略梯度方法.md) | [第十章 Actor-Critic](study%20note/RL/第十章%20Actor-Critic.md)
- **Python 工具笔记**：[Python笔记.md](study%20note/Python/Python笔记.md)

---

## 快速复现

已有实验使用 Windows、Python 3.13.9、Gymnasium 1.4.0、Stable-Baselines3 2.9.2 和 PyTorch 2.15.0。在仓库根目录运行以下 PowerShell 命令：

```powershell
py -3 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt

# 1. 运行手写基础深度强化学习算法（以 DQN 与 PPO 为例，其余同理）
& $python basic_RL_algorithm/DQN.py
& $python basic_RL_algorithm/DoubleDQN.py
& $python basic_RL_algorithm/DuelingDQN.py
& $python basic_RL_algorithm/PPO.py

# 2. 运行网格世界动态规划、Q-learning 与 PPO 实验
& $python gridworld/just_try.py
& $python gridworld/value_iteration.py
& $python gridworld/policy_iteration.py
& $python gym_gridworld/Qlearning_table.py
& $python gym_gridworld/PPO_gridworld.py
```

`basic_RL_algorithm/` 下的脚本运行结束后会自动打印每 20 回合滑动平均回报，并弹出 Return（含 20 轮平滑曲线）与 Loss 收敛曲线。网格世界 PPO 实验图保存在 `gym_gridworld/results/`。

---

## 网课代码与实验记录

最开始，我用已知的 Python 知识尝试定义边界惩罚、折扣因子、状态集合、运动规则（**The_world**），并用它们算出了一个随机 10 步路径的 return（**return_random**）。

### 随机走 1000 次 `just_try`

我当时还没有学到值迭代和策略迭代，于是按照自己的想法，多次随机找最大值。

一开始的办法比较直接。每次从 `s1` 出发，上、右、下、左、不动这五个 action 随机选一个。走到 `s9` 就结束这条轨迹，没走到就最多试 1000 步。每条轨迹都算一个折扣 return，最后从 1000 条里面挑回报最大的那条。

![随机走一千次找到的路](image/随机走一千次找到的路.png)

最后多次测试，得到的结果都是 `0.729`，于是我认定找到了最优路径。数字很好解释，按照这个路径，前三步没有撞墙也没有踩陷阱，reward 都是 0。第 4 步到终点拿到 `+1`。按笔记里写的，第几步拿到 reward，折扣指数就是步数减一。这里 $`\gamma = 0.9`$，所以：

```math
G_0 = 0 + \gamma \cdot 0 + \gamma^2 \cdot 0 + \gamma^3 \cdot 1 = 0.9^3 = 0.729
```

### 值迭代 `value_iteration`

我对视频里面讲的值迭代不是很清楚，于是自己按照原理写了一个代码。它会不断迭代，直到这次迭代的值与上一次差值小于一定程度才停，输出该轮、上一轮的值和总迭代次数。

![值迭代跑出来的值](image/值迭代跑出来的值.png)

之前的随机采样一到 `s9` 就会 `break`，值迭代和之后的策略迭代到了 `s9` 还可以一直选不动，每步拿 `+1`，直到每个 state value 收敛才会终止循环。在不断的 $`\gamma`$ 乘算下，算出来就是：

```math
v_*(s_1) = \gamma^3 + \gamma^4 + \gamma^5 + \cdots = \frac{\gamma^3}{1-\gamma} = 7.29
```

这个值也和第一章笔记里面 7.1 Discounted return 的结论一致（如果不设置终止，需要引入 $`\gamma`$），相比随机采样的 `0.729`，差的那个 10 倍就是这里的 $`1/(1-\gamma)`$。

### 策略迭代 `policy_iteration`

相比值迭代，策略迭代的思路是很清晰踏实的，就是找到每一个策略下精确的 state value，根据这个精确值寻找最好的策略，再把这个策略拿去迭代。

有意思的是，根据网课老师和弹幕所说，虽然策略迭代多了一个内层评估循环，但是在外层总轮数上是优于值迭代的。

![策略迭代跑出来的值](image/策略迭代跑出来的值.png)

但是从底层更新次数来看，相比值迭代更新了 1188 次 state value，策略迭代需要 1269 次 state value 更新，两者的收敛判据都是 `max(abs(v[k] - v_old[k]) for k in v) < 1e-6`。也就是说在这个小网格例子上，精确策略评估（每轮都迭代到 `1e-6`）在早期次优策略上消耗了不少更新次数，而值迭代相当于每轮只做 1 次评估就立刻改进策略（截断策略迭代），总价值更新次数反而略少。

---

## GridWorld PPO 实验分析

一开始不是很了解所谓的“环境”是什么，于是读 Gymnasium 说明手册，把之前写的网格世界设定（**The_world**）改写为标准 `gym.Env` 类（**gridworld_env**），并写了一个跑指定路线的测试代码（**grid_try**）。

之后尝试基于环境接口写值迭代（**grid_try_fail**），发现标准无模型环境接口不直接暴露状态转移概率，不适合硬写 DP，于是顺着文档学习无模型算法 PPO。随后参考 `CartPole` 训练流程（**train_cartpole**），写了自己的网格世界 PPO 训练代码（**PPO_gridworld**）；后续又陆续补充了基础蒙特卡洛（**MC_basic**）、带探索的蒙特卡洛（**MC_eps**）以及表格型 Q-learning（**Qlearning_table**）。

### 为什么加入随机起点 `gridworld_random_env`

![固定起点策略对了值不对](image/固定起点策略对了值不对.png)

按照设定，陷阱格是左下角，发现固定起点训练出的策略虽然能绕到终点，但部分格子的状态价值明显不对。原因是每次起点固定从左上角出发，策略一旦学会绕开陷阱后，训练轨迹就很少再覆盖陷阱格及其周边。

于是我加入了随机起点，让训练回合可以从任意非终点格开始（包括陷阱格），增加了对全状态空间的探索覆盖，状态价值与策略都恢复了正常：

![加了随机起点之后](image/加了随机起点之后.png)

### 种子问题

网课提到过特定参数下策略可能会选择穿过陷阱到达目标，我想实践验证一下，于是把陷阱挪到正中间，第一次训练使用 `seed=0`、撞墙惩罚为 `-1`，结果却非常反常：

![陷阱挪到中间seed0就崩了](image/陷阱挪到中间seed0就崩了.png)

底行中间的 `s8` 把向下撞墙排在第一（**53.8%**），向右到终点排在第二（**45.6%**），而且大量格子的 state value 明显偏离正常范围。

### 对比种子、撞墙惩罚与步数上限

我最初怀疑撞墙和踩陷阱同罚 `-1` 会让神经网络难以区分，于是系统对比了不同随机种子、加重撞墙惩罚以及限制回合步数上限。下表使用保存的策略逐格检查（从每个非终点格出发，每步选概率最高的动作，统计能到达终点的起点数）：

| 环境设置 | `seed=0` | `seed=1` | `seed=2` |
| :---: | ---: | ---: | ---: |
| 撞墙惩罚 `-1`，原配置 | 4/8 | 8/8 | 8/8 |
| 撞墙惩罚 `-5` | 8/8 | 8/8 | — |
| 撞墙惩罚 `-10` | 8/8 | 8/8 | — |
| 撞墙惩罚 `-1`，`max_steps=20` | 8/8 | — | — |

同样用 `-1` 的撞墙惩罚，换成 `seed=1` 或 `2` 后，八个起点都能到终点；保留 `seed=0`，把撞墙惩罚加重到 `-5` / `-10` 或将 `max_steps` 设为 `20` 后也都全部通过。

### 对 PPO 训练死循环与 `MC_eps` 的理解

结合 Actor-Critic 机制来看：Critic 预测的是**当前 Actor 策略下**的状态价值，而 Actor 又依赖 Critic 给出的优势估计来更新。在 `seed=0` 初始策略较极端且单回合步数上限过大时，智能体反复撞墙刷出大量负回报轨迹，导致 Critic 早期价值估计严重失真，反过来误导 Actor 在局部次优动作上越陷越深，形成恶性正反馈循环。

将回合上限缩减到 `20` 步及时截断劣质长轨迹后（其余设定不变：3×3 网格、随机起点、中央陷阱 `s5`、陷阱与撞墙奖励均为 `-1`、终点奖励 `+1`）：

![步数上限改成20之后](image/步数上限改成20之后.png)

`seed=0` 下从 8 个起点出发都能正常到达终点（代价是远离终点的左上角三格还未完全收敛到精确状态价值，但 `s8` 的策略和状态价值都恢复了正常）。

在后续手写 `MC_eps`、`DQN` 直至 `TRPO` 和 `PPO` 的过程中，也更加直观地体会到了折扣因子 $`\gamma`$、探索率 $`\varepsilon`$ 衰减、经验回放打乱相关性、以及重要性采样配合 Clip 约束步幅在打破这种训练不稳定循环中的具体作用。
