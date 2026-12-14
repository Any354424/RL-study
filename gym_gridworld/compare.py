"""
对比 Tabular Q-learning 和 DQN 在不同 episode 下的 |Q - Q*|。

输出：
1. q_error_heatmap.png：
   2 行（Tabular / DQN）× 3 列（1000 / 3000 / 5000 eps）的热力图，
   颜色 = |Q - Q*|，用 log 色标，避免 DQN 的小误差被 Tabular 的大误差盖住。
2. 终端表格：
   每个设置下，从每个非终点状态出发跑贪心策略的成功率 / 平均步数 / 失败状态，
   用来抓“Q 误差小但策略错”的 near-tie（比如 s6 选“停”）。
"""
import sys

# 让脚本无论从哪里运行，都能 import 到这三个目录
sys.path.insert(0, r"D:\RL study")
sys.path.insert(0, r"D:\RL study\agents")
sys.path.insert(0, r"D:\RL study\gym_gridworld")

import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from Qlearning_table import main as train_tabular
from agents.train_dqn import main as train_dqn
from gridworld_random_env import GridWorldRandomEnv

SIDE = 3
GOAL = SIDE * SIDE - 1
EPISODES = [1000, 3000, 5000]


def make_env():
    """创建一个 3x3 的确定性 gridworld。"""
    return GridWorldRandomEnv(
        side=SIDE,
        boundary_punish=-1,
        traps={4: -1},
        max_steps=100,
        random_start=True,
    )


def value_iteration(env, gamma=0.99):
    """在确定性 env 上做值迭代，返回 q*（9x5）。"""
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    goal = env.goal_state

    # 1. 建模型：model[(s,a)] = (s', r, terminated)
    #    env 是确定性的，所以每个 (s,a) 走一步就够。
    model = {}
    for s in range(n_states):
        if s == goal:          # 终点不选动作
            continue
        for a in range(n_actions):
            env.reset(options={"start_state": s})   # 把 agent 放到 s
            s2, r, terminated, truncated, _ = env.step(a)  # 走一步，拿 s', r
            model[(s, a)] = (s2, r, terminated)

    # 2. 值迭代：V(s) = max_a [r + gamma * (1-terminated) * V(s')]
    V = np.zeros(n_states)
    while True:
        V_new = V.copy()
        for s in range(n_states):
            if s == goal:
                continue
            q_values = []
            for a in range(n_actions):
                s2, r, terminated = model[(s, a)]
                # 终止状态不自举：target = r
                q_values.append(r + gamma * (1 - terminated) * V[s2])
            V_new[s] = max(q_values)

        # 收敛判断：V 不再变化
        if np.max(np.abs(V_new - V)) < 1e-8:
            V = V_new
            break
        V = V_new

    # 3. 用收敛的 V 算 q*
    Q = np.zeros((n_states, n_actions))
    for s in range(n_states):
        if s == goal:
            continue
        for a in range(n_actions):
            s2, r, terminated = model[(s, a)]
            Q[s, a] = r + gamma * (1 - terminated) * V[s2]
    return Q


def evaluate_policy(q_table, env):
    """从每个非终点状态出发，跑贪心策略，返回成功率和平均步数。

    这一步专门抓“Q 误差小但策略错”的情况：
    比如 s6 的 Q(s6,停) 和 Q(s6,右) 只差 0.001，
    热力图看不出来，但从 s6 出发会原地循环到截断。
    """
    n_states = env.observation_space.n
    goal = env.goal_state

    wins = 0
    steps_list = []
    failed_states = []

    for s in range(n_states):
        if s == goal:          # 终点不作为起点
            continue

        state, _ = env.reset(options={"start_state": s})
        steps = 0
        done = False

        while not done:
            action = int(q_table[state].argmax())   # 贪心，不加探索
            state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            done = terminated or truncated

        steps_list.append(steps)
        if terminated:
            wins += 1
        else:
            failed_states.append(s)   # 超时 = 没到终点

    return {
        "success_rate": wins / (n_states - 1),
        "mean_steps": float(np.mean(steps_list)),
        "failed_states": failed_states,
    }


def main():
    # 固定随机种子，保证可复现
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    # 1. 训练：每个 episode 数各训一次 Tabular 和 DQN
    q_tabs, q_dqns = [], []
    for eps in EPISODES:
        print(f"[train] Tabular, episodes={eps} ...")
        q_tabs.append(train_tabular(episodes=eps, seed=0)["q_table"])

        print(f"[train] DQN, episodes={eps} ...")
        q_dqns.append(train_dqn(episodes=eps, seed=0)["q_table"])

    # 2. 值迭代算 q*
    print("[eval] value iteration ...")
    env = make_env()
    q_star = value_iteration(env)
    env.close()

    # 3. 终点行对比较没意义，全部置 0
    for q in q_tabs + q_dqns + [q_star]:
        q[GOAL] = 0.0

    # 4. 算 |Q - Q*|
    err_tab = [np.abs(q - q_star) for q in q_tabs]
    err_dqn = [np.abs(q - q_star) for q in q_dqns]

    # 打印每个 panel 的最大误差，避免“全白”误判
    print("\nmax |Q - Q*|:")
    for eps, e_tab, e_dqn in zip(EPISODES, err_tab, err_dqn):
        print(f"  {eps:5d} eps | Tabular {e_tab.max():.4f} | DQN {e_dqn.max():.4f}")

    # 5. 画热力图（log 色标）
    #    LogNorm 需要正数，所以 +1e-6；vmin=1e-4 让 0 误差显示为白色。
    vmax = max(e.max() for e in err_tab + err_dqn)
    norm = LogNorm(vmin=1e-4, vmax=max(vmax, 1e-3))

    fig, axes = plt.subplots(
        2, len(EPISODES),
        figsize=(4 * len(EPISODES), 8),
        constrained_layout=True,   # 自动给 colorbar 留位置，避免遮挡
    )

    for row, (errs, name) in enumerate([(err_tab, "Tabular"), (err_dqn, "DQN")]):
        for col, eps in enumerate(EPISODES):
            ax = axes[row, col]
            # +1e-6：log 不能处理 0
            im = ax.imshow(
                errs[col] + 1e-6,
                cmap="Reds",
                norm=norm,
                aspect="auto",
            )
            ax.set_title(f"{name}, {eps} eps")
            ax.set_xlabel("action")
            ax.set_ylabel("state")

    # colorbar 放在整张图右侧，不遮任何面板
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.8,
        label="|Q - Q*| (log scale)",
    )
    fig.suptitle("Q error vs Q*: Tabular vs DQN")
    plt.savefig("q_error_heatmap.png", dpi=200)
    plt.show()

    # 6. 策略评估：从每个状态出发，抓 near-tie 错误
    print("\npolicy evaluation (from every non-goal state):")
    eval_env = make_env()
    for eps, q_tab, q_dqn in zip(EPISODES, q_tabs, q_dqns):
        tab = evaluate_policy(q_tab, eval_env)
        dqn = evaluate_policy(q_dqn, eval_env)
        print(
            f"  {eps:5d} eps | "
            f"Tabular success={tab['success_rate']:.2f}, "
            f"steps={tab['mean_steps']:.2f}, fail={tab['failed_states']} | "
            f"DQN success={dqn['success_rate']:.2f}, "
            f"steps={dqn['mean_steps']:.2f}, fail={dqn['failed_states']}"
        )
    eval_env.close()


if __name__ == "__main__":
    main()