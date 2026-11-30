import sys
import numpy as np
from pathlib import Path
import random
import torch
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(r"D:\RL study\gym_gridworld")   # 让 import 找到 env
from dqn import DQN
from gridworld_random_env import GridWorldRandomEnv


def one_hot(state, n_states):   #神经网络转为表格形式，输出一个[0,0,1,0,0]的数组
    v = np.zeros(n_states, dtype=np.float32)
    v[state] = 1.0
    return v

def main():
    side = 3  # 修改模型
    random_start = True  # 是否随机起点
    boundary_punish = -1  # 边界惩罚
    max_steps = 100  # 最大步数
    episode_n=5000
    random.seed(0)  # 种子
    torch.manual_seed(0)
    env = GridWorldRandomEnv(  # 创建模型
        side=side,
        boundary_punish=boundary_punish,
        traps={4: -1},
        max_steps=max_steps,
        random_start=random_start)
    env.reset(seed=0)
    n_states = env.observation_space.n      # 9
    n_actions = env.action_space.n          # 5

    agent = DQN(n_states, n_actions, device="cpu")
    warmup = 500    #预热，积攒步数

    for episode in range(episode_n):
        state, _ = env.reset()
        done = False
        while not done:
            #采集所需的5个量
            s = one_hot(state, n_states)
            action = agent.action(s)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            s2 = one_hot(next_state, n_states)

            agent.store(s, action, reward, s2, terminated)      #存到buffer里面

            if len(agent.buffer) >= warmup:     #如果量足够了
                agent.update()

            state = next_state

        agent.decay_epsilon()

    wins = 0
    for _ in range(100):
        state, _ = env.reset()
        done = False
        while not done:
            s = one_hot(state, n_states)
            action = agent.action(s, explore=False)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        wins += int(reward > 0)

    print("success rate:", wins / 100)
    print("\n每个状态 s 的 Q 值表 (5 个动作):")
    for s_idx in range(n_states - 1):
        s_vec = one_hot(s_idx, n_states)
        s_tensor = torch.as_tensor(s_vec, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = agent.q(s_tensor).squeeze(0).cpu().numpy()
        q_str = [f"{v:.8f}" for v in q_vals]
        print(f"s={s_idx}: {q_str}")

if __name__ == "__main__":
    main()