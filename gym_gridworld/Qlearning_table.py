import random
from time import perf_counter
import numpy as np
import gymnasium as gym
from gridworld_random_env import GridWorldRandomEnv

class TabularQ:     #定义Q表格
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.Q = np.zeros((n_states, n_actions))
        self.lr = lr        #学习率
        self.gamma = gamma      #折扣因子
        self.epsilon = epsilon  #探索率
        self.epsilon_min = epsilon_min  #最小探索率
        self.epsilon_decay = epsilon_decay  #探索衰减率

    def action(self, state):    #eps-greedy通用版
        if random.random() < self.epsilon:
            return random.randrange(self.Q.shape[1])    #shape为n-state,n-action，这边取出action的数量随机取
        return int(np.argmax(self.Q[state]))        #否则输出最大的那个

    def update(self, state, action, reward, next_state, terminated):        #更新
        target = reward + self.gamma * np.max(self.Q[next_state]) * (1 - terminated)    #TD target=r+gamma*下一步的最优行动价值，如果结束了
        self.Q[state, action] += self.lr * (target - self.Q[state, action])     #-error=-predicate+target,乘以学习率，进行修正

    def decay_epsilon(self):    #减小探索性，增加最优性
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def main(episodes=5000, seed=0, on_episode_end=None):
    """训练后返回 Q 表、评估成功率、每回合步数和训练秒数。

    可选的 on_episode_end(episode, steps) 接收从 1 开始的回合号和本回合步数。
    """
    if episodes < 1:
        raise ValueError("episodes 必须大于 0")
    side = 3  # 修改模型
    random_start = True  # 是否随机起点
    boundary_punish = -1  # 边界惩罚
    max_steps = 100  # 最大步数
    random.seed(seed)  # 种子

    env = GridWorldRandomEnv(  # 创建模型
        side=side,
        boundary_punish=boundary_punish,
        traps={4: -1},
        max_steps=max_steps,
        random_start=random_start)
    env.reset(seed=seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    agent = TabularQ(n_states, n_actions)   #创建q表格

    episode_steps = []
    train_start = perf_counter()
    for episode in range(1, episodes + 1):
        steps = 0
        state, _ = env.reset()
        done = False
        while not done:
            action = agent.action(state)    #eps-greedy选动作
            next_state, reward, terminated, truncated, _ = env.step(action)   #走一步
            steps += 1
            done = terminated or truncated  #判断是否结束
            agent.update(state, action, reward, next_state, terminated) #更新q表
            state = next_state  #更新状态
        agent.decay_epsilon()   #减小探索率
        episode_steps.append(steps)
        if on_episode_end is not None:
            on_episode_end(episode, steps)
    train_seconds = perf_counter() - train_start


    q_table = agent.Q

    wins = 0
    for _ in range(100):
        state, _ = env.reset()
        while True:
            action = int(q_table[state].argmax())
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                wins += int(terminated)
                break
    env.close()

    return {
        "q_table": q_table,
        "success_rate": wins / 100,
        "episode_steps": episode_steps,
        "train_seconds": train_seconds,
    }


if __name__ == "__main__":
    result = main()
    print("success rate:", result["success_rate"])
    print(result["q_table"])
