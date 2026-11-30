import random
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

def main():
    side = 3  # 修改模型
    random_start = True  # 是否随机起点
    boundary_punish = -1  # 边界惩罚
    max_steps = 100  # 最大步数
    episode_n = 5000    #迭代步数
    random.seed(0)  # 种子

    env = GridWorldRandomEnv(  # 创建模型
        side=side,
        boundary_punish=boundary_punish,
        traps={4: -1},
        max_steps=max_steps,
        random_start=random_start)
    env.reset(seed=0)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    agent = TabularQ(n_states, n_actions)   #创建q表格

    for episode in range(episode_n):
        state, _ = env.reset()
        done = False
        while not done:
            action = agent.action(state)    #eps-greedy选动作
            next_state, reward, terminated, truncated, _ = env.step(action)   #走一步
            done = terminated or truncated  #判断是否结束
            agent.update(state, action, reward, next_state, terminated) #更新q表
            state = next_state  #更新状态
        agent.decay_epsilon()   #减小探索率

    wins = 0    #成功次数
    for _ in range(100):
        state, _ = env.reset()
        done = False
        while not done:
            action = int(np.argmax(agent.Q[state]))     #选最大动作
            state, reward, terminated, truncated, _ = env.step(action)  #走最优动作
            done = terminated or truncated
        wins += int(reward > 0)     #如果得到了正数奖励（环境里只有终点）

    print("success rate:", wins / 100)
    print(agent.Q)


if __name__ == "__main__":
    main()