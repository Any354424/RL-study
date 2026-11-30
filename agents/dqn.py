import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    # Q(s;w)：输入一个状态，输出该状态下每个动作的Q值。

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        # state_dim: 状态向量维度
        # action_dim: 动作数
        # hidden_dim: 隐藏层神经元个数，默认128
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # (B, state_dim) -> (B, hidden_dim)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # (B, hidden_dim) -> (B, hidden_dim)
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # (B, hidden_dim) -> (B, action_dim)
        )
        # 输出形状：(B, action_dim)；单个状态是 (1, action_dim)
        '''
        [[a1 value,a2 value...a_dim value]第一组样本
        [a1 value,a2 value...a_dim value]第二组样本
        batch组]
        '''

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    #样本经验池：存 (s, a, r, s', terminated)，满了自动丢最旧的。
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)  # maxlen 满后自动淘汰最旧样本

    def add(self, state, action, reward, next_state, done):
        # 注意：这里的 done 存的是 terminated终点，不是 truncated超时，如果是两者or的那个会导致超时判为到达目的地
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        # 无放回均匀采样
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)  # 把 batch 个 tuple 转置成 5 组
        return {
            "state": np.array(s, dtype=np.float32),
            "action": np.array(a, dtype=np.int64),
            "reward": np.array(r, dtype=np.float32),
            "next_state": np.array(s2, dtype=np.float32),
            "done": np.array(d, dtype=np.float32),  # 实际是 terminated
        }
        #返回的是一个字典，每个变量名对应一个按顺序存了批次里面所有的元组
    def __len__(self):
        return len(self.buffer)


class DQN:
    """DQN = Q-learning + QNet + target network + replay buffer。"""

    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99,
                 batch_size=64, buffer_capacity=10000,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995,
                 target_update_freq=100, device="cpu"):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.device = torch.device(device)

        self.target_update_freq = target_update_freq  # 多少步更新target
        self.q = QNet(state_dim, action_dim).to(self.device)       # online Q(s; w)
        self.target = QNet(state_dim, action_dim).to(self.device)  # target Q(s; w-)
        self.target.load_state_dict(self.q.state_dict())           # 初始化时复制一份

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)   #使用adam优化
        self.buffer = ReplayBuffer(buffer_capacity)
        self.update_count = 0

    def action(self, state, explore=True):
        # ε-greedy：以 ε 概率随机，否则取 argmax Q
        if explore and random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        # QNet 要 (B, state_dim)，单个状态先 unsqueeze 成 (1, state_dim)
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():          # 选动作不需要梯度
            q_values = self.q(state)   # 取出该状态下的所有action value
        return int(q_values.argmax(dim=1).item()) #返回最大的下标

    def store(self, state, action, reward, next_state, terminated):     #存储
        self.buffer.add(state, action, reward, next_state, terminated)

    def update(self):
        batch = self.buffer.sample(self.batch_size)     #取总结好的字典

        states = torch.as_tensor(batch["state"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["action"], dtype=torch.int64, device=self.device).unsqueeze(1)  #从(num,)补到(num,1)，避免错误广播
        rewards = torch.as_tensor(batch["reward"], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(batch["next_state"], dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(batch["done"], dtype=torch.float32, device=self.device).unsqueeze(1)

        # 取出每个样本“实际执行的动作”对应的 Q(s,a)，形状 (B, 1)
        q_values = self.q(states).gather(1, actions)

        with torch.no_grad():  # target 不回传梯度，避免结果跟着跑，震荡发散
            # target 网络对 s' 的所有动作取最大 Q，形状 (B, 1)
            next_q = self.target(next_states).max(dim=1, keepdim=True)[0]
            # 终止状态不自举：target = r
            target = rewards + self.gamma * next_q * (1 - terminated)

        # 均方 TD error
        loss = F.mse_loss(q_values, target)

        # 标准三步
        self.optimizer.zero_grad()  # 清空上一步累积的梯度，否则会相加
        loss.backward()             # 反向传播，只算 online 网络的梯度
        self.optimizer.step()       # Adam 更新 online 参数

        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.sync_target()      #更新target

        return loss.item()

    def sync_target(self):
        # 把online的参数整体复制给 target
        self.target.load_state_dict(self.q.state_dict())

    def decay_epsilon(self):
        #减小探索率，注意不要减太快
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)