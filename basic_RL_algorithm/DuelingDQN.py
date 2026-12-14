"""
DuelingDQN
伪代码：

1.写好所有超参数
2.建神经网络模板
创建存放样本的样本缓冲池模板
3.读取参数
创建DQN核心组件：两个神经网络，经验回放池
创建从探索到贪婪的eps动作选取，创建神经网络优化
4.创建环境，创建对应DQN
无终止，在指定轮数内
    如果没有超时或者到达目标
        向样本池里面存入四元+是否终点
        尝试更新
        一段时间更新目标函数
5.绘制return原始折线和20轮求平均平滑曲线；绘制loss原始线
"""
import random
import collections
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ==================== 1. 超参数配置  ====================
class DuelingDQNConfig:
    def __init__(self,
                 env_id="CartPole-v1",
                 seed=0,
                 episodes=300,
                 lr=1e-3,
                 gamma=0.99,
                 epsilon_start=0.99,
                 epsilon_end=0.01,
                 epsilon_decay=0.9995,
                 hidden=128,
                 buffer_size=10000,
                 batch_size=64,
                 start_size=500,
                 target_update=100,
                 device=None,
                 ):
        self.env_id = env_id
        self.seed = seed
        self.episodes = episodes
        self.lr = lr
        self.gamma = gamma
        self.epsilon_start=epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.hidden = hidden
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.start_size = start_size
        self.target_update = target_update
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
# ==================== 2. 核心组件  ====================
class Net(torch.nn.Module):
    '''神经网络模板'''
    def __init__(self, state_dim, action_dim, hidden_dim):  #对应输入数量，隐藏层参数，输出数量
        super(Net, self).__init__()
        # 共享特征提取层（可选，这里保留一层）
        self.feature = nn.Sequential(
            torch.nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        # 状态价值支路 V(s)：输出 1 个值
        self.value_head = nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )
        # 优势支路 A(s,a)：输出每个动作的优势
        self.adv_head = nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            torch.nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        feat = self.feature(x)
        v = self.value_head(feat)                      # (B, 1)
        a = self.adv_head(feat)                        # (B, action_dim)
        #  核心合并公式：Q = V + (A - mean(A))
        q = v + a - a.mean(dim=1, keepdim=True)
        return q


class ReplayBuffer:
    ''' 经验回放池 '''

    # 滚动更新队列,先进先出
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    # 将数据加入缓冲池
    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    # 从buffer中均匀随机采样,数量为batch_size
    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        #不修改类型会报错，done要用于运算。先从元组转为数组，再修改类型
        return (np.array(state, dtype=np.float32),
                np.array(action, dtype=np.int64),
                np.array(reward, dtype=np.float32),
                np.array(next_state, dtype=np.float32),
                np.array(done, dtype=np.float32))

    # 获取目前buffer中数据的数量
    def __len__(self):
        return len(self.buffer)

# ==================== 3. 算法核心  ====================
class DuelingDQNAgent:
    '''创建智能体'''
    def __init__(self, state_dim, act_dim, cfg):
        #保存参数
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim

        #创建学习神经网络和目标神经网络
        self.device = cfg.device
        self.q_net = Net(state_dim, act_dim, cfg.hidden).to(self.device)
        self.target_net = Net(state_dim, act_dim, cfg.hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        #选择优化器，建立样本池
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size)

        #初始化探索率
        self.update_count = 0
        self.epsilon = cfg.epsilon_start

    def store(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)

    @torch.no_grad()
    def select_action(self, state):
        # ε-greedy 探索
        if random.random() < self.epsilon:
            return random.randrange(self.act_dim)
        state_t = torch.as_tensor(state, dtype=torch.float32).to(self.device).unsqueeze(0)
        q_values = self.q_net(state_t)
        return int(q_values.argmax(dim=1).item())
    def update(self):
        # 从样本池取数据 -> 算学习预测值和目标预测值 -> 算 Loss -> 反向传播 -> 返回 Loss
        if len(self.buffer) < self.cfg.start_size:
            return None

        state, act, reward, next_state, term = self.buffer.sample(self.cfg.batch_size)
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        act = torch.as_tensor(act, dtype=torch.int64, device=self.device)
        reward = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        next_state = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
        term = torch.as_tensor(term, dtype=torch.float32, device=self.device)

        # 当前预测值Q(s,a)
        q = self.q_net(state).gather(1, act.unsqueeze(1)).squeeze(1)

        # 目标值：r + gamma * max_a' Q_target(s', a') * (1 - terminated)
        with torch.no_grad():
            next_q = self.target_net(next_state).max(dim=1).values
            target = reward + self.cfg.gamma * next_q * (1.0 - term)

        #(input-target)^2取当前batch平均
        loss = F.mse_loss(q, target)

        # 标准三步:清空梯度，反向传播，优化策略
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 更新目标函数
        self.update_count += 1
        if self.update_count % self.cfg.target_update == 0:
            self.sync_target()

        # 衰减探索率
        self.epsilon = max(self.cfg.epsilon_end,
                           self.epsilon * self.cfg.epsilon_decay)

        return {"loss": loss.item(), "mean_q": q.mean().item(), "epsilon": self.epsilon}

    # 更新目标神经网络
    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

# ==================== 4. 训练主循环 ====================
def train(cfg):
    #创建环境，读取环境中状态和动作维度数量,创建智能体
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = DuelingDQNAgent(state_dim, act_dim, cfg)
    #记录过程
    returns, logs = [], []
    #开始迭代，初始化环境
    for ep in range(cfg.episodes):
        state, _ = env.reset(seed=cfg.seed + ep)
        ep_return, done = 0.0, False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, terminated)  # 存储样本，超时不计入终止条件
            state = next_state
            ep_return += reward

            # 更新，如果数量不达标就放弃
            info = agent.update()
            if info is not None:
                logs.append(info)

        returns.append(ep_return)
        #每20轮反馈一次当前轮数，当前平均值，当前探索率
        if (ep + 1) % 20 == 0:
            avg = sum(returns[-20:]) / 20
            print(f"Ep {ep+1:3d} | AvgReturn: {avg:.1f} | epsilon: {agent.epsilon:.3f}")

    env.close()
    return returns, logs


# ==================== 5. 结果展示 ====================
def plot_results(returns, logs, title="DuelingDQN on CartPole"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 左：Return 单点 + 20一次平均
    axes[0].plot(returns, alpha=0.3, label="return")
    if len(returns) >= 20:
        ma = np.convolve(returns, np.ones(20) / 20, mode="valid")
        axes[0].plot(range(19, len(returns)), ma, label="avg 20")
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("return")
    axes[0].set_title("Return")
    axes[0].legend()

    # 右：看loss是否收敛平稳
    if logs:
        losses = [d["loss"] for d in logs]
        axes[1].plot(losses, alpha=0.6, color="steelblue", label="loss")
        axes[1].set_xlabel("update step")
        axes[1].set_ylabel("loss")
        axes[1].set_title("Loss")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "no logs", ha="center")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = DuelingDQNConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"DuelingDQN on {cfg.env_id}")