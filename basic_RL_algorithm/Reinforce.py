"""
REINFORCE
伪代码：

1.写好所有超参数
2.建策略网络模板（输出动作概率）
创建单回合轨迹缓冲池模板（list，用完清空）
3.读取参数
创建REINFORCE核心组件：策略网络，单回合轨迹池
创建按概率采样动作，创建优化器
4.创建环境，创建对应REINFORCE
无终止，在指定轮数内
    如果没有超时或者到达目标
        采样动作 -> 与环境交互 -> 存入轨迹（state, action, reward）
        回合结束
    算每步折扣回报 G
    用 -log_prob * G 做 loss，反向传播
    清空轨迹池
5.绘制return原始折线和20轮求平均平滑曲线；绘制loss原始线
"""
import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ==================== 1. 超参数配置 ====================
class ReinforceConfig:
    def __init__(self,
                 env_id="CartPole-v1",
                 seed=0,
                 episodes=1000,
                 lr=1e-3,
                 gamma=0.99,
                 hidden=128,
                 device=None,
                 ):
        self.env_id = env_id
        self.seed = seed
        self.episodes = episodes
        self.lr = lr
        self.gamma = gamma
        self.hidden = hidden
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. 核心组件 ====================
class Net(nn.Module):
    '''策略网络：输入状态，出动作概率分布'''
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(Net, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        x = self.net(x)
        return F.softmax(x, dim=-1)   # 转为输出每个动作的概率


class TrajectoryBuffer:
    '''存储一条trajectory'''
    def __init__(self):
        self.states, self.actions, self.rewards = [], [], []

    def add(self, state, action, reward):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)

    def get(self):
        return (np.array(self.states, dtype=np.float32),
                np.array(self.actions, dtype=np.int64),
                np.array(self.rewards, dtype=np.float32))

    def clear(self):
        self.states, self.actions, self.rewards = [], [], []

    def __len__(self):
        return len(self.states)

# ==================== 3. 算法核心 ====================
class ReinforceAgent:
    '''创建智能体'''
    def __init__(self, state_dim, act_dim, cfg):
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim

        self.device = cfg.device
        self.policy_net = Net(state_dim, act_dim, cfg.hidden).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.lr)
        self.buffer = TrajectoryBuffer()

    def store(self, state, action, reward):
        self.buffer.add(state, action, reward)

    @torch.no_grad()
    def select_action(self, state):
        # 根据动作概率分布采样
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.policy_net(state_t).squeeze(0)         # (act_dim,)
        dist = torch.distributions.Categorical(probs=probs) # 以输入概率存储对应动作
        action = dist.sample()                              # 以对应概率取对应动作
        return int(action.item())

    def update(self):
        if len(self.buffer) == 0:
            return None

        # 统一从 buffer.get() 取出整条轨迹
        states_np, actions_np, rewards_np = self.buffer.get()

        # 计算折扣回报 G:G_t = r + γ * G_(t+1)
        returns = []
        G = 0.0
        for r in reversed(rewards_np):
            G = r + self.cfg.gamma * G
            returns.insert(0, G)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        # 转张量
        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)

        # 重算 log_prob = log π_θ(a_t|s_t)
        probs = self.policy_net(states)  # 计算概率
        log_probs = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze(1))  # 计算log π_θ(a_t|s_t)，也就是对(0,1)求ln，得到一个负值

        # 策略梯度 loss（取负号变最大化） ln概率结果*Q ，之和为了上升取-
        loss = -(log_probs * returns).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()   #θ = θ - 学习率 * loss的梯度 -> + (log π_θ(a_t|s_t)) * Q(a_t|s_t)的梯度

        # 清空轨迹池
        self.buffer.clear()

        return {"loss": loss.item(), "mean_return": returns.mean().item()}

# ==================== 4. 训练主循环 ====================
def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = ReinforceAgent(state_dim, act_dim, cfg)
    # 记录过程
    returns, logs = [], []
    # 开始迭代，初始化环境
    for ep in range(cfg.episodes):
        state, _ = env.reset(seed=cfg.seed + ep)
        ep_return, done = 0.0, False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward)   # 存当前步，这里面是trajectory，不是四元组+1
            state = next_state
            ep_return += reward

        # On-policy：每回合结束更新一次
        info = agent.update()
        if info is not None:
            logs.append(info)

        returns.append(ep_return)
        # 每20轮反馈一次当前轮数，当前平均值
        if (ep + 1) % 20 == 0:
            avg = sum(returns[-20:]) / 20
            print(f"Ep {ep+1:4d} | AvgReturn: {avg:.1f}")

    env.close()
    return returns, logs


# ==================== 5. 结果展示 ====================
def plot_results(returns, logs, title="REINFORCE on CartPole"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(returns, alpha=0.3, label="return")
    if len(returns) >= 20:
        ma = np.convolve(returns, np.ones(20) / 20, mode="valid")
        axes[0].plot(range(19, len(returns)), ma, label="avg 20")
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("return")
    axes[0].set_title("Return")
    axes[0].legend()

    if logs:
        losses = [d["loss"] for d in logs]
        axes[1].plot(losses, alpha=0.6, color="steelblue", label="loss")
        axes[1].set_xlabel("episode (update)")
        axes[1].set_ylabel("loss")
        axes[1].set_title("Loss")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "no logs", ha="center")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = ReinforceConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"REINFORCE on {cfg.env_id}")