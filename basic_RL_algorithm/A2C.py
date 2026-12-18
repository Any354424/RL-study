"""
A2C
伪代码：

1.写好所有超参数
2.建Actor策略网络（输出动作概率）+ Critic价值网络（输出V(s)）
创建单步缓冲池（存 s, a, r, s', terminated，用完清空）
3.读取参数
创建Actor-Critic核心组件：Actor、Critic、两个优化器、单步池
按概率采样动作，建优化器
4.创建环境，创建对应Actor-Critic
无终止，在指定轮数内
    如果没有超时或者到达目标
        采样动作 -> 与环境交互 -> 存入单步样本
        尝试更新（算TD目标、优势、Actor loss、Critic loss）
    清空或由池封装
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
class A2CConfig:
    def __init__(self,
                 env_id="CartPole-v1",
                 seed=0,
                 episodes=1000,
                 lr_actor=1e-3,
                 lr_critic=1e-3,
                 gamma=0.99,
                 hidden=128,
                 device=None,
                 ):
        self.env_id = env_id
        self.seed = seed
        self.episodes = episodes
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.hidden = hidden
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. 核心组件 ====================
class Actor(nn.Module):
    '''策略网络：输出动作概率'''
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)


class Critic(nn.Module):
    '''价值网络：输出状态价值 V(s)'''
    def __init__(self, state_dim, hidden_dim):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class Buffer:
    '''单步经验池：存 s,a,r,s',terminated，update后清空。 不是一整条trajectory'''
    def __init__(self):
        self.states, self.actions, self.rewards, self.next_states, self.dones = [], [], [], [], []

    def add(self, state, action, reward, next_state, terminated):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(terminated)

    def get(self):
        return (np.array(self.states, dtype=np.float32),
                np.array(self.actions, dtype=np.int64),
                np.array(self.rewards, dtype=np.float32),
                np.array(self.next_states, dtype=np.float32),
                np.array(self.dones, dtype=np.float32))

    def clear(self):
        self.states, self.actions, self.rewards, self.next_states, self.dones = [], [], [], [], []

    def __len__(self):
        return len(self.states)

# ==================== 3. 算法核心 ====================
class A2CAgent:
    '''创建智能体'''
    def __init__(self, state_dim, act_dim, cfg):
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim

        self.device = cfg.device
        self.actor = Actor(state_dim, act_dim, cfg.hidden).to(self.device)
        self.critic = Critic(state_dim, cfg.hidden).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        self.buffer = Buffer()

    def store(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)

    @torch.no_grad()
    def select_action(self, state):
        # 按 Actor 输出概率采样
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(state_t).squeeze(0)
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        return int(action.item())

    def update(self):
        if len(self.buffer) == 0:
            return None

        states_np, actions_np, rewards_np, next_states_np, dones_np = self.buffer.get()

        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)
        '''
        DQN
         # 目标值：r + gamma * max_a' Q_target(s', a') * (1 - terminated)
        with torch.no_grad():
            next_q = self.target_net(next_state).max(dim=1).values
            target = reward + self.cfg.gamma * next_q * (1.0 - term)
        '''
        # Critic 目标：r + gamma * V(s') * (1 - terminated)
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(1)
            td_target = rewards + self.cfg.gamma * next_values * (1.0 - dones)

        # Critic loss：让 V(s) 逼近 td_target
        values = self.critic(states).squeeze(1)
        critic_loss = F.mse_loss(values, td_target)

        # Actor loss：最大化 log_prob * advantage（取负）
        advantage = td_target - values
        probs = self.actor(states)
        log_probs = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze(1))
        actor_loss = -(log_probs * advantage.detach()).mean()

        # 更新 Critic
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # 更新 Actor
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        self.buffer.clear()

        return {"actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "mean_return": rewards.sum().item()}

# ==================== 4. 训练主循环 ====================
def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = A2CAgent(state_dim, act_dim, cfg)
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

            agent.store(state, action, reward, next_state, terminated)  # 存单步样本，终止用 terminated
            state = next_state
            ep_return += reward

            # On-policy 每步都尝试更新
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
def plot_results(returns, logs, title="Actor-Critic on CartPole"):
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
        actor_losses = [d["actor_loss"] for d in logs]
        critic_losses = [d["critic_loss"] for d in logs]
        axes[1].plot(actor_losses, alpha=0.5, label="actor_loss")
        axes[1].plot(critic_losses, alpha=0.5, label="critic_loss")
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
    cfg = A2CConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"Actor-Critic on {cfg.env_id}")