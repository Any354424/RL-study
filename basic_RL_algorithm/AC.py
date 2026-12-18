"""
Actor-Critic 基础版（Critic 估 Q(s,a)）
伪代码：

1.写好所有超参数
2.建Actor策略网络（输出动作概率）+ Critic动作价值网络（输出 Q(s,a)）
创建单步缓冲池（存 s, a, r, s', a', terminated，用完清空）
3.读取参数
创建AC核心组件：Actor、Critic、两个优化器、单步池
按概率采样动作，再采样下一动作用于 TD 目标
4.创建环境，创建对应AC
无终止，在指定轮数内
    如果没有超时或者到达目标
        采样动作 -> 与环境交互 -> 存单步样本
        用 Critic 估 Q(s,a) 作为权重更新 Actor
        用 TD 目标更新 Critic
    清空单步池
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
class ACConfig:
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
    '''策略网络：输出动作概率 π(a|s)'''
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
    '''动作价值网络：输入 s 和 a，输出 Q(s,a)'''
    def __init__(self, state_dim, action_dim, hidden_dim):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action):
        # 把动作做 one-hot，再与状态拼接
        act_onehot = F.one_hot(action.long(), num_classes=self.net[0].in_features - state.shape[1]).float()
        x = torch.cat([state, act_onehot], dim=-1)
        return self.net(x).squeeze(-1)


class Buffer:
    '''单步缓冲：存一步 (s, a, r, s', a', terminated)，用完清空'''
    def __init__(self):
        self.state, self.action, self.reward = None, None, None
        self.next_state, self.next_action, self.terminated = None, None, None

    def add(self, state, action, reward, next_state, next_action, terminated):
        self.state = state
        self.action = action
        self.reward = reward
        self.next_state = next_state
        self.next_action = next_action
        self.terminated = terminated

    def get(self):
        return (np.array([self.state], dtype=np.float32),
                np.array([self.action], dtype=np.int64),
                np.array([self.reward], dtype=np.float32),
                np.array([self.next_state], dtype=np.float32),
                np.array([self.next_action], dtype=np.int64),
                np.array([self.terminated], dtype=np.float32))

    def clear(self):
        self.state = self.action = self.reward = None
        self.next_state = self.next_action = self.terminated = None

    def __len__(self):
        return 0 if self.state is None else 1

# ==================== 3. 算法核心 ====================
class ACAgent:
    def __init__(self, state_dim, act_dim, cfg):
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim

        self.device = cfg.device
        self.actor = Actor(state_dim, act_dim, cfg.hidden).to(self.device)
        self.critic = Critic(state_dim, act_dim, cfg.hidden).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

        self.buffer = Buffer()

    def store(self, state, action, reward, next_state, next_action, terminated):
        self.buffer.add(state, action, reward, next_state, next_action, terminated)

    @torch.no_grad()
    def select_action(self, state):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(state_t).squeeze(0)
        dist = torch.distributions.Categorical(probs=probs)
        return int(dist.sample().item())

    def update(self):
        if len(self.buffer) == 0:
            return None

        state_np, action_np, reward_np, next_state_np, next_action_np, term_np = self.buffer.get()
        state = torch.as_tensor(state_np, dtype=torch.float32, device=self.device)
        action = torch.as_tensor(action_np, dtype=torch.int64, device=self.device)
        reward = torch.as_tensor(reward_np, dtype=torch.float32, device=self.device)
        next_state = torch.as_tensor(next_state_np, dtype=torch.float32, device=self.device)
        next_action = torch.as_tensor(next_action_np, dtype=torch.int64, device=self.device)
        term = torch.as_tensor(term_np, dtype=torch.float32, device=self.device)

        # 当前 Q(s,a)
        q = self.critic(state, action)                                   # (1,)

        # 目标 Q：r + gamma * Q(s',a') * (1 - terminated)
        with torch.no_grad():
            next_q = self.critic(next_state, next_action)                # (1,)
            target = reward + self.cfg.gamma * next_q * (1.0 - term)

        # Critic loss：让 Q(s,a) 逼近 target
        critic_loss = F.mse_loss(q, target)

        # Actor loss：直接用 Q(s,a) 当权重（取负号变最大化）
        probs = self.actor(state)                       # (1, act_dim)
        log_prob = torch.log(probs.gather(1, action.unsqueeze(1)).squeeze(1))  # (1,)
        actor_loss = -(log_prob * q.detach()).mean()

        # 更新 Actor
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # 更新 Critic
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        self.buffer.clear()

        return {"actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "mean_q": q.mean().item()}

# ==================== 4. 训练主循环 ====================
def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = ACAgent(state_dim, act_dim, cfg)
    returns, logs = [], []

    for ep in range(cfg.episodes):
        state, _ = env.reset(seed=cfg.seed + ep)
        ep_return, done = 0.0, False

        # 先采第一步动作
        action = agent.select_action(state)

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 采下一步动作（用于 Critic 的 Q(s',a') 目标
            next_action = agent.select_action(next_state)

            agent.store(state, action, reward, next_state, next_action, terminated)
            state = next_state
            action = next_action
            ep_return += reward

            # 每步立即更新
            info = agent.update()
            if info is not None:
                logs.append(info)

        returns.append(ep_return)
        if (ep + 1) % 20 == 0:
            avg = sum(returns[-20:]) / 20
            print(f"Ep {ep+1:4d} | AvgReturn: {avg:.1f}")

    env.close()
    return returns, logs


# ==================== 5. 结果展示 ====================
def plot_results(returns, logs, title="Actor-Critic(Q) on CartPole"):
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
    cfg = ACConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"Actor-Critic(Q) on {cfg.env_id}")