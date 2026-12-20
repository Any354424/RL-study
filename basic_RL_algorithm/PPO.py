"""
PPO (Proximal Policy Optimization - Clip 版)
相对 TRPO 的核心改动：
1. 删掉二阶优化（HVP / 共轭梯度 / 线搜索），Actor 换回普通 Adam 优化器
2. 用 clip 将重要性采样比率 ratio 限制在 [1-eps, 1+eps]，防止策略更新步幅过大
3. 同一条轨迹数据可以重复更新 epochs 轮，样本利用率大幅提升

伪代码：
1. 写好所有超参数
2. 建 Actor（策略网络）+ Critic（状态价值网络）+ 单回合轨迹池
3. 创建 PPO 核心组件：Actor、Critic、两个优化器、轨迹池
4. 每回合采样整条轨迹 -> 算 GAE 优势 -> 固定 old_log_probs -> 循环 epochs 轮用 Clip 更新 Actor、MSE 更新 Critic -> 清空轨迹池
5. 绘制 Return（原始 + 20 轮滑动平均）与 Actor/Critic Loss
"""
import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ==================== 1. 超参数配置 ====================
class PPOConfig:
    def __init__(self,
                 env_id="CartPole-v1",
                 seed=0,
                 episodes=1000,
                 lr_actor=1e-3,
                 lr_critic=1e-2,
                 gamma=0.98,
                 lmbda=0.95,      # GAE 参数
                 epochs=10,       # 同一批轨迹重复更新的轮数
                 eps=0.2,         # Clip 截断范围 [1-eps, 1+eps]
                 hidden=128,
                 device=None,
                 ):
        self.env_id = env_id
        self.seed = seed
        self.episodes = episodes
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs
        self.eps = eps
        self.hidden = hidden
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 2. 核心组件 ====================
class Actor(nn.Module):
    '''策略网络：输入状态，输出动作概率分布'''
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
    '''价值网络：输入状态，输出状态价值 V(s)'''
    def __init__(self, state_dim, hidden_dim):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class TrajectoryBuffer:
    '''单回合轨迹缓冲池：存 s, a, r, s', terminated，回合末用完清空'''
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
class PPOAgent:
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
        self.buffer = TrajectoryBuffer()

    def store(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)

    @torch.no_grad()
    def select_action(self, state, eval_mode=False):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(state_t).squeeze(0)
        if eval_mode:
            return int(probs.argmax().item())
        dist = torch.distributions.Categorical(probs=probs)
        return int(dist.sample().item())

    def compute_advantage(self, td_delta):
        '''GAE（广义优势估计）：A_t = delta_t + gamma * lambda * A_(t+1)'''
        adv_list = []
        adv = 0.0
        for delta in reversed(td_delta.detach().cpu().numpy()):
            adv = self.cfg.gamma * self.cfg.lmbda * adv + float(delta)
            adv_list.append(adv)
        adv_list.reverse()
        return torch.as_tensor(adv_list, dtype=torch.float32, device=self.device)

    def update(self):
        if len(self.buffer) == 0:
            return None

        states_np, actions_np, rewards_np, next_states_np, dones_np = self.buffer.get()
        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)

        # 1. 计算 TD 目标与 GAE 优势（全部截断梯度，作为固定目标）
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(-1)
            td_target = rewards + self.cfg.gamma * next_values * (1.0 - dones)
            old_values = self.critic(states).squeeze(-1)
            td_delta = td_target - old_values
            advantages = self.compute_advantage(td_delta)

            # 2. 固定更新前的旧策略 log_prob（绝不参与梯度）
            old_dists = torch.distributions.Categorical(probs=self.actor(states))
            old_log_probs = old_dists.log_prob(actions)

        # 3. 拿同一批数据循环更新 epochs 轮
        actor_loss_sum, critic_loss_sum = 0.0, 0.0
        for _ in range(self.cfg.epochs):
            # 重新前向计算新策略的 log_prob 与比率 ratio = pi_new / pi_old
            dists = torch.distributions.Categorical(probs=self.actor(states))
            log_probs = dists.log_prob(actions)
            ratio = torch.exp(log_probs - old_log_probs)

            # PPO-Clip 核心目标：取未截断与截断后的较小值，再取负号做梯度下降
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.eps, 1.0 + self.cfg.eps) * advantages
            actor_loss = -torch.mean(torch.min(surr1, surr2))

            # Critic 同样在循环里重新前向，拟合固定的 td_target
            values = self.critic(states).squeeze(-1)
            critic_loss = F.mse_loss(values, td_target)

            self.actor_opt.zero_grad()
            self.critic_opt.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_opt.step()
            self.critic_opt.step()

            actor_loss_sum += actor_loss.item()
            critic_loss_sum += critic_loss.item()

        # 4. On-policy：更新完清空轨迹池
        self.buffer.clear()

        return {
            "actor_loss": actor_loss_sum / self.cfg.epochs,
            "critic_loss": critic_loss_sum / self.cfg.epochs,
        }

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])

# ==================== 4. 训练主循环 ====================
def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = PPOAgent(state_dim, act_dim, cfg)

    returns, logs = [], []
    for ep in range(cfg.episodes):
        state, _ = env.reset(seed=cfg.seed + ep)
        ep_return, done = 0.0, False

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, terminated)
            state = next_state
            ep_return += reward

        # On-policy：每回合结束更新一次（内部循环 epochs 轮）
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
def plot_results(returns, logs, title="PPO on CartPole"):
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
        axes[1].plot(actor_losses, alpha=0.6, label="actor_loss")
        axes[1].plot(critic_losses, alpha=0.6, label="critic_loss")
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
    cfg = PPOConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"PPO on {cfg.env_id}")