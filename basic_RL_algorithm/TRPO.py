"""
TRPO (Trust Region Policy Optimization)
相对 A2C 的核心改动：
1. 引入 GAE（广义优势估计）替代单步 TD 误差
2. Actor 不用 Adam，改用“共轭梯度求方向 + KL 约束线性搜索”更新参数（保证策略更新步幅不过大）
3. On-policy 回合末批量更新，更新完清空轨迹池

伪代码：
1. 写好所有超参数
2. 建 Actor（策略网络）+ Critic（状态价值网络）+ 单回合轨迹池
3. 创建 TRPO 核心组件：Actor、Critic、Critic 优化器（Actor 无优化器）、轨迹池
4. 每回合采样整条轨迹 -> 算 GAE 优势 -> Adam 更新 Critic -> 共轭梯度+线搜索更新 Actor -> 清空轨迹池
5. 绘制 Return（原始 + 20 轮滑动平均）与 Critic Loss
"""
import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import matplotlib.pyplot as plt

# ==================== 1. 超参数配置 ====================
class TRPOConfig:
    def __init__(self,
                 env_id="CartPole-v1",
                 seed=0,
                 episodes=500,
                 lr_critic=1e-2,
                 gamma=0.98,
                 lmbda=0.95,          # GAE 参数
                 kl_constraint=5e-4,  # 信任域最大 KL 散度 δ
                 alpha=0.5,           # 线搜索衰减系数
                 damping=0.1,         # Hessian 阻尼项，防止矩阵奇异
                 hidden=128,
                 device=None,
                 ):
        self.env_id = env_id
        self.seed = seed
        self.episodes = episodes
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.lmbda = lmbda
        self.kl_constraint = kl_constraint
        self.alpha = alpha
        self.damping = damping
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
class TRPOAgent:
    '''创建智能体'''
    def __init__(self, state_dim, act_dim, cfg):
        self.cfg = cfg
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.device = cfg.device

        self.actor = Actor(state_dim, act_dim, cfg.hidden).to(self.device)
        self.critic = Critic(state_dim, cfg.hidden).to(self.device)

        #TRPO 只给 Critic 配优化器，Actor 通过共轭梯度 + 线搜索直接更新参数
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.buffer = TrajectoryBuffer()

    def store(self, state, action, reward, next_state, terminated):
        self.buffer.add(state, action, reward, next_state, terminated)

    @torch.no_grad()
    def select_action(self, state):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.actor(state_t).squeeze(0)
        dist = torch.distributions.Categorical(probs=probs)
        return int(dist.sample().item())

    # ---------- TRPO 专属的 4 个核心步骤 ----------
    def compute_advantage(self, td_delta):
        '''GAE（广义优势估计）：A_t = delta_t + gamma * lambda * A_(t+1)'''
        adv_list = []
        adv = 0.0
        for delta in reversed(td_delta.detach().cpu().numpy()):
            adv = self.cfg.gamma * self.cfg.lmbda * adv + float(delta)
            adv_list.append(adv)
        adv_list.reverse()
        return torch.as_tensor(adv_list, dtype=torch.float32, device=self.device)

    def compute_surrogate_obj(self, states, actions, advantages, old_log_probs):
        '''计算重要性采样代理目标：E[(pi_new / pi_old) * A]'''
        dists = torch.distributions.Categorical(probs=self.actor(states))
        log_probs = dists.log_prob(actions)
        ratio = torch.exp(log_probs - old_log_probs)
        return torch.mean(ratio * advantages)

    def hessian_matrix_vector_product(self, states, old_dists, vector):
        '''计算 KL 散度海森矩阵与向量的乘积 Hv（避免显式构造大矩阵 H）'''
        new_dists = torch.distributions.Categorical(probs=self.actor(states))
        kl = torch.mean(torch.distributions.kl_divergence(old_dists, new_dists))

        # 一阶导 g_kl = ∇KL，保留计算图用于求二阶导
        kl_grad = torch.autograd.grad(kl, self.actor.parameters(), create_graph=True)
        kl_grad_vec = torch.cat([g.reshape(-1) for g in kl_grad])
        # 二阶导 ∇(g_kl · v) = H v
        kl_grad_prod = torch.dot(kl_grad_vec, vector)
        grad2 = torch.autograd.grad(kl_grad_prod, self.actor.parameters())
        grad2_vec = torch.cat([g.reshape(-1) for g in grad2])
        return grad2_vec + self.cfg.damping * vector

    def conjugate_gradient(self, grad, states, old_dists):
        '''共轭梯度法近似求解线性方程 Hx = g，得到自然梯度方向 x ≈ H^(-1)g'''
        x = torch.zeros_like(grad)
        r = grad.clone()
        p = grad.clone()
        rdotr = torch.dot(r, r)

        for _ in range(10):
            Hp = self.hessian_matrix_vector_product(states, old_dists, p)
            pHp = torch.dot(p, Hp)
            if pHp <= 1e-8:
                break
            alpha = rdotr / pHp
            x += alpha * p
            r -= alpha * Hp
            new_rdotr = torch.dot(r, r)
            if new_rdotr < 1e-10:
                break
            beta = new_rdotr / rdotr
            p = r + beta * p
            rdotr = new_rdotr
        return x

    @torch.no_grad()
    def line_search(self, states, actions, advantages, old_log_probs, old_dists, max_vec):
        '''线性搜索：不断缩小步长，直到既提升代理目标又满足 KL < kl_constraint'''
        old_para = parameters_to_vector(self.actor.parameters()).clone()
        old_obj = self.compute_surrogate_obj(states, actions, advantages, old_log_probs)

        for i in range(15):
            coef = self.cfg.alpha ** i
            new_para = old_para + coef * max_vec
            vector_to_parameters(new_para, self.actor.parameters())

            new_dists = torch.distributions.Categorical(probs=self.actor(states))
            kl = torch.mean(torch.distributions.kl_divergence(old_dists, new_dists))
            new_obj = self.compute_surrogate_obj(states, actions, advantages, old_log_probs)

            if new_obj > old_obj and kl < self.cfg.kl_constraint:
                return new_para, kl.item()

        # 若未找到合适步长，回退到旧参数
        vector_to_parameters(old_para, self.actor.parameters())
        return old_para, 0.0

    def policy_learn(self, states, actions, advantages, old_dists, old_log_probs):
        '''TRPO 策略更新主流程：求梯度 g -> 共轭梯度求方向 d -> 算最大步长 -> 线搜索'''
        surrogate_obj = self.compute_surrogate_obj(states, actions, advantages, old_log_probs)
        grads = torch.autograd.grad(surrogate_obj, self.actor.parameters())
        obj_grad = torch.cat([g.reshape(-1) for g in grads]).detach()

        # 1. 求解更新方向 d ≈ H^(-1) g
        direction = self.conjugate_gradient(obj_grad, states, old_dists)
        # 2. 计算理论最大步长系数 sqrt(2 * delta / (d^T H d))
        Hd = self.hessian_matrix_vector_product(states, old_dists, direction)
        dHd = torch.clamp(torch.dot(direction, Hd), min=0.0)
        max_coef = torch.sqrt(2.0 * self.cfg.kl_constraint / (dHd + 1e-8))
        # 3. 线搜索并更新 Actor 参数
        new_para, kl = self.line_search(
            states, actions, advantages, old_log_probs, old_dists, direction * max_coef
        )
        vector_to_parameters(new_para, self.actor.parameters())
        return kl

    def update(self):
        if len(self.buffer) == 0:
            return None

        states_np, actions_np, rewards_np, next_states_np, dones_np = self.buffer.get()
        states = torch.as_tensor(states_np, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones_np, dtype=torch.float32, device=self.device)

        # 1. 计算 TD 目标与 GAE 优势
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze(-1)
            td_target = rewards + self.cfg.gamma * next_values * (1.0 - dones)
        values = self.critic(states).squeeze(-1)
        td_delta = td_target - values
        advantages = self.compute_advantage(td_delta)

        # 2. 固定更新前的旧策略分布与 log_prob
        old_dists = torch.distributions.Categorical(probs=self.actor(states).detach())
        old_log_probs = old_dists.log_prob(actions).detach()

        # 3. 更新 Critic（普通 MSE + Adam）
        critic_loss = F.mse_loss(values, td_target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # 4. 更新 Actor（TRPO 信任域更新）
        kl = self.policy_learn(states, actions, advantages, old_dists, old_log_probs)

        # 5. 清空轨迹池
        self.buffer.clear()

        return {"critic_loss": critic_loss.item(), "kl": kl}

# ==================== 4. 训练主循环 ====================
def train(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = gym.make(cfg.env_id)
    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = TRPOAgent(state_dim, act_dim, cfg)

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

        # On-policy：每回合结束批量更新一次
        info = agent.update()
        if info is not None:
            logs.append(info)

        returns.append(ep_return)
        if (ep + 1) % 20 == 0:
            avg = sum(returns[-20:]) / 20
            print(f"Ep {ep+1:4d} | AvgReturn: {avg:.1f} | kl: {logs[-1]['kl']:.5f}")

    env.close()
    return returns, logs

# ==================== 5. 结果展示 ====================
def plot_results(returns, logs, title="TRPO on CartPole"):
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
        critic_losses = [d["critic_loss"] for d in logs]
        axes[1].plot(critic_losses, alpha=0.6, color="steelblue", label="critic_loss")
        axes[1].set_xlabel("episode (update)")
        axes[1].set_ylabel("loss")
        axes[1].set_title("Critic Loss")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "no logs", ha="center")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = TRPOConfig()
    returns, logs = train(cfg)
    plot_results(returns, logs, title=f"TRPO on {cfg.env_id}")