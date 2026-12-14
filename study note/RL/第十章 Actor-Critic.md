actor是用于更新策略
critic是通过预测值来策略评价

# QAC
首先回顾之前的 $\theta_{t+1} = \theta_t + \alpha \nabla_\theta \ln \pi(a_t|s_t, \theta_t) q_t(s_t, a_t)$，这个就是actor，用于更新策略的参数
后面的 $q_t(s_t, a_t)$ 就是critic，用于评判好坏
之前是用蒙特卡洛方法来求qt，现在使用TD方法来求，这样就得到了QAC
使用SARSA方法，也就是：
$q_{t+1}(s_t, a_t) \doteq q_t(s_t, a_t) - \alpha_t(s_t, a_t) \Big[ q_t(s_t, a_t) - [r_{t+1} + \gamma q_t(s_{t+1}, a_{t+1})] \Big]$

我们的目的是找到一个参数 $\theta$ 能够使指标J最大化
在每一个时间步t，我们有st，at，rt+1，st+1，at+1
首先更新critic
$w_{t+1} = w_t + \alpha_w [r_{t+1} + \gamma q(s_{t+1}, a_{t+1}, w_t) - q(s_t, a_t, w_t)] \nabla_w q(s_t, a_t, w_t)$
然后用wt+1更新actor
$\theta_{t+1} = \theta_t + \alpha_\theta \nabla_\theta \ln \pi(a_t|s_t, \theta_t) q(s_t, a_t, w_{t+1})$

这里面的w是critic神经网络的参数，用sarsa算法更新，得到的wt+1输入actor，更新actor，用于下一个t生成新数据

这个是on policy的方法，由于ln的存在，策略概率不会为0，所以它天生就有探索性 

# A2C
可以证明

$$
\begin{aligned}
\mathbb{E}_{S \sim \eta, A \sim \pi} \left[ \nabla_\theta \ln \pi(A|S, \theta_t) b(S) \right] &= \sum_{s \in \mathcal{S}} \eta(s) \sum_{a \in \mathcal{A}} \pi(a|s, \theta_t) \nabla_\theta \ln \pi(a|s, \theta_t) b(s) \\
&= \sum_{s \in \mathcal{S}} \eta(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi(a|s, \theta_t) b(s) \\
&= \sum_{s \in \mathcal{S}} \eta(s) b(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi(a|s, \theta_t) \\
&= \sum_{s \in \mathcal{S}} \eta(s) b(s) \nabla_\theta \sum_{a \in \mathcal{A}} \pi(a|s, \theta_t) \\
&= \sum_{s \in \mathcal{S}} \eta(s) b(s) \nabla_\theta 1 = 0
\end{aligned}
$$

所以加上偏置标量不影响期望

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{S \sim \eta, A \sim \pi} \left[ \nabla_\theta \ln \pi(A|S, \theta_t) q_\pi(S, A) \right] \\
&= \mathbb{E}_{S \sim \eta, A \sim \pi} \left[ \nabla_\theta \ln \pi(A|S, \theta_t) (q_\pi(S, A) - b(S)) \right]
\end{aligned}
$$

加上偏置后可以减小这个梯度的方差，可以想象连续梯度是一个三角函数一样的存在，我们取上面的点来求期望。如果方差很大，意味着最大值的范围很大，取到的值波动会很大，如果采样数量不够，求完平均的误差会很大。

由线性代数知识可以知道，最好的b为：

$$
b^*(s) = \frac{\mathbb{E}_{A \sim \pi} \left[ \| \nabla_\theta \ln \pi(A|s, \theta_t) \|^2 q(s, A) \right]}{\mathbb{E}_{A \sim \pi} \left[ \| \nabla_\theta \ln \pi(A|s, \theta_t) \|^2 \right]}
$$

但是这个太复杂了，一般去掉前面的权重，得到 $b(s) = \mathbb{E}_{A \sim \pi} [q(s, A)] = v_\pi(s)$

于是代回公式，得到

$$
\begin{aligned}
\theta_{t+1} &= \theta_t + \alpha \mathbb{E} \left[ \nabla_\theta \ln \pi(A|S, \theta_t) [q_\pi(S, A) - v_\pi(S)] \right] \\
&\doteq \theta_t + \alpha \mathbb{E} \left[ \nabla_\theta \ln \pi(A|S, \theta_t) \delta_\pi(S, A) \right]
\end{aligned}
$$

这里面的 $\delta_\pi(S, A) \doteq q_\pi(S, A) - v_\pi(S)$ 又被称为优势函数advantage function
它描述了选取某个A得到的值和平均动作的差值

用采样代替期望，得到

$$
\begin{aligned}
\theta_{t+1} &= \theta_t + \alpha \nabla_\theta \ln \pi(a_t|s_t, \theta_t) \delta_t(s_t, a_t) \\
&= \theta_t + \alpha \frac{\nabla_\theta \pi(a_t|s_t, \theta_t)}{\pi(a_t|s_t, \theta_t)} \delta_t(s_t, a_t) \\
&= \theta_t + \alpha \underbrace{\left( \frac{\delta_t(s_t, a_t)}{\pi(a_t|s_t, \theta_t)} \right)}_{\text{step size}} \nabla_\theta \pi(a_t|s_t, \theta_t)
\end{aligned}
$$

这里面替换步长和在之前的是一样的
单独来看采样下的优势函数：

$$
\delta_t = q_t(s_t, a_t) - v_t(s_t) \to r_{t+1} + \gamma v_t(s_{t+1}) - v_t(s_t)
$$

用TD转化，可以发现这两边求期望是相等的，求st采取at的结果和直接用对应的即时奖励和下一步vt+1替代，这样就只需要一个函数v就可以了

代码：
在每一个时间步t，我们有st，at，rt+1，st+1，at+1
先算TD error
$\delta_t = r_{t+1} + \gamma v(s_{t+1}, w_t) - v(s_t, w_t)$
再算Critic
$w_{t+1} = w_t + \alpha_w \delta_t \nabla_w v(s_t, w_t)$
最后更新actor
$\theta_{t+1} = \theta_t + \alpha_\theta \delta_t \nabla_\theta \ln \pi(a_t|s_t, \theta_t)$

# 重要性采样
on-policy的问题就是采样得到的样本，它是靠一个策略不断更新采集，样本利用率低下。off-policy可以对一批样本反复学习
通过重要性采样能把on-policy转为off_policy
我们有一批在p1分布下的数据 $\{x_i\} \sim p_1$ （比如behavior policy下的样本），我们想让他估计趋于p0分布时的期望 $\mathbb{E}_{X \sim p_0} [X]$ （target policy下的结果）

$$
\mathbb{E}_{X \sim p_0} [X] = \sum_{x} p_0(x)x = \sum_{x} p_1(x) \underbrace{\frac{p_0(x)}{p_1(x)} x}_{f(x)} = \mathbb{E}_{X \sim p_1} [f(X)].
$$

将p1下的样本 $\bar{f} \doteq \frac{1}{n} \sum_{i=1}^{n} f(x_i)$ 求出平均值，就可以得到

$$
\begin{aligned}
\mathbb{E}_{X \sim p_1} [\bar{f}] &= \mathbb{E}_{X \sim p_1} [f(X)] \\
\text{var}_{X \sim p_1} [\bar{f}] &= \frac{1}{n} \text{var}_{X \sim p_1} [f(X)]
\end{aligned}
$$

这样就做到了

$$
\mathbb{E}_{X \sim p_0} [X] \approx \bar{f} = \frac{1}{n} \sum_{i=1}^{n} f(x_i) = \frac{1}{n} \sum_{i=1}^{n} \frac{p_0(x_i)}{p_1(x_i)} x_i
$$

用f来估计p0,这里面xi前面的系数 $\frac{p_0(x_i)}{p_1(x_i)}$ 叫做重要性权重
回到公式里面就是

$$
\nabla_\theta J(\theta) = \mathbb{E}_{S \sim \rho, A \sim \beta} \left[ \frac{\pi(A|S, \theta)}{\beta(A|S)} \nabla_\theta \ln \pi(A|S, \theta) q_\pi(S, A) \right]
$$

下面的 $\beta$ 是behavior policy