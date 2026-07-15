# Gaussian-neighbor Ordinal Diffusion V2

## 1. 目标

V2 用显式的 ordinal locality 替代 Uniform V1 中“所有错误等级等距离”的
假设，同时保留已经验证有效的两点：

- 训练目标仍为完整 corruption mixture 上的 full CE；
- sampling 使用与 forward transition 对齐的 MDLM Bayes posterior。

V2 的 forward process 必须满足：

1. 零噪声时为 identity；
2. 中低噪声时优先移动到相邻等级；
3. 最大噪声时收敛到 uniform prior；
4. 不同时间的 transition 可以严格组合；
5. 任意 `K` 下的 noise level 具有可比较的信息含义。

## 2. 原始 rho 公式的问题

候选公式为：

$$
T_{\rho,\tau}=(1-\rho)I+\rho G_\tau.
$$

在这个定义中：

- `rho=0` 得到 `I`，不是 uniform；
- `rho=1` 得到 `G_tau`；
- 固定有限 `tau` 时，`G_tau` 通常不是 uniform；
- 两个不同 `rho` 的 transition 一般不满足所需 semigroup。

因此不能同时把 `rho=0` 解释为 maximal uniform noise，又使用上述公式。
如果训练终点不是 uniform，但 sampling 初始值来自 uniform prior，forward 和
reverse process 也会不一致。

## 3. V2 使用 Gaussian heat kernel

V2 在 ordinal level graph 上定义连续时间 Markov generator。对不同等级
`i != j`：

$$
Q_{\tau,ij}
\propto
\exp\left(-\frac{(i-j)^2}{2\tau^2}\right),
$$

对角线定义为：

$$
Q_{\tau,ii}=-\sum_{j\ne i}Q_{\tau,ij}.
$$

实现将 generator 除以平均 exit rate，使 `lambda` 的尺度在不同 `K` 下更
稳定。Forward transition 为：

$$
T_\lambda=\exp(\lambda Q_\tau).
$$

它有以下性质：

$$
T_0=I,
$$

$$
T_{\lambda_1}T_{\lambda_2}=T_{\lambda_1+\lambda_2},
$$

$$
\lim_{\lambda\to\infty}T_\lambda=U.
$$

最后一个性质来自 `Q_tau` 的对称性：uniform distribution 是 stationary
distribution。这样同一条 forward chain 自然经历
`identity -> local mixing -> uniform`。

## 4. 与 rho mixture 的关系

在很小的 `lambda` 下：

$$
T_\lambda=I+\lambda Q_\tau+O(\lambda^2),
$$

所以它近似一次 identity/local-kernel mixture。若写成 Poisson jump process，
零次跳转的概率约为 `exp(-lambda)`，发生至少一次跳转的概率为：

$$
\rho_{\rm effective}=1-e^{-\lambda}.
$$

但在较大噪声下必须允许多次 local jump。正是这些可叠加的局部跳转让 process
最终到达 uniform。直接使用 `(1-rho)I + rho G_tau` 相当于截断这种多步
扩散，无法保证终点和 semigroup。

## 5. Entropy calibration

对 transition matrix 的每一行计算 entropy，再在起始等级上平均：

$$
\eta_H(\lambda,\tau;K)
=\frac{1}{K\log K}
\sum_{i=0}^{K-1}
H\left(T_\lambda(\cdot\mid i)\right).
$$

这个定义满足：

$$
\eta_H(0,\tau;K)=0,
$$

以及：

$$
\lim_{\lambda\to\infty}\eta_H(\lambda,\tau;K)=1.
$$

V2 复用原 categorical schedule 的 information target：

$$
\eta_{\rm target}(t)=1-e^{-\sigma(t)}.
$$

对每个 `K` 和 `tau`，实现数值求逆：

$$
\lambda(t;K,\tau)
=\eta_H^{-1}(\eta_{\rm target}(t)).
$$

具体实现为：

1. 对 symmetric generator 做一次 eigendecomposition；
2. 在非均匀 `lambda` grid 上计算 transition entropy；
3. 缓存每个 `K` 的 `eta -> lambda` lookup table；
4. 训练和 sampling 时用线性插值求 `lambda`；
5. transition 通过 spectral exponential 计算。

测试中 requested entropy `0.1/0.5/0.9` 与实际 entropy 的误差小于
`2e-4`。

### 为什么当前选择 entropy 而不是 squared displacement

Squared displacement 可以定义为：

$$
\eta_D(\lambda)
=\mathbb E_{i,j\sim T_\lambda(\cdot\mid i)}(i-j)^2.
$$

它适合描述“平均移动了几个等级”，但有两个问题：

- uniform endpoint 的 squared displacement 强烈依赖 `K`；
- 相同 displacement 不代表相同 uncertainty，例如单峰局部分布和多峰分布
  可以有相同二阶矩。

Entropy 更直接衡量剩余类别信息，并且归一化后固定在 `[0,1]`，适合把不同
level 数量的 columns 放到同一 schedule。Squared displacement 仍可作为
diagnostic metric，而不是当前主 calibration。

## 6. tau 的定义和默认值

V2 的 `tau` 使用 ordinal level units，而不是归一化到 `[0,1]` 的 rank units。
因此 `tau=1` 在 5-level 和 20-level feature 中都表示“一格等级”的局部尺度。

在 interior level、忽略边界时，`tau=1` 的未归一化 jump weights 为：

| 距离 | 单方向 weight |
|---:|---:|
| 1 | `exp(-1/2) = 0.6065` |
| 2 | `exp(-2) = 0.1353` |
| 3 | `exp(-4.5) = 0.0111` |
| 4 | `exp(-8) = 0.00034` |

在“已经发生一次 jump”的条件下，近似概率为：

- 距离 1：约 80.5%；
- 距离 2：约 17.9%；
- 距离 3：约 1.5%；
- 更远：接近 0。

因此 `tau=1` 提供明确但不过度僵硬的 locality：相邻等级占主导，同时保留少量
跨两级跳转。它也是 V2 的首个 baseline，后续可以比较 `tau=0.5/1/2`：

- `tau=0.5` 接近 nearest-neighbor random walk；
- `tau=1` 是当前折中；
- `tau=2` locality 更弱，更快接近 uniform diffusion。

## 7. 边界处理

Generator 使用完整有限 level set 上的 symmetric rates，不做环形 wrap-around。
因此最低等级不会与最高等级相邻。对称性保证 uniform stationary distribution，
但边界 level 的 exit rate 小于 interior level；当前使用全局平均 exit-rate
normalization，不强行把每一行的 exit rate 调成相同，因为逐行归一化会破坏
对称性和 uniform stationary distribution。

Entropy calibration 使用所有起始等级的平均 row entropy，因此边界效应已经
进入 `eta -> lambda` 映射，但不同起始等级的 row entropy 并不完全相同。这是
当前 V2 的一个明确假设。

## 8. Full CE training

训练仍预测 clean category：

$$
p_\theta(x_0\mid x_t,t).
$$

主损失为完整 mixture 上的 CE：

$$
L_{\rm V2}
=\mathbb E_{x_0,t,x_t\sim T_{\lambda(t)}}
[-\log p_\theta(x_0\mid x_t,t)].
$$

它不使用 latent jump mask，也不根据是否实际改变等级筛选样本。未跳转、局部
跳转和多次跳转的 outcomes 全都参与训练。因此 population optimum 仍是 MDLM
需要的完整 clean posterior。

V2 的 loss 数值不能直接和 Uniform V1 比较。相同 entropy 下，Gaussian-local
corruption 保留了更多 ordinal proximity，clean label 通常更容易预测，所以
CE 较低本身不表示实现错误或模型更好。

## 9. Exact MDLM reverse

令：

$$
\lambda_s=\lambda(s),\qquad \lambda_t=\lambda(t),\qquad s<t.
$$

Semigroup 给出：

$$
q(x_t\mid x_s)=T_{\lambda_t-\lambda_s}.
$$

网络预测的是 posterior `p_theta(x_0 | x_t)`，所以 reverse update 使用：

$$
p_\theta(x_s\mid x_t)
\propto
\sum_{x_0}
\frac{p_\theta(x_0\mid x_t)}{q_t(x_t\mid x_0)}
q_s(x_s\mid x_0)
q_{t\mid s}(x_t\mid x_s).
$$

除以 `q_t(x_t | x_0)` 是必要的 Bayes correction。V2 已有枚举 oracle test，
实现结果与直接计算的 exact posterior 一致。

## 10. 测试和首轮实验配置

当前自动测试覆盖：

- heat-kernel semigroup；
- entropy calibration；
- 低噪声 neighbor locality；
- MDLM exact Bayes posterior；
- 完整 corruption、full CE 和多步 sampling smoke test。

首轮训练配置：

```text
model: ordinal_gaussian_v2
tau: 1.0 ordinal level
calibration: normalized mean row entropy
loss: full_ce
sampler: mdlm
lr scheduler: ReduceLROnPlateau, patience=100
epochs: 8000
datasets: sim_3, sim3_5
```

命令行关键参数：

```bash
--ordinal_gaussian_v2_noise \
--ordinal_gaussian_v2_tau 1.0 \
--cat_sampling_method mdlm
```

V2 的主 sampler 是 exact MDLM。代码也提供与 Uniform V1 相同的 endpoint-DFM
作为 sampler ablation：

$$
\beta_{t\to s}=\frac{\eta_t-\eta_s}{\eta_t},
\qquad
p(x_s)=(1-\beta_{t\to s})\delta_{x_t}
+\beta_{t\to s}p_\theta(x_0\mid x_t,t).
$$

这个 DFM-style update 是合法的 categorical probability update，但它不保持
Gaussian heat-kernel path 的 exact marginal，也不是第 9 节的 exact reverse
process。实验中必须将其标记为 heuristic sampler ablation，不能把它解释成
已经推导完成的 heat-kernel DFM。

## 11. 可选 base jump kernels

Heat process 现支持三种对称 base generator。除构造 off-diagonal rates 的公式外，
三者共享相同的平均 exit-rate 归一化、entropy calibration、full CE 和 exact MDLM。

### Gaussian

$$
Q_{ij}\propto\exp\left(-\frac{|i-j|^2}{2\tau^2}\right),\qquad i\ne j.
$$

### Nearest-neighbor

$$
Q_{ij}\propto\mathbf 1\{|i-j|=1\},\qquad i\ne j.
$$

每次真实 jump 只能移动一个等级，但多次 jump 后仍能到达任意 level 并最终收敛到
uniform。该 kernel 忽略 `tau`。

### Laplace

$$
Q_{ij}\propto\exp\left(-\frac{|i-j|}{\tau}\right),\qquad i\ne j.
$$

相对 Gaussian，它允许更多远距离 jump。首轮使用 `tau=1`，此时相邻两个距离的
rate ratio 恒为 `exp(-1)`。

配置参数：

```bash
--ordinal_gaussian_v2_kernel gaussian|nearest_neighbor|laplace
--ordinal_gaussian_v2_tau 1.0
```

旧 checkpoint 未保存 `ordinal_gaussian_v2_kernel` 时默认使用 `gaussian`，因此保持
向后兼容。

## 12. sim3_5 base-kernel comparison

以下结果使用 full CE、best EMA、exact MDLM 和 20 sampling runs：

| Base kernel | Shape ↓ | Trend ↓ | MLE ↑ | C2ST ↑ | CDFError ↓ | SpearmanError ↓ | RiskCurveError ↓ | OrdinalC2ST ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian, tau=1 | 3.294 | 5.398 | 0.740 | 96.042 | 0.011 | 0.019 | 0.112 | 0.510 |
| Gaussian, tau=2 | **3.041** | **4.762** | **0.742** | 98.107 | **0.010** | **0.017** | **0.107** | 0.521 |
| Gaussian, tau=3 | **2.849** | 4.942 | 0.741 | **99.298** | **0.008** | 0.018 | **0.106** | 0.527 |
| Nearest-neighbor | 3.630 | 5.664 | 0.739 | 96.299 | 0.011 | 0.021 | 0.114 | 0.514 |
| Laplace, scale=1 | 3.046 | 4.864 | 0.740 | **98.429** | **0.010** | 0.018 | 0.114 | **0.519** |
| Laplace, scale=2 | 2.981 | 5.516 | 0.740 | 98.311 | 0.010 | 0.018 | 0.108 | 0.521 |

Nearest-neighbor 的 locality 最强，但整体质量弱于较宽的 kernels。Laplace scale 1 明显
优于 Gaussian tau 1，并与 Gaussian tau 2 基本持平；Gaussian tau 2 在 Trend、MLE、
pairwise rank 和 target risk curve 上仍略好，Laplace 在 C2ST 和 OrdinalC2ST 上略好。
继续增大尺度呈现明显 trade-off：Gaussian tau 3 进一步改善 marginal shape、CDF 和 risk
curve，但 Gaussian tau 2 的 Trend、MLE、Spearman 和 OrdinalC2ST 更好。Laplace scale 2
改善 Shape 和 RiskCurve，但 Trend 明显弱于 scale 1，因此 scale 1 是更均衡的 Laplace 配置。
