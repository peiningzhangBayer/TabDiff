# Gaussian V2 的 Heat-Path Discrete Flow Matching

## 目标

Gaussian V2 的前向路径是

\[
T_\lambda=\exp(\lambda Q_\tau),
\]

其中 \(Q_\tau\) 是 ordinal level 上的对称 Gaussian-neighbor CTMC generator。旧的
`dfm` sampler 使用 convex endpoint interpolation 的 DFM 公式，它并不是这个 heat path
的 probability velocity。新 sampler 命名为 `heat_dfm`，旧实现保留用于复现实验。

## DFM velocity

给定 clean endpoint \(x_0\)，当前状态为 \(x\)，heat path 的条件反向 jump rate 为

\[
r_\lambda(y,x\mid x_0)
=Q_\tau(y,x)
\frac{T_\lambda(x_0,y)}{T_\lambda(x_0,x)},\qquad y\ne x.
\]

模型仍训练预测 \(p_\theta(x_0\mid x_t)\)，不需要增加 flow head。按照 DFM 的 conditional
velocity marginalization，模型的边缘 velocity 为

\[
r_\theta(y,x,t)
=Q_\tau(y,x)
\sum_{x_0}p_\theta(x_0\mid x_t=x)
\frac{T_{\lambda_t}(x_0,y)}{T_{\lambda_t}(x_0,x)}.
\]

这里的 Bayes 分母不能省略。对于 oracle denoiser，上式等于解析 time-reversal rate

\[
Q_\tau(y,x)\frac{p_t(y)}{p_t(x)}.
\]

测试同时验证了对应的 reverse generator \(R_t\) 满足

\[
p_tR_t=-p_tQ_\tau.
\]

## 单步积分

标准 DFM Euler 为

\[
P(x_s=y\mid x_t=x)=\delta_x(y)+\Delta\lambda\,r_\theta(y,x,t).
\]

粗网格下，\(\Delta\lambda\sum_{y\ne x}r(y,x)\) 可能大于 1，导致 stay probability 为负。
实现使用保持相同一阶 velocity 的 exponential-Euler：

\[
m=1-\exp(-\Delta\lambda\,r_{\rm exit}),
\]

\[
P(y\ne x)=m\frac{r(y,x)}{r_{\rm exit}},\qquad P(x)=1-m.
\]

它保证概率非负且和为 1。它仍是 frozen-rate 的一阶积分器，不等价于有限区间的精确
reverse kernel；后者是当前 `mdlm` sampler 所计算的对象。

## Sampling grid

原配置在线性 \(t\) 上取 50 个点。对 \(K=20,\tau=1\)，最后一步的
\(\Delta\lambda\) 约为 69.6；即使增加到 200 steps，最大值仍约为 41.1。原因是 entropy
接近 1 时，映射到 heat time 的导数很大。

`heat_dfm` 因此使用以下网格：

1. 以 ordinal columns 中最大的 \(K\) 作为 reference column；
2. 在该列的 \([\lambda_{\min},\lambda_{\max}]\) 上均匀取点；
3. 通过 entropy calibration 反解 \(\eta\)，再映射回网络条件变量 \(t\)。

对上述 \(K=20,\tau=1\) 的 50-step 配置，reference column 的步长约为 2.41。模型仍接收
训练时相同定义的连续 \(t\)，无需重新训练。

## 使用

```bash
python main.py \
  --dataname sim3_5 \
  --mode test \
  --ordinal_gaussian_v2_noise \
  --ordinal_gaussian_v2_tau 1.0 \
  --cat_sampling_method heat_dfm \
  --num_timesteps 50 \
  --ckpt_path <checkpoint>
```

`--num_timesteps` 只覆盖 sampling NFE，适合比较 25/50/100/200 steps，不改变 checkpoint。

## 建议实验

首先固定同一个 Gaussian V2 checkpoint，比较：

| sampler | steps |
|---|---:|
| MDLM exact finite-step posterior | 50 |
| old endpoint DFM ablation | 50 |
| heat DFM | 25, 50, 100, 200 |

需要同时记录质量和生成时间。若 heat DFM 随 steps 增加稳定改善，说明主要误差来自 velocity
积分；若很早饱和但仍差于 MDLM，主要限制更可能是 frozen posterior 或 denoiser calibration。

## sim3_5 tau=1 结果

以下实验固定使用 `ordinal_gaussian_v2_full_ce_tau1_p100` checkpoint，每项为 20 runs：

| sampler | NFE | Shape ↓ | Trend ↓ | MLE ↑ | C2ST ↑ | CDFError ↓ | SpearmanError ↓ | RiskCurveError ↓ | OrdinalC2ST ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MDLM | 50 | 3.294 | 5.398 | 0.740 | 96.042 | 0.011 | 0.019 | 0.112 | 0.510 |
| old endpoint DFM | 50 | 7.193 | 13.716 | 0.735 | 73.977 | 0.031 | 0.029 | 0.138 | 0.628 |
| heat DFM | 25 | 13.121 | 16.713 | 0.712 | 51.297 | 0.037 | 0.061 | 0.193 | 0.769 |
| heat DFM | 50 | 8.652 | 10.796 | 0.723 | 78.396 | 0.021 | 0.039 | 0.165 | 0.624 |
| heat DFM | 100 | 5.389 | 7.507 | 0.728 | 95.171 | 0.012 | 0.025 | 0.140 | 0.530 |
| heat DFM + noise 1.3 | 100 | 5.866 | 8.631 | 0.728 | 91.010 | 0.013 | 0.028 | 0.149 | 0.551 |

Heat DFM 随 NFE 增加表现出明确收敛，但 100 NFE 仍整体弱于精确有限步 MDLM。CDFError
已经接近 MDLM，Shape、Trend、pairwise rank 和 target risk curve 仍有明显积分误差。
Heat-time noise injection 1.3 没有带来改善：除 MLE 持平外，其余主要指标均弱于无 injection
的 100 NFE 结果，说明当前额外随机化放大了有限步积分误差。

## Heat-time noise injection

对于 `heat_dfm`，`--noise_injection_sigma_multiplier m` 不再直接计算
`sigma_hat = m * sigma`，而定义为

\[
\hat\lambda_i=\min\left(\lambda_{\max},
\lambda_i+(m-1)(\lambda_i-\lambda_{i-1})\right).
\]

随后先用精确 heat transition 从当前样本加噪到 \(\hat\lambda_i\)，再由 Heat DFM 从
\(\hat\lambda_i\) 更新到 \(\lambda_{i-1}\)。因此 `m=1.3` 表示额外注入当前基础步长 30%
的 heat noise。MDLM、uniform 和旧 DFM 的 noise-injection 语义保持不变。
