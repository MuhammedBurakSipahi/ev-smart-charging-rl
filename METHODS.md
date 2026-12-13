# Experiment design

[Back to the benchmark](README.md) · [Implementation](main.py) · [Reference metrics](results/summary.json)

## One day in the simulator

An episode contains 24 hourly decisions indexed by $t=0,\ldots,23$. The EV starts at a uniformly sampled level $b_0\in\{0,1,2,3\}$. Each level represents 20 kWh, so the battery holds at most 60 kWh. Synthetic prices are independent draws from $p_t\sim U(0.10,0.90)$ in USD/kWh. The simulator samples 28 prices so even the terminal observation has a complete window. Only the first 24 can settle a trade.

The policy observes the battery level, four prices and normalized time.

$$
o_t=(b_t,p_t,p_{t+1},p_{t+2},p_{t+3},t/24)
$$

| Action ID | Request | Requested change $u_t$ |
| --- | --- | ---: |
| 0 | Charge | +1 |
| 1 | Idle | 0 |
| 2 | Sell | −1 |

Battery capacity is a hard bound. The executed change $d_t$ can differ from the request when the battery is full or empty.

$$
b_{t+1}=\min(3,\max(0,b_t+u_t)),\qquad d_t=b_{t+1}-b_t
$$

## Financial ledger and learning signal

A positive change buys energy. A negative change sells it. Every successful move costs one dollar in modeled wear. A blocked action moves no energy and incurs no wear. The simulator settles at the price seen before acting.

$$
C_t=-20p_t d_t,\qquad W_t=|d_t|,\qquad P_t=C_t-W_t
$$

Here $C_t$ is trading cash flow, $W_t$ is the degradation proxy and $P_t$ is net financial profit, all in USD. Reward uses the numerical profit and subtracts penalties in points. The indicator equals one when its condition holds.

$$
r_t=P_t-10\mathbf{1}[d_t\ne u_t]-15(3-b_{t+1})\mathbf{1}[t=23]
$$

The departure target is soft. The agent may leave below capacity after the final action. Daily net profit sums $P_t$ and daily RL return sums $r_t$ without discounting. The reported return is distinct from the discounted signal PPO uses during training.

## Training and paired evaluation

| Setting | Reference run |
| --- | --- |
| Policy | Stable-Baselines3 PPO, `MlpPolicy` |
| Training seed | 42 |
| Rollout / minibatch | 240 / 48 transitions |
| Requested / recorded transitions | 1,000,000 / 1,000,080 |
| Execution | CPU, one PyTorch thread |
| Evaluation seeds | 10000 through 10099 inclusive |

PPO completed 4,167 full rollouts. Other algorithm hyperparameters follow the [pinned package](requirements.txt) defaults. Each test seed initializes a fresh Gymnasium random stream for each method. Sampling the initial level and prices before any action ensures a matched pair. The PPO policy uses deterministic inference. Immediate charging requests one block per hour until full, then idles.

For each method, the daily totals $x_i$ produce the following sample statistics with $n=100$.

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad
s=\sqrt{\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}},\qquad
\text{success rate}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[b_{24}^{(i)}=3]
$$

## Reading the records

- [Hourly CSV](results/hourly.csv) has 4,800 rows keyed by `seed`, `method` and `hour`. Hour 1 corresponds to $t=0$. The `price` column records the transaction price, `action` is the request, and `before` and `after` are battery levels. Multiply their difference by 20 to recover the executed energy change in kWh.
- [Daily CSV](results/daily.csv) has 200 rows keyed by `seed` and `method`. It aggregates `cash_flow`, `degradation`, `profit`, `invalid_penalty`, `departure_penalty` and `reward`. The `initial` and `final` columns use levels. A `final` value of 3 sets `target_met` to true.
- [Summary JSON](results/summary.json) records the training seed, transition counts, scenario count, means, sample standard deviations and success fractions. The README rounds the displayed values to two decimal places.
