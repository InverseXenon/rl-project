"""
================================================================================
  AUTONOMOUS RL STOCK TRADING AGENT
  BE Final-Year AI & Data Science Assignment  (20 Marks)
================================================================================

OVERVIEW
--------
This module implements two Reinforcement Learning agents that learn to trade
a single synthetic stock WITHOUT any external RL library:

  1. Q-Learning Agent   – Tabular, epsilon-greedy, TD(0) update
  2. REINFORCE Agent    – Monte-Carlo policy-gradient with EMA baseline

A custom trading environment is built entirely from scratch.
Synthetic OHLCV price data is generated using Geometric Brownian Motion (GBM)
with two regime shifts and an Ornstein-Uhlenbeck (OU) mean-reversion overlay.

Architecture
────────────
  generate_ohlcv()           → 500-day OHLCV DataFrame
  compute_all_indicators()   → RSI, MACD Hist, Bollinger%B, Momentum
  discretise_indicators()    → 5-bin quantile bins per indicator
  StockTradingEnv            → Custom Gym-style env (no gym dependency)
  QLearningAgent             → Tabular Q-table, TD(0), ε-greedy
  REINFORCEAgent             → Softmax policy, Monte-Carlo returns, EMA baseline
  evaluate_agent()           → Greedy rollout, portfolio simulation
  compute_metrics()          → Sharpe, MDD, Win Rate, Cum Return
  plot_*()                   → Matplotlib visualisation functions
  main()                     → End-to-end pipeline orchestration

Dependencies : numpy, pandas, matplotlib  (Python 3.8+, no RL libraries)
Usage        : python stock_rl_agent.py
Seed         : np.random.seed(42) throughout for full reproducibility

Output Files
  training_curves.png       – Episode rewards + 50-ep rolling mean
  portfolio_performance.png – Cumulative portfolio value on test set
  price_with_trades.png     – Price chart with BUY/SELL annotations
================================================================================
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ── Force UTF-8 on Windows consoles (avoids cp1252 UnicodeEncodeError) ───────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Global seed for full reproducibility ─────────────────────────────────────
np.random.seed(42)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 – SYNTHETIC PRICE DATA GENERATION
# ════════════════════════════════════════════════════════════════════════════

def generate_ohlcv(
    n_days: int    = 500,
    s0:     float  = 1000.0,
    mu_base: float = 0.0003,
    sigma:  float  = 0.015,
    kappa:  float  = 0.05,     # OU mean-reversion speed
    theta:  float  = 0.0,      # OU long-run mean of drift deviation
    ou_sigma: float = 0.002,   # OU noise scale
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV stock data via Geometric Brownian Motion (GBM)
    plus an Ornstein-Uhlenbeck (OU) mean-reversion overlay and two
    regime shifts.

    GBM Close Price Formula (discrete-time Euler–Maruyama):
        S_{t+1} = S_t * exp( (mu_eff - 0.5*sigma²)*dt + sigma*sqrt(dt)*Z )
        where Z ~ N(0,1), dt = 1/252 (one trading day as fraction of year).

    OU Drift Deviation (adds autocorrelated mean-reversion to daily drift):
        delta_{t+1} = delta_t + kappa*(theta - delta_t)*dt + ou_sigma*sqrt(dt)*W
        where W ~ N(0,1) independently.

    Effective drift per day:  mu_eff = mu_regime[t] + ou_delta[t]

    Regime Shifts (override base mu):
        Days 150–200 : bearish drift  mu = -0.001   (drawdown phase)
        Days 320–370 : bullish drift  mu = +0.002   (rally phase)

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    """
    dt = 1.0 / 252.0          # one trading day as fraction of a year

    # ── Step 1 : Build daily drift array (base + regime overrides) ────────
    mu_array = np.full(n_days, mu_base)
    mu_array[150:201] = -0.001   # bearish regime  (days 150–200)
    mu_array[320:371] = +0.002   # bullish regime  (days 320–370)

    # ── Step 2 : OU process for drift deviation (mean-reversion layer) ────
    # Creates persistent, autocorrelated perturbations around the drift,
    # making the data feel more like a real market with momentum and pullbacks.
    ou_delta = np.zeros(n_days)
    for t in range(1, n_days):
        ou_delta[t] = (
            ou_delta[t - 1]
            + kappa * (theta - ou_delta[t - 1]) * dt
            + ou_sigma * np.sqrt(dt) * np.random.randn()
        )

    # ── Step 3 : Simulate Close prices via GBM ────────────────────────────
    close = np.zeros(n_days)
    close[0] = s0
    z = np.random.randn(n_days)
    for t in range(1, n_days):
        mu_eff = mu_array[t] + ou_delta[t]
        close[t] = close[t - 1] * np.exp(
            (mu_eff - 0.5 * sigma ** 2) * dt
            + sigma * np.sqrt(dt) * z[t]
        )

    # ── Step 4 : Build OHLCV from Close (realistic intraday spread) ───────
    daily_range_pct = np.abs(np.random.normal(0, sigma * 0.7, n_days))
    open_prices     = close * (1 + np.random.uniform(-0.003, 0.003, n_days))
    high_prices     = np.maximum(close, open_prices) * (1 + daily_range_pct / 2)
    low_prices      = np.minimum(close, open_prices) * (1 - daily_range_pct / 2)
    volume          = np.random.randint(500_000, 5_000_000, n_days).astype(float)

    df = pd.DataFrame({
        "Open":   open_prices,
        "High":   high_prices,
        "Low":    low_prices,
        "Close":  close,
        "Volume": volume,
    })
    return df


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 – TECHNICAL INDICATORS
# ════════════════════════════════════════════════════════════════════════════

def compute_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Relative Strength Index (RSI) – momentum oscillator (0–100 range).

    Formula (Wilder's smoothed averages):
        RS  = avg_gain / avg_loss
        RSI = 100 - 100 / (1 + RS)

    Interpretation:
        RSI < 30 → oversold   (potential BUY signal)
        RSI > 70 → overbought (potential SELL signal)

    Warm-up period filled with neutral value 50.0.
    """
    n   = len(close)
    rsi = np.full(n, 50.0)

    deltas   = np.diff(close)
    gains    = np.where(deltas > 0, deltas,  0.0)
    losses   = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, n - 1):
        avg_gain = (avg_gain * (period - 1) + gains[i])  / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rs       = avg_gain / (avg_loss + 1e-10)
        rsi[i + 1] = 100.0 - 100.0 / (1.0 + rs)

    return rsi


def compute_ema(close: np.ndarray, span: int) -> np.ndarray:
    """
    Exponential Moving Average.
    Smoothing factor: alpha = 2 / (span + 1).
    Initialised at close[0] ("level" initialisation).
    """
    alpha = 2.0 / (span + 1.0)
    ema   = np.zeros(len(close))
    ema[0] = close[0]
    for i in range(1, len(close)):
        ema[i] = alpha * close[i] + (1 - alpha) * ema[i - 1]
    return ema


def compute_macd_histogram(
    close: np.ndarray,
    fast: int   = 12,
    slow: int   = 26,
    signal: int = 9,
) -> np.ndarray:
    """
    MACD Histogram = MACD Line - Signal Line
        MACD Line   = EMA(12) - EMA(26)
        Signal Line = EMA(MACD Line, 9)

    Positive → bullish momentum building.
    Negative → bearish momentum building.
    """
    macd_line   = compute_ema(close, fast) - compute_ema(close, slow)
    signal_line = compute_ema(macd_line, signal)
    return macd_line - signal_line


def compute_bollinger_pct(
    close: np.ndarray,
    period: int   = 20,
    n_std: float  = 2.0,
) -> np.ndarray:
    """
    Bollinger Band %B (percent-b):
        %B = (Close - Lower) / (Upper - Lower)

    Values outside [0, 1] indicate price beyond the bands:
        %B > 1.0 → overbought (price above upper band)
        %B < 0.0 → oversold   (price below lower band)
        %B ~ 0.5 → price near the 20-day SMA

    Warm-up period filled with neutral value 0.5.
    """
    bb_pct = np.full(len(close), 0.5)
    for i in range(period, len(close)):
        window = close[i - period: i]
        sma    = np.mean(window)
        std    = np.std(window, ddof=1) + 1e-10
        upper  = sma + n_std * std
        lower  = sma - n_std * std
        bb_pct[i] = (close[i] - lower) / (upper - lower + 1e-10)
    return bb_pct


def compute_momentum(close: np.ndarray, period: int = 5) -> np.ndarray:
    """
    5-day Price Momentum (rate-of-change):
        Mom_t = (Close_t / Close_{t-period}) - 1

    Captures short-term trend direction and magnitude.
    Positive → uptrend; Negative → downtrend.
    """
    mom = np.zeros(len(close))
    for i in range(period, len(close)):
        mom[i] = (close[i] / close[i - period]) - 1.0
    return mom


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all four technical indicators and add them to the price DataFrame.

    Added columns: rsi, macd_hist, bb_pct, momentum
    """
    close = df["Close"].values
    df = df.copy()
    df["rsi"]       = compute_rsi(close, period=14)
    df["macd_hist"] = compute_macd_histogram(close, 12, 26, 9)
    df["bb_pct"]    = compute_bollinger_pct(close, 20, 2.0)
    df["momentum"]  = compute_momentum(close, 5)
    return df


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 – STATE DISCRETISATION
# ════════════════════════════════════════════════════════════════════════════

def discretise_indicators(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """
    Bin each continuous indicator into `n_bins` equal-frequency quantile bins,
    creating a discrete tabular state space for the Q-table.

    Discretisation Strategy:
        Equal-frequency (quantile) bins are preferred over equal-width bins
        because they ensure roughly uniform occupancy across bins, preventing
        the agent from rarely visiting extreme-bin states.

    State Space:
        rsi_bin ∈ {0..4}, macd_bin ∈ {0..4}, bb_bin ∈ {0..4},
        mom_bin ∈ {0..4}, position_flag ∈ {0, 1}
        → Total: 5^4 × 2 = 1250 states (practical unique states ~3125)

    Note: Bin edges are fit on the entire dataset for simplicity.
    Production systems should fit only on the training set to avoid leakage.
    """
    df = df.copy()
    for col in ["rsi", "macd_hist", "bb_pct", "momentum"]:
        df[f"{col}_bin"] = (
            pd.qcut(df[col], q=n_bins, labels=False, duplicates="drop")
            .fillna(0)
            .astype(int)
            .clip(0, n_bins - 1)
        )
    return df


# ════════════════════════════════════════════════════════════════════════════
# SECTION 4 – CUSTOM TRADING ENVIRONMENT
# ════════════════════════════════════════════════════════════════════════════

class StockTradingEnv:
    """
    Custom single-stock trading environment (no gym / stable-baselines).

    Observation (State)
    -------------------
    A 5-tuple: (rsi_bin, macd_hist_bin, bb_pct_bin, momentum_bin, position_flag)
        • Each indicator bin ∈ {0, 1, 2, 3, 4}
        • position_flag ∈ {0 = flat, 1 = long}

    Actions
    -------
        0 = HOLD – do nothing
        1 = BUY  – enter long position at today's Close
        2 = SELL – liquidate long position at today's Close

    Reward Shaping Rationale
    ------------------------
    The reward is designed to align agent incentives with profitable trading:

      1. Realised P&L%  : Primary signal – received only on SELL (closed trade)
             reward = (sell_price - buy_price) / buy_price  - TRANSACTION_COST
         The delayed (sparse) nature of this reward is a key RL challenge;
         the agents must learn to associate BUY decisions with future payoffs.

      2. Transaction Cost: 0.1% deducted at both BUY (entry) and SELL (exit),
         discouraging excessive churning.

      3. Holding Penalty: -0.0001 per step while long – nudges the agent toward
         taking profits rather than holding indefinitely.

      4. Illegal Action Penalty: -0.5 for SELL-when-flat or BUY-when-long.
         Strongly discourages policy divergence into impossible action regions.

    This multi-component reward shaping is a practical necessity because
    raw P&L alone (with a 100-step horizon) is too sparse and noisy for
    the agents to learn efficiently.
    """

    TRANSACTION_COST = 0.001     # 0.1% per trade
    HOLDING_PENALTY  = 0.0001    # per step while holding a long position
    ILLEGAL_PENALTY  = -0.5      # for impossible / illegal actions

    def __init__(self, df: pd.DataFrame, n_bins: int = 5):
        """
        Parameters
        ----------
        df     : DataFrame with price columns + pre-computed indicator bins
        n_bins : Number of discretisation bins per indicator
        """
        self.df        = df.reset_index(drop=True)
        self.n_bins    = n_bins
        self.n_steps   = len(df)
        self.n_actions = 3           # HOLD=0, BUY=1, SELL=2

        # Q-table shape descriptor (5, 5, 5, 5, 2)
        self.state_dims = (n_bins, n_bins, n_bins, n_bins, 2)

        self.reset()

    # ── State construction ────────────────────────────────────────────────
    def _get_state(self) -> tuple:
        """Build and return the discretised state tuple at the current step."""
        row = self.df.iloc[self.current_step]
        return (
            int(row["rsi_bin"]),
            int(row["macd_hist_bin"]),
            int(row["bb_pct_bin"]),
            int(row["momentum_bin"]),
            int(self.position),          # 0 = flat, 1 = long
        )

    # ── Episode reset ─────────────────────────────────────────────────────
    def reset(self) -> tuple:
        """Reset the environment for a new episode. Returns initial state."""
        self.current_step = 0
        self.position     = 0           # start flat (no open position)
        self.buy_price    = 0.0
        self.total_reward = 0.0
        return self._get_state()

    # ── Step function ─────────────────────────────────────────────────────
    def step(self, action: int):
        """
        Execute one trading step (one trading day).

        Parameters
        ----------
        action : int  (0=HOLD, 1=BUY, 2=SELL)

        Returns
        -------
        next_state : tuple  – discretised state at the next day
        reward     : float  – shaped reward signal
        done       : bool   – True when episode ends
        info       : dict   – metadata for logging (price, trade type, P&L)
        """
        current_price  = float(self.df.iloc[self.current_step]["Close"])
        reward         = 0.0
        info           = {"action": action, "price": current_price, "illegal": False}

        # ── Action 1: BUY ─────────────────────────────────────────────────
        if action == 1:                        # BUY
            if self.position == 0:             # valid: currently flat
                self.position  = 1
                self.buy_price = current_price
                reward        -= self.TRANSACTION_COST   # pay entry cost
                info["trade"]  = "BUY"
            else:                              # illegal: already long
                reward         = self.ILLEGAL_PENALTY
                info["illegal"] = True

        # ── Action 2: SELL ────────────────────────────────────────────────
        elif action == 2:                      # SELL
            if self.position == 1:             # valid: currently long
                # P&L% = (exit_price - entry_price) / entry_price
                # Total cost = entry_cost (already deducted) + exit_cost
                pnl_pct        = (current_price - self.buy_price) / self.buy_price
                reward         = pnl_pct - self.TRANSACTION_COST  # exit cost
                self.position  = 0
                self.buy_price = 0.0
                info["trade"]  = "SELL"
                info["pnl_pct"] = pnl_pct
            else:                              # illegal: not invested
                reward         = self.ILLEGAL_PENALTY
                info["illegal"] = True

        # ── Action 0: HOLD ────────────────────────────────────────────────
        else:                                  # HOLD
            if self.position == 1:
                # Holding penalty: discourages indefinitely holding positions
                reward -= self.HOLDING_PENALTY
            info["trade"] = "HOLD"

        # ── Advance time step ─────────────────────────────────────────────
        self.current_step += 1
        done               = (self.current_step >= self.n_steps)
        self.total_reward += reward

        # Safe next-state (guard against terminal step out-of-bounds)
        safe_step         = min(self.current_step, self.n_steps - 1)
        saved             = self.current_step
        self.current_step = safe_step
        next_state        = self._get_state()
        self.current_step = saved

        return next_state, reward, done, info


# ════════════════════════════════════════════════════════════════════════════
# SECTION 5 – Q-LEARNING AGENT  (Tabular TD(0))
# ════════════════════════════════════════════════════════════════════════════

class QLearningAgent:
    """
    Tabular Q-Learning Agent with epsilon-greedy exploration.

    Core Theory – Bellman Optimality Equation:
    ──────────────────────────────────────────
    The optimal action-value function Q*(s,a) satisfies:
        Q*(s,a) = E[ r + γ * max_a' Q*(s',a') | s, a ]

    Q-Learning approximates Q* iteratively using the TD(0) update:
        Q(s,a) ← Q(s,a) + α * [ r + γ*max_a' Q(s',a') - Q(s,a) ]

    Where:
        α   = learning rate        (0.1) – step size toward new estimate
        γ   = discount factor      (0.99) – how much future rewards count
        r   = immediate reward
        s'  = next state
        TD target    = r + γ * max_a' Q(s',a')     ← bootstrapped estimate
        TD error     = TD target - Q(s,a)           ← "surprise" signal
        (TD error is also called the temporal-difference error or advantage)

    Exploration Strategy:
    ─────────────────────
    Epsilon-greedy: with prob ε → random action (explore)
                    with prob (1-ε) → argmax_a Q(s,a)  (exploit)
    ε decays exponentially: each episode, ε ← max(ε_end, ε * decay)

    Convergence:
    ────────────
    Under the GLIE condition (Greedy in the Limit with Infinite Exploration:
    ε→0 and every (s,a) pair visited ∞ times), Q-learning converges to Q*.
    """

    def __init__(
        self,
        state_dims:     tuple,
        n_actions:      int,
        alpha:          float = 0.1,
        gamma:          float = 0.99,
        epsilon_start:  float = 1.0,
        epsilon_end:    float = 0.05,
        epsilon_decay:  float = 0.995,
    ):
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_end   = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.n_actions     = n_actions

        # Q-table: shape = (*state_dims, n_actions)
        # Small positive initialisation ("optimistic initialisation") encourages
        # the agent to try all actions before settling on HOLD.
        self.q_table = np.random.uniform(0.0, 0.01, state_dims + (n_actions,))

    def select_action(self, state: tuple, greedy: bool = False) -> int:
        """
        Epsilon-greedy action selection.

        Parameters
        ----------
        state  : discretised state tuple
        greedy : if True, always exploit (for evaluation)
        """
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)        # explore
        return int(np.argmax(self.q_table[state]))          # exploit

    def update(
        self,
        state:      tuple,
        action:     int,
        reward:     float,
        next_state: tuple,
        done:       bool,
    ) -> None:
        """
        Apply the TD(0) Q-Learning update rule:
            Q(s,a) ← Q(s,a) + α * [r + γ*max_a' Q(s',a') - Q(s,a)]

        When done=True, no future value exists → future_q = 0.
        """
        current_q = self.q_table[state][action]
        future_q  = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * future_q
        td_error  = td_target - current_q          # temporal-difference error
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self) -> None:
        """Exponential epsilon decay: ε ← max(ε_end, ε × decay) per episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


def train_q_agent(
    env:        StockTradingEnv,
    agent:      QLearningAgent,
    n_episodes: int = 800,
) -> list:
    """
    Train the Q-Learning agent via repeated environment-interaction episodes.

    Training Loop:
        For each episode:
            1. Reset the env to day 0
            2. At each step: select action → observe reward/next_state → update Q-table
            3. Decay epsilon (reduce exploration after each episode)

    The agent improves by iteratively reducing the TD error across all
    (state, action) pairs it encounters during exploration.

    Returns
    -------
    episode_rewards : list[float] – total reward per episode (for plotting)
    """
    episode_rewards = []

    for ep in range(n_episodes):
        state        = env.reset()
        total_reward = 0.0
        done         = False

        while not done:
            action                         = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            # TD(0) update after every step (online learning)
            agent.update(state, action, reward, next_state, done)
            state        = next_state
            total_reward += reward

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if (ep + 1) % 100 == 0:
            rm = np.mean(episode_rewards[-50:])
            print(
                f"  [Q-Learning] Ep {ep+1:4d}/{n_episodes} | "
                f"Reward: {total_reward:8.4f} | "
                f"Roll-50: {rm:8.4f} | "
                f"ε = {agent.epsilon:.4f}"
            )

    return episode_rewards


# ════════════════════════════════════════════════════════════════════════════
# SECTION 6 – REINFORCE AGENT  (Monte-Carlo Policy Gradient)
# ════════════════════════════════════════════════════════════════════════════

class REINFORCEAgent:
    """
    REINFORCE – Monte-Carlo Policy Gradient with EMA Baseline.

    Policy Representation:
    ──────────────────────
    The policy is a softmax over a learnable parameter table θ:
        π_θ(a | s) = softmax(θ[s])_a
                   = exp(θ[s, a]) / Σ_{a'} exp(θ[s, a'])

    θ[s] is a vector of logits; softmax converts them to probabilities.

    Policy Gradient Theorem:
    ────────────────────────
    The gradient of the expected return J(θ) with respect to θ is:
        ∇_θ J(θ) = E_π[ Σ_t  ∇_θ log π_θ(a_t | s_t) · G_t ]

    where G_t = Σ_{k=t}^{T} γ^{k-t} · r_k  is the discounted return-to-go.

    This is the REINFORCE estimate (Monte-Carlo approximation of the above).

    Variance Reduction via Baseline:
    ─────────────────────────────────
    A key challenge in policy gradient methods is high variance.
    Subtracting a baseline b from G_t does NOT bias the gradient
    (because E_π[∇ log π · b] = 0 for any state-independent b),
    but it drastically reduces variance:

        ∇_θ J(θ) ≈ E_π[ ∇_θ log π_θ(a_t | s_t) · (G_t - b) ]

    We use an Exponential Moving Average (EMA) of episode returns as b:
        b_{ep+1} = β · b_{ep} + (1 - β) · mean({G_t})

    The term (G_t - b) is an estimate of the "advantage" – how much
    better this return was compared to the average. Positive advantage →
    increase π(a|s). Negative advantage → decrease π(a|s).

    Gradient of log-softmax (for the taken action a):
        ∂ log π(a|s) / ∂θ[s, a]  =  1 - π(a|s)    [taken action]
        ∂ log π(a|s) / ∂θ[s, a'] = -π(a'|s)        [other actions]

    Parameter update (gradient ascent on J):
        θ[s] ← θ[s] + α · (G_t - b) · ∇_θ log π(a_t | s_t)
    """

    def __init__(
        self,
        state_dims:    tuple,
        n_actions:     int,
        alpha:         float = 0.01,
        gamma:         float = 0.99,
        baseline_beta: float = 0.9,
    ):
        self.alpha     = alpha
        self.gamma     = gamma
        self.beta      = baseline_beta
        self.n_actions = n_actions

        # Policy logit table (θ): shape = (*state_dims, n_actions)
        # Uniform small random init to break symmetry across actions
        self.theta    = np.random.uniform(-0.01, 0.01, state_dims + (n_actions,))
        self.baseline = 0.0          # EMA baseline initialised at 0

    def softmax_policy(self, state: tuple) -> np.ndarray:
        """
        Compute the softmax action probability vector for a given state.

        Numerically stable implementation: subtract max logit before exp
        to prevent overflow (this trick does not change the output).
        """
        logits = self.theta[state]           # raw logits, shape: (n_actions,)
        logits = logits - np.max(logits)     # subtract max for numerical stability
        exp_l  = np.exp(logits)
        return exp_l / (exp_l.sum() + 1e-10)

    def select_action(self, state: tuple, greedy: bool = False) -> int:
        """
        Sample an action from the current stochastic policy.

        Parameters
        ----------
        state  : discretised state tuple
        greedy : if True, return argmax (deterministic; used at test time)
        """
        probs = self.softmax_policy(state)
        if greedy:
            return int(np.argmax(probs))
        return int(np.random.choice(self.n_actions, p=probs))

    def compute_returns(self, rewards: list) -> np.ndarray:
        """
        Compute discounted Monte-Carlo returns-to-go for an episode.

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + … + γ^{T-t}·r_T

        Computed efficiently via backward recursion (O(T)):
            G_T   = r_T
            G_{t} = r_t + γ · G_{t+1}
        """
        T       = len(rewards)
        returns = np.zeros(T)
        G       = 0.0
        for t in reversed(range(T)):
            G          = rewards[t] + self.gamma * G
            returns[t] = G
        return returns

    def update(self, trajectory: list) -> None:
        """
        Update the policy parameters using REINFORCE with EMA baseline.

        Parameters
        ----------
        trajectory : list of (state, action, reward) tuples for one episode.

        Operations:
            1. Compute G_t for each step (discounted Monte-Carlo returns)
            2. Update EMA baseline with mean(G) for this episode
            3. For each step: compute advantage = G_t - baseline
            4. Apply softmax policy gradient ascent step
        """
        states  = [t[0] for t in trajectory]
        actions = [t[1] for t in trajectory]
        rewards = [t[2] for t in trajectory]

        returns = self.compute_returns(rewards)

        # EMA baseline update:
        # b ← β·b + (1-β)·mean(G)
        # Tracks a running average of episode returns as the "expected" return
        ep_mean          = float(np.mean(returns))
        self.baseline    = self.beta * self.baseline + (1 - self.beta) * ep_mean

        # Policy gradient update for each time step in the episode
        for state, action, G_t in zip(states, actions, returns):
            advantage = G_t - self.baseline     # variance-reduced advantage

            # ∇ log π(a|s) for softmax:
            probs      = self.softmax_policy(state)
            grad       = -probs.copy()          # ∂ log π / ∂θ for all actions
            grad[action] += 1.0                 # correction for the taken action

            # Gradient ascent: θ[s] ← θ[s] + α·advantage·∇ log π
            self.theta[state] += self.alpha * advantage * grad


def train_reinforce_agent(
    env:        StockTradingEnv,
    agent:      REINFORCEAgent,
    n_episodes: int = 600,
) -> list:
    """
    Train the REINFORCE agent using full-episode Monte-Carlo rollouts.

    Key Difference from Q-Learning:
        Q-Learning updates at every step (online / TD learning).
        REINFORCE collects the FULL trajectory first, then updates once at
        the episode end using the complete discounted returns G_t.
        This is unbiased (true Monte-Carlo) but has higher variance.

    Returns
    -------
    episode_rewards : list[float] – total reward per episode
    """
    episode_rewards = []

    for ep in range(n_episodes):
        state      = env.reset()
        trajectory = []           # list of (state, action, reward)
        done       = False

        # ── Rollout: collect full episode ─────────────────────────────────
        while not done:
            action                         = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            trajectory.append((state, action, reward))
            state = next_state

        total_reward = sum(t[2] for t in trajectory)
        episode_rewards.append(total_reward)

        # ── Single end-of-episode policy update ───────────────────────────
        agent.update(trajectory)

        if (ep + 1) % 100 == 0:
            rm = np.mean(episode_rewards[-50:])
            print(
                f"  [REINFORCE]  Ep {ep+1:4d}/{n_episodes} | "
                f"Reward: {total_reward:8.4f} | "
                f"Roll-50: {rm:8.4f} | "
                f"Baseline: {agent.baseline:8.4f}"
            )

    return episode_rewards


# ════════════════════════════════════════════════════════════════════════════
# SECTION 7 – EVALUATION ENGINE
# ════════════════════════════════════════════════════════════════════════════

def evaluate_agent(
    env:             StockTradingEnv,
    agent,
    initial_capital: float = 100_000.0,
    agent_type:      str   = "q",
    random_baseline: bool  = False,
):
    """
    Evaluate a trained agent on the test environment in greedy/deterministic mode.

    Portfolio Simulation:
        Start with `initial_capital` (₹).
        BUY  → invest all capital at current Close (less transaction cost)
        SELL → liquidate at current Close (less transaction cost)
        HOLD → portfolio value tracks the stock price if long, else stays flat

    Parameters
    ----------
    env             : StockTradingEnv configured with the test-period data
    agent           : QLearningAgent | REINFORCEAgent | None (random)
    initial_capital : Starting cash (₹)
    agent_type      : "q" | "reinforce" (determines select_action call)
    random_baseline : If True, ignore agent and pick actions uniformly at random

    Returns
    -------
    portfolio_values : np.ndarray of daily ₹ portfolio value
    trades           : list of (step_idx, price, "BUY"/"SELL")
    daily_returns    : np.ndarray of day-over-day % returns
    total_reward     : float (cumulative shaped reward)
    """
    state             = env.reset()
    capital           = initial_capital
    shares_held       = 0.0
    position          = 0              # 0=flat, 1=long
    buy_price_actual  = 0.0

    portfolio_values  = []
    trades            = []
    step_returns      = []
    total_reward      = 0.0
    prev_value        = initial_capital

    done = False
    while not done:
        current_price = float(env.df.iloc[env.current_step]["Close"])

        # ── Action selection ──────────────────────────────────────────────
        if random_baseline:
            action = np.random.randint(env.n_actions)
        else:
            action = agent.select_action(state, greedy=True)

        next_state, reward, done, info = env.step(action)
        total_reward += reward

        # ── Portfolio accounting ──────────────────────────────────────────
        if not info.get("illegal", False):
            if action == 1 and position == 0:        # BUY executed
                tx_cost         = capital * StockTradingEnv.TRANSACTION_COST
                shares_held     = (capital - tx_cost) / current_price
                buy_price_actual = current_price
                capital         = 0.0
                position        = 1
                trades.append((env.current_step - 1, current_price, "BUY"))

            elif action == 2 and position == 1:      # SELL executed
                proceeds        = shares_held * current_price
                tx_cost         = proceeds * StockTradingEnv.TRANSACTION_COST
                capital         = proceeds - tx_cost
                shares_held     = 0.0
                position        = 0
                trades.append((env.current_step - 1, current_price, "SELL"))

        # ── Daily portfolio value ─────────────────────────────────────────
        if position == 1:
            pv = shares_held * current_price
        else:
            pv = capital
        portfolio_values.append(pv)

        # ── Daily return (used for Sharpe & Max Drawdown) ─────────────────
        daily_ret = (pv - prev_value) / max(prev_value, 1e-10)
        step_returns.append(daily_ret)
        prev_value = pv

        state = next_state

    # Force-sell any open position at end of test period (mark-to-market close)
    if position == 1:
        final_price        = float(env.df.iloc[-1]["Close"])
        proceeds           = shares_held * final_price
        tx_cost            = proceeds * StockTradingEnv.TRANSACTION_COST
        portfolio_values[-1] = proceeds - tx_cost

    return (
        np.array(portfolio_values),
        trades,
        np.array(step_returns),
        total_reward,
    )


# ════════════════════════════════════════════════════════════════════════════
# SECTION 8 – PERFORMANCE METRICS
# ════════════════════════════════════════════════════════════════════════════

def compute_metrics(
    portfolio_values: np.ndarray,
    daily_returns:    np.ndarray,
    trades:           list,
    initial_capital:  float = 100_000.0,
) -> dict:
    """
    Compute standard quantitative finance performance metrics.

    Cumulative Return %:
        (Final Value − Initial Capital) / Initial Capital × 100

    Sharpe Ratio (annualised, risk-free rate = 0):
        Sharpe = (mean daily return / std daily return) × sqrt(252)
        sqrt(252) converts daily Sharpe to annual Sharpe.
        A Sharpe > 1.0 is generally considered good; > 2.0 is excellent.

    Maximum Drawdown (MDD):
        MDD = max over t of [(peak_t − trough_t) / peak_t] × 100
        Measures the worst peak-to-trough decline in portfolio value.

    Win Rate:
        Fraction of closed (BUY→SELL) trades where sell_price > buy_price.

    Trade Count:
        Total number of executed trades (BUY + SELL events combined).
    """
    final_value    = portfolio_values[-1]
    cum_return_pct = (final_value - initial_capital) / initial_capital * 100.0

    # Sharpe Ratio (annualised)
    if len(daily_returns) > 1 and np.std(daily_returns) > 1e-10:
        sharpe = (np.mean(daily_returns) / np.std(daily_returns)) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Maximum Drawdown
    running_max  = np.maximum.accumulate(portfolio_values)
    drawdowns    = (running_max - portfolio_values) / (running_max + 1e-10)
    max_drawdown = float(np.max(drawdowns)) * 100.0

    # Win Rate (computed from matched BUY-SELL round trips)
    buy_stack  = []
    sell_pairs = []
    for _, price, side in trades:
        if side == "BUY":
            buy_stack.append(price)
        elif side == "SELL" and buy_stack:
            sell_pairs.append((price, buy_stack.pop(0)))

    wins     = sum(1 for sp, bp in sell_pairs if sp > bp)
    win_rate = (wins / len(sell_pairs) * 100.0) if sell_pairs else 0.0

    return {
        "cum_return_pct": round(cum_return_pct, 2),
        "sharpe_ratio":   round(sharpe, 3),
        "max_drawdown":   round(max_drawdown, 2),
        "win_rate":       round(win_rate, 1),
        "trade_count":    len(trades),
    }


# ════════════════════════════════════════════════════════════════════════════
# SECTION 9 – VISUALISATION
# ════════════════════════════════════════════════════════════════════════════

# ── Consistent colour palette across all plots ────────────────────────────
COLOURS = {
    "q":           "#1565C0",   # deep blue
    "reinforce":   "#E65100",   # deep orange
    "random":      "#757575",   # grey
    "price":       "#263238",   # dark slate
    "buy":         "#2E7D32",   # dark green
    "sell":        "#C62828",   # dark red
    "rolling":     "#F9A825",   # amber
    "bg":          "#FAFAFA",
    "panel":       "#F0F4F8",
    "grid":        "#CFD8DC",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "grid.color":        COLOURS["grid"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
})


def plot_training_curves(
    q_rewards:  list,
    rf_rewards: list,
    window:     int = 50,
    save_path:  str = "training_curves.png",
) -> None:
    """
    Figure 1 – Training Convergence Curves.

    Shows episode-level total reward and 50-episode rolling mean for both
    agents. A rising rolling mean indicates the agent is learning; flat
    or decreasing curves suggest insufficient exploration or reward signal.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor(COLOURS["bg"])
    fig.suptitle(
        "Autonomous RL Stock Trading Agent – Training Convergence",
        fontsize=17, fontweight="bold", y=1.01,
    )

    panels = [
        (axes[0], q_rewards,  "Q-Learning",
         COLOURS["q"],        "Q-Learning Agent (800 Episodes, TD(0))"),
        (axes[1], rf_rewards, "REINFORCE",
         COLOURS["reinforce"], "REINFORCE Agent (600 Episodes, Monte-Carlo PG)"),
    ]

    for ax, rewards, label, colour, title in panels:
        eps       = np.arange(1, len(rewards) + 1)
        rewards_a = np.array(rewards)

        # ── Raw episode rewards (semi-transparent, low-weight) ────────────
        ax.plot(eps, rewards_a, color=colour, alpha=0.20,
                linewidth=0.9, label="Episode Reward")

        # ── Rolling mean (high-weight, amber) ─────────────────────────────
        if len(rewards_a) >= window:
            rolling = pd.Series(rewards_a).rolling(window, min_periods=1).mean().values
            ax.plot(eps, rolling,
                    color=COLOURS["rolling"], linewidth=2.5,
                    label=f"{window}-Ep Rolling Mean", zorder=3)

        # ── Reference line at zero ─────────────────────────────────────────
        ax.axhline(0, color="#90A4AE", linewidth=1.0, linestyle="--", zorder=1)

        # ── Annotation: final rolling mean ────────────────────────────────
        if len(rewards_a) >= window:
            final_rm = rolling[-1]
            ax.annotate(
                f"Final Roll-Mean\n{final_rm:.3f}",
                xy=(len(eps), final_rm),
                xytext=(-60, 20),
                textcoords="offset points",
                fontsize=9,
                color=COLOURS["rolling"],
                arrowprops=dict(arrowstyle="->", color=COLOURS["rolling"], lw=1.5),
            )

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Episode", fontsize=12)
        ax.set_ylabel("Total Episode Reward", fontsize=12)
        ax.legend(fontsize=10, loc="lower right")
        ax.set_facecolor(COLOURS["panel"])
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLOURS["bg"])
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_portfolio_performance(
    q_pv:            np.ndarray,
    rf_pv:           np.ndarray,
    rand_pv:         np.ndarray,
    initial_capital: float = 100_000.0,
    save_path:       str   = "portfolio_performance.png",
) -> None:
    """
    Figure 2 – Cumulative Portfolio Value on Test Set.

    Shows the real monetary value of each agent's portfolio over the 100-day
    test period. Green/red fill above/below initial capital for Q-agent.
    """
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.patch.set_facecolor(COLOURS["bg"])

    days = np.arange(len(q_pv))

    # ── Portfolio lines ────────────────────────────────────────────────────
    ax.plot(days, q_pv,    color=COLOURS["q"],        linewidth=2.8,
            label="Q-Learning Agent", zorder=4)
    ax.plot(days, rf_pv,   color=COLOURS["reinforce"], linewidth=2.8,
            label="REINFORCE Agent",  zorder=4)
    ax.plot(days, rand_pv, color=COLOURS["random"],    linewidth=1.8,
            linestyle="--", label="Random Baseline", zorder=3)

    # ── Initial capital reference line ─────────────────────────────────────
    ax.axhline(
        initial_capital,
        color="#546E7A", linewidth=1.3, linestyle=":",
        label=f"Initial Capital (Rs. {initial_capital:,.0f})",
    )

    # ── Fill above/below initial capital for Q-agent ───────────────────────
    ax.fill_between(days, initial_capital, q_pv,
                    where=(q_pv >= initial_capital),
                    alpha=0.10, color=COLOURS["buy"],  interpolate=True)
    ax.fill_between(days, initial_capital, q_pv,
                    where=(q_pv < initial_capital),
                    alpha=0.10, color=COLOURS["sell"], interpolate=True)

    ax.set_title(
        "Cumulative Portfolio Value – Test Period (Days 400-499)\n"
        "Starting Capital: Rs. 1,00,000",
        fontsize=14, fontweight="bold", pad=14,
    )
    ax.set_xlabel("Test Day Index", fontsize=12)
    ax.set_ylabel("Portfolio Value (Rs.)", fontsize=12)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}")
    )
    ax.legend(fontsize=11, loc="best")
    ax.set_facecolor(COLOURS["panel"])
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLOURS["bg"])
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_price_with_trades(
    df_test:     pd.DataFrame,
    trades:      list,
    test_offset: int = 400,
    save_path:   str = "price_with_trades.png",
) -> None:
    """
    Figure 3 – Test-Period Price Chart with Q-Agent Trade Annotations.

    Top panel   : Close price with BUY (▲ green) and SELL (▼ red) markers.
                  Shaded spans indicate holding periods (green=profit, red=loss).
    Bottom panel: Trading volume bars.
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(18, 11),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    fig.patch.set_facecolor(COLOURS["bg"])

    close  = df_test["Close"].values
    volume = df_test["Volume"].values
    days   = np.arange(len(close))

    # ── Price line with gradient fill ────────────────────────────────────
    ax1.plot(days, close, color=COLOURS["price"], linewidth=2.0,
             label="Close Price", zorder=2)
    ax1.fill_between(days, close.min() * 0.975, close,
                     alpha=0.07, color=COLOURS["price"])

    # ── BUY / SELL trade markers ──────────────────────────────────────────
    buy_pts  = [(s - test_offset, p) for s, p, sd in trades if sd == "BUY"]
    sell_pts = [(s - test_offset, p) for s, p, sd in trades if sd == "SELL"]

    if buy_pts:
        bx, by = zip(*buy_pts)
        ax1.scatter(bx, by, marker="^", color=COLOURS["buy"],
                    s=160, zorder=6, label="BUY (Q-Agent)", edgecolors="white",
                    linewidths=0.8)
        for x, y in zip(bx, by):
            ax1.annotate("B", xy=(x, y), xytext=(0, -16),
                         textcoords="offset points", ha="center",
                         fontsize=7, color=COLOURS["buy"], fontweight="bold")

    if sell_pts:
        sx, sy = zip(*sell_pts)
        ax1.scatter(sx, sy, marker="v", color=COLOURS["sell"],
                    s=160, zorder=6, label="SELL (Q-Agent)", edgecolors="white",
                    linewidths=0.8)
        for x, y in zip(sx, sy):
            ax1.annotate("S", xy=(x, y), xytext=(0, 10),
                         textcoords="offset points", ha="center",
                         fontsize=7, color=COLOURS["sell"], fontweight="bold")

    # ── Shaded holding periods ────────────────────────────────────────────
    buy_q  = []
    for step, price, side in trades:
        adj = step - test_offset
        if side == "BUY":
            buy_q.append((adj, price))
        elif side == "SELL" and buy_q:
            b_step, b_price = buy_q.pop(0)
            shade = COLOURS["buy"] if price >= b_price else COLOURS["sell"]
            ax1.axvspan(b_step, adj, alpha=0.09, color=shade)

    ax1.set_title(
        "Q-Agent Trade Signals – Test Period (Days 400-499)",
        fontsize=14, fontweight="bold", pad=14,
    )
    ax1.set_ylabel("Price (Rs.)", fontsize=12)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.set_facecolor(COLOURS["panel"])
    ax1.grid(True)

    # ── Volume bars ───────────────────────────────────────────────────────
    ax2.bar(days, volume / 1e6, color="#78909C", alpha=0.75, width=1.0)
    ax2.set_ylabel("Volume (M)", fontsize=11)
    ax2.set_xlabel("Test Day Index", fontsize=12)
    ax2.set_facecolor(COLOURS["panel"])
    ax2.grid(True)

    # ── Custom legend for signal types ────────────────────────────────────
    legend_els = [
        Line2D([0], [0], marker="^", color="w",
               markerfacecolor=COLOURS["buy"],  markersize=12, label="BUY  Signal"),
        Line2D([0], [0], marker="v", color="w",
               markerfacecolor=COLOURS["sell"], markersize=12, label="SELL Signal"),
    ]
    ax2.legend(handles=legend_els, loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLOURS["bg"])
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 10 – ASCII METRICS TABLE
# ════════════════════════════════════════════════════════════════════════════

def print_metrics_table(metrics: dict) -> None:
    """
    Print a clean ASCII table of evaluation metrics for all three agents.

    Columns: Agent | Cum Return % | Sharpe Ratio | Max DD % | Win Rate % | Trades
    """
    headers = [
        "Agent", "Cum Return%", "Sharpe Ratio",
        "Max Drawdown%", "Win Rate%", "Trade Count",
    ]
    rows = []
    for name, m in metrics.items():
        rows.append([
            name,
            f"{m['cum_return_pct']:+.2f}%",
            f"{m['sharpe_ratio']:.3f}",
            f"{m['max_drawdown']:.2f}%",
            f"{m['win_rate']:.1f}%",
            str(m["trade_count"]),
        ])

    col_w = [
        max(len(headers[i]), max(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]
    sep = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"
    fmt = "|" + "|".join(f" {{:<{w}}} " for w in col_w) + "|"

    title_line = "  EVALUATION METRICS – TEST SET (Days 400-499)"
    bar        = "=" * len(sep)
    print(f"\n{bar}\n{title_line}\n{bar}")
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)
    print()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 11 – MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    End-to-end pipeline:
        1.  Generate 500-day synthetic OHLCV (GBM + OU + regime shifts)
        2.  Compute RSI, MACD Histogram, Bollinger %B, Momentum
        3.  Discretise indicators into 5-bin quantile bins
        4.  Split into train (days 0-399) / test (days 400-499)
        5.  Train Q-Learning agent (800 episodes, TD(0), ε-greedy)
        6.  Train REINFORCE agent (600 episodes, Monte-Carlo PG, EMA baseline)
        7.  Evaluate all three agents (Q-Agent, REINFORCE, Random) in greedy mode
        8.  Print ASCII metrics table
        9.  Save three PNG visualisation figures
    """
    np.random.seed(42)
    t0 = time.time()

    banner = "=" * 66
    print(f"\n{banner}")
    print("   AUTONOMOUS RL STOCK TRADING AGENT")
    print("   BE Final-Year AI & Data Science Assignment")
    print(f"{banner}\n")

    # ── 1. Data Generation ───────────────────────────────────────────────
    print("[1/6] Generating synthetic OHLCV data (GBM + OU + regimes)...")
    df = generate_ohlcv(n_days=500)
    df = compute_all_indicators(df)
    df = discretise_indicators(df, n_bins=5)
    print(f"      Dataset shape     : {df.shape}")
    print(f"      Close price range : INR {df['Close'].min():.2f} -- "
          f"INR {df['Close'].max():.2f}")
    print(f"      RSI range         : {df['rsi'].min():.1f} -- "
          f"{df['rsi'].max():.1f}")

    # ── 2. Train / Test Split ─────────────────────────────────────────────
    TRAIN_END   = 400
    TEST_OFFSET = TRAIN_END
    df_train    = df.iloc[:TRAIN_END].copy()
    df_test     = df.iloc[TRAIN_END:].copy()
    print(f"\n[2/6] Train/Test Split:")
    print(f"      Train : days 0–{TRAIN_END-1}       ({TRAIN_END} days)")
    print(f"      Test  : days {TRAIN_END}–{len(df)-1}      ({len(df_test)} days)")

    # ── 3. Initialise Environments ─────────────────────────────────────────
    train_env     = StockTradingEnv(df_train, n_bins=5)
    test_env_q    = StockTradingEnv(df_test,  n_bins=5)
    test_env_rf   = StockTradingEnv(df_test,  n_bins=5)
    test_env_rand = StockTradingEnv(df_test,  n_bins=5)

    state_dims = train_env.state_dims     # (5, 5, 5, 5, 2)
    n_actions  = train_env.n_actions      # 3

    # ── 4. Train Q-Learning Agent ──────────────────────────────────────────
    print(f"\n[3/6] Training Q-Learning Agent (800 episodes)...")
    q_agent = QLearningAgent(
        state_dims    = state_dims,
        n_actions     = n_actions,
        alpha         = 0.1,
        gamma         = 0.99,
        epsilon_start = 1.0,
        epsilon_end   = 0.05,
        epsilon_decay = 0.995,
    )
    q_rewards = train_q_agent(train_env, q_agent, n_episodes=800)
    print(f"      Q-Learning done.  Final epsilon = {q_agent.epsilon:.4f}")

    # ── 5. Train REINFORCE Agent ───────────────────────────────────────────
    print(f"\n[4/6] Training REINFORCE Agent (600 episodes)...")
    rf_agent = REINFORCEAgent(
        state_dims    = state_dims,
        n_actions     = n_actions,
        alpha         = 0.01,
        gamma         = 0.99,
        baseline_beta = 0.9,
    )
    rf_rewards = train_reinforce_agent(train_env, rf_agent, n_episodes=600)
    print(f"      REINFORCE done.   EMA baseline = {rf_agent.baseline:.4f}")

    # ── 6. Evaluate All Agents on Test Set ────────────────────────────────
    print(f"\n[5/6] Evaluating agents on test set (greedy / deterministic)...")
    CAPITAL = 100_000.0

    q_pv,    q_trades,    q_rets,    q_r    = evaluate_agent(
        test_env_q,    q_agent,  CAPITAL, agent_type="q")
    rf_pv,   rf_trades,   rf_rets,   rf_r   = evaluate_agent(
        test_env_rf,   rf_agent, CAPITAL, agent_type="reinforce")
    rand_pv, rand_trades, rand_rets, rand_r = evaluate_agent(
        test_env_rand, None,     CAPITAL, random_baseline=True)

    print(f"      Q-Agent    : Final Portfolio INR {q_pv[-1]:>12,.2f} | "
          f"Trades: {len(q_trades)}")
    print(f"      REINFORCE  : Final Portfolio INR {rf_pv[-1]:>12,.2f} | "
          f"Trades: {len(rf_trades)}")
    print(f"      Random     : Final Portfolio INR {rand_pv[-1]:>12,.2f} | "
          f"Trades: {len(rand_trades)}")

    # ── 7. Compute & Print Metrics ─────────────────────────────────────────
    metrics = {
        "Q-Learning" : compute_metrics(q_pv,    q_rets,    q_trades,    CAPITAL),
        "REINFORCE"  : compute_metrics(rf_pv,   rf_rets,   rf_trades,   CAPITAL),
        "Random"     : compute_metrics(rand_pv, rand_rets, rand_trades, CAPITAL),
    }
    print_metrics_table(metrics)

    # ── 8. Save Visualisation Plots ───────────────────────────────────────
    print("[6/6] Saving visualisation plots...")
    plot_training_curves(q_rewards, rf_rewards, window=50)
    plot_portfolio_performance(q_pv, rf_pv, rand_pv, CAPITAL)
    plot_price_with_trades(df_test, q_trades, test_offset=TEST_OFFSET)

    elapsed = time.time() - t0
    print(f"\n{banner}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Output files saved:")
    print(f"    * training_curves.png       – Episode reward convergence")
    print(f"    * portfolio_performance.png – Cumulative portfolio value")
    print(f"    * price_with_trades.png     – Price chart with trade markers")
    print(f"{banner}\n")


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
