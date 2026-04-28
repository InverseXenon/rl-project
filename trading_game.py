"""
====================================================================
  AUTONOMOUS RL TRADING AGENT  —  LIVE ANIMATED DASHBOARD
  trading_game.py
====================================================================

  After training (~60s), an animated trading terminal opens and
  replays both RL agents trading through the 100-day test period.

  Controls
  --------
    SPACE      Pause / Resume replay
    ← / →      Slower / Faster  (500ms → 50ms per frame)
    Q          Switch to Q-Learning agent view
    R          Switch to REINFORCE agent view
    ESC        Quit

  Run: python trading_game.py
====================================================================
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd

# Interactive backend MUST be set before pyplot import
import matplotlib
# Let matplotlib pick the best interactive backend for this OS
# (TkAgg on Windows/Linux, MacOSX on Mac)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════
# COLOUR PALETTE  (Bloomberg Terminal / Dark Trading Theme)
# ═══════════════════════════════════════════════════════════════════
BG     = "#0D1117"   # main background
PANEL  = "#161B22"   # card background
BORDER = "#30363D"   # borders / spines
GRID   = "#21262D"   # gridlines
TEXT   = "#E6EDF3"   # primary text
DIM    = "#6E7681"   # dim text
CYAN   = "#79C0FF"   # price line
GREEN  = "#3FB950"   # BUY / profit
RED    = "#F85149"   # SELL / loss
GOLD   = "#E3B341"   # portfolio sparkline / highlights
BLUE   = "#58A6FF"   # Q-agent accent
PURPLE = "#BC8CFF"   # REINFORCE accent

# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — DATA GENERATION  (GBM + OU + regime shifts)
# ═══════════════════════════════════════════════════════════════════

def generate_ohlcv(n_days=500, s0=1000.0, mu_base=0.0003, sigma=0.015,
                   kappa=0.05, theta=0.0, ou_sigma=0.002):
    dt = 1 / 252
    mu = np.full(n_days, mu_base)
    mu[150:201] = -0.001   # bearish regime
    mu[320:371] = +0.002   # bullish regime

    ou = np.zeros(n_days)
    for t in range(1, n_days):
        ou[t] = ou[t-1] + kappa*(theta - ou[t-1])*dt + ou_sigma*np.sqrt(dt)*np.random.randn()

    close = np.zeros(n_days); close[0] = s0
    z = np.random.randn(n_days)
    for t in range(1, n_days):
        close[t] = close[t-1] * np.exp((mu[t]+ou[t]-0.5*sigma**2)*dt + sigma*np.sqrt(dt)*z[t])

    rng = np.abs(np.random.normal(0, sigma*0.7, n_days))
    op  = close * (1 + np.random.uniform(-0.003, 0.003, n_days))
    hi  = np.maximum(close, op) * (1 + rng/2)
    lo  = np.minimum(close, op) * (1 - rng/2)
    vol = np.random.randint(500_000, 5_000_000, n_days).astype(float)
    return pd.DataFrame({"Open":op,"High":hi,"Low":lo,"Close":close,"Volume":vol})


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — TECHNICAL INDICATORS
# ═══════════════════════════════════════════════════════════════════

def compute_rsi(close, period=14):
    n = len(close); rsi = np.full(n, 50.0)
    d = np.diff(close)
    g = np.where(d > 0, d, 0.0); lo = np.where(d < 0, -d, 0.0)
    ag = np.mean(g[:period]); al = np.mean(lo[:period])
    for i in range(period, n-1):
        ag = (ag*(period-1)+g[i]) / period
        al = (al*(period-1)+lo[i]) / period
        rsi[i+1] = 100 - 100 / (1 + ag/(al+1e-10))
    return rsi

def compute_ema(arr, span):
    a = 2/(span+1); e = np.zeros(len(arr)); e[0] = arr[0]
    for i in range(1, len(arr)):
        e[i] = a*arr[i] + (1-a)*e[i-1]
    return e

def compute_macd_hist(close):
    ml = compute_ema(close, 12) - compute_ema(close, 26)
    return ml - compute_ema(ml, 9)

def compute_bb_pct(close, period=20, ns=2.0):
    bb = np.full(len(close), 0.5)
    for i in range(period, len(close)):
        w = close[i-period:i]; s = np.std(w, ddof=1)+1e-10
        u = np.mean(w)+ns*s; lb = np.mean(w)-ns*s
        bb[i] = (close[i]-lb)/(u-lb+1e-10)
    return bb

def compute_momentum(close, period=5):
    m = np.zeros(len(close))
    for i in range(period, len(close)):
        m[i] = close[i]/close[i-period]-1
    return m

def compute_indicators(df):
    c = df["Close"].values; df = df.copy()
    df["rsi"]       = compute_rsi(c)
    df["macd_hist"] = compute_macd_hist(c)
    df["bb_pct"]    = compute_bb_pct(c)
    df["momentum"]  = compute_momentum(c)
    return df

def discretise(df, n=5):
    df = df.copy()
    for col in ["rsi","macd_hist","bb_pct","momentum"]:
        df[f"{col}_bin"] = (
            pd.qcut(df[col], q=n, labels=False, duplicates="drop")
            .fillna(0).astype(int).clip(0, n-1)
        )
    return df


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — TRADING ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════

class StockEnv:
    TC = 0.001    # 0.1% transaction cost
    HP = 0.0001   # holding penalty per step
    IP = -0.5     # illegal action penalty

    def __init__(self, df, n=5):
        self.df = df.reset_index(drop=True)
        self.n_steps = len(df); self.n_actions = 3
        self.state_dims = (n, n, n, n, 2)
        self.reset()

    def _state(self):
        r = self.df.iloc[self.t]
        return (int(r.rsi_bin), int(r.macd_hist_bin),
                int(r.bb_pct_bin), int(r.momentum_bin), int(self.pos))

    def reset(self):
        self.t = 0; self.pos = 0; self.buy_px = 0.0
        return self._state()

    def step(self, action):
        px   = float(self.df.iloc[self.t]["Close"])
        r    = 0.0
        info = {"illegal": False, "trade": "HOLD", "price": px}

        if action == 1:   # BUY
            if self.pos == 0:
                self.pos = 1; self.buy_px = px; r -= self.TC; info["trade"] = "BUY"
            else:
                r = self.IP; info["illegal"] = True
        elif action == 2:  # SELL
            if self.pos == 1:
                r = (px - self.buy_px)/self.buy_px - self.TC
                self.pos = 0; self.buy_px = 0.0; info["trade"] = "SELL"
            else:
                r = self.IP; info["illegal"] = True
        else:              # HOLD
            if self.pos == 1: r -= self.HP

        self.t += 1; done = (self.t >= self.n_steps)
        safe = min(self.t, self.n_steps-1); old = self.t; self.t = safe
        ns = self._state(); self.t = old
        return ns, r, done, info


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — Q-LEARNING AGENT
# ═══════════════════════════════════════════════════════════════════

class QAgent:
    def __init__(self, dims, na, lr=0.1, g=0.99, eps=1.0, eps_min=0.05, decay=0.995):
        self.lr=lr; self.g=g; self.eps=eps; self.eps_min=eps_min
        self.decay=decay; self.na=na
        self.Q = np.random.uniform(0, 0.01, dims+(na,))  # optimistic init

    def act(self, s, greedy=False):
        if not greedy and np.random.rand() < self.eps:
            return np.random.randint(self.na)
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, r, ns, done):
        tgt = r + (0 if done else self.g*np.max(self.Q[ns]))
        self.Q[s][a] += self.lr * (tgt - self.Q[s][a])

    def decay_eps(self):
        self.eps = max(self.eps_min, self.eps*self.decay)


def train_q(env, agent, n_ep=800):
    rewards = []
    for ep in range(n_ep):
        s = env.reset(); total = 0.0; done = False
        while not done:
            a = agent.act(s); ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done); s = ns; total += r
        agent.decay_eps(); rewards.append(total)
        if (ep+1) % 100 == 0:
            rm = np.mean(rewards[-50:])
            print(f"  [Q]   Ep {ep+1:4d}/800 | ε={agent.eps:.3f} | "
                  f"Roll-50: {rm:7.3f}")
    return rewards


# ═══════════════════════════════════════════════════════════════════
# SECTION 5 — REINFORCE AGENT
# ═══════════════════════════════════════════════════════════════════

class RFAgent:
    def __init__(self, dims, na, lr=0.01, g=0.99, beta=0.9):
        self.lr=lr; self.g=g; self.beta=beta; self.na=na
        self.theta    = np.random.uniform(-0.01, 0.01, dims+(na,))
        self.baseline = 0.0

    def policy(self, s):
        l = self.theta[s] - np.max(self.theta[s])
        e = np.exp(l); return e/(e.sum()+1e-10)

    def act(self, s, greedy=False):
        p = self.policy(s)
        return int(np.argmax(p)) if greedy else int(np.random.choice(self.na, p=p))

    def update(self, traj):
        ss, aa, rr = zip(*traj)
        G = 0.0; rets = []
        for r in reversed(rr): G = r + self.g*G; rets.insert(0, G)
        rets = np.array(rets)
        self.baseline = self.beta*self.baseline + (1-self.beta)*rets.mean()
        for s, a, G_t in zip(ss, aa, rets):
            adv = G_t - self.baseline; p = self.policy(s)
            grad = -p.copy(); grad[a] += 1.0
            self.theta[s] += self.lr * adv * grad


def train_rf(env, agent, n_ep=600):
    rewards = []
    for ep in range(n_ep):
        s = env.reset(); traj = []; done = False
        while not done:
            a = agent.act(s); ns, r, done, _ = env.step(a)
            traj.append((s, a, r)); s = ns
        total = sum(t[2] for t in traj)
        rewards.append(total); agent.update(traj)
        if (ep+1) % 100 == 0:
            rm = np.mean(rewards[-50:])
            print(f"  [RF]  Ep {ep+1:4d}/600 | b={agent.baseline:.3f} | "
                  f"Roll-50: {rm:7.3f}")
    return rewards


# ═══════════════════════════════════════════════════════════════════
# SECTION 6 — EVALUATE (returns per-step log for animation)
# ═══════════════════════════════════════════════════════════════════

def evaluate(env, agent, capital=100_000.0, random_mode=False):
    """
    Runs a greedy rollout on the test env, recording every step for animation.
    Returns (log, trades) where:
        log    = list of dicts {day, price, action, pv, trade, illegal}
        trades = list of (day, price, "BUY"/"SELL")
    """
    s = env.reset(); cap = capital; shares = 0.0; pos = 0
    log = []; trades = []

    done = False
    while not done:
        px = float(env.df.iloc[env.t]["Close"])
        a  = (np.random.randint(env.n_actions) if random_mode
              else agent.act(s, greedy=True))
        ns, r, done, info = env.step(a)

        if not info["illegal"]:
            if a == 1 and pos == 0:
                shares = (cap * (1 - StockEnv.TC)) / px
                cap = 0.0; pos = 1
                trades.append((env.t - 1, px, "BUY"))
            elif a == 2 and pos == 1:
                cap = shares * px * (1 - StockEnv.TC)
                shares = 0.0; pos = 0
                trades.append((env.t - 1, px, "SELL"))

        pv = shares * px if pos == 1 else cap
        log.append({"day": env.t - 1, "price": px, "action": a,
                     "pv": pv, "trade": info["trade"], "illegal": info["illegal"]})
        s = ns

    # Mark-to-market close for any open position
    if pos == 1:
        fp = float(env.df.iloc[-1]["Close"])
        log[-1]["pv"] = shares * fp * (1 - StockEnv.TC)

    return log, trades


# ═══════════════════════════════════════════════════════════════════
# SECTION 7 — ANIMATED TRADING DASHBOARD
# ═══════════════════════════════════════════════════════════════════

class TradingDashboard:
    """
    Real-time animated trading terminal built with Matplotlib.

    The dashboard replays the 100-day test period frame-by-frame,
    showing the selected RL agent's decisions as they happen.
    """

    SPEEDS = [500, 350, 200, 150, 100, 75, 50]   # ms per frame

    def __init__(self, test_data, agents_data):
        self.close = test_data["close"]
        self.rsi   = test_data["rsi"]
        self.macd  = test_data["macd"]
        self.n     = len(self.close)
        self.agents      = agents_data     # {'q': ..., 'rf': ...}
        self.current     = "q"
        self.frame       = 0
        self.paused      = False
        self.speed_idx   = 2               # default 200ms
        self.blink       = True
        self.CAPITAL     = 100_000.0
        self._macd_fp    = None
        self._macd_fn    = None

        self._setup_theme()
        self._build_layout()
        self._init_price_chart()
        self._init_rsi_chart()
        self._init_macd_chart()
        self._init_portfolio_card()
        self._init_action_card()
        self._init_stats_card()

    # ── Theme ──────────────────────────────────────────────────────
    def _setup_theme(self):
        plt.rcParams.update({
            "figure.facecolor": BG,
            "axes.facecolor":   PANEL,
            "text.color":       TEXT,
            "xtick.color":      DIM,
            "ytick.color":      DIM,
            "axes.edgecolor":   BORDER,
            "grid.color":       GRID,
            "grid.linewidth":   0.5,
            "grid.linestyle":   "--",
            "axes.grid":        True,
        })

    # ── Layout ─────────────────────────────────────────────────────
    def _build_layout(self):
        self.fig = plt.figure(figsize=(20, 11), dpi=90, facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title(
                "RL Trading Agent  |  Live Dashboard")
        except Exception:
            pass

        # Master title
        self.fig.text(
            0.5, 0.965,
            "AUTONOMOUS RL STOCK TRADING AGENT  —  LIVE ANIMATED DASHBOARD",
            ha="center", va="top", fontsize=13, fontweight="bold",
            color=TEXT, family="monospace",
        )
        # LIVE blink indicator
        self.live_dot = self.fig.text(
            0.97, 0.965, "● LIVE", ha="right", va="top",
            fontsize=10, color=GREEN, family="monospace", fontweight="bold",
        )

        gs = gridspec.GridSpec(
            4, 10, figure=self.fig,
            hspace=0.50, wspace=0.55,
            left=0.05, right=0.97,
            top=0.91, bottom=0.06,
            height_ratios=[3, 1, 1, 0.9],
        )

        self.ax_price  = self.fig.add_subplot(gs[0:2, 0:6])
        self.ax_rsi    = self.fig.add_subplot(gs[2, 0:6])
        self.ax_macd   = self.fig.add_subplot(gs[3, 0:6])
        self.ax_port   = self.fig.add_subplot(gs[0, 6:10])
        self.ax_action = self.fig.add_subplot(gs[1, 6:10])
        self.ax_stats  = self.fig.add_subplot(gs[2:4, 6:10])

        for ax in [self.ax_price, self.ax_rsi, self.ax_macd]:
            ax.set_facecolor(PANEL)
            ax.tick_params(labelsize=8, colors=DIM)
            for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

        for ax in [self.ax_port, self.ax_action, self.ax_stats]:
            ax.set_facecolor(PANEL)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER); sp.set_linewidth(1.8)

    # ── Price chart setup ──────────────────────────────────────────
    def _init_price_chart(self):
        n = self.n; c = self.close
        self.ax_price.set_xlim(-1, n)
        self.ax_price.set_ylim(c.min()*0.989, c.max()*1.011)
        self.ax_price.set_ylabel("Price  (INR)", fontsize=9, color=TEXT)
        self.ax_price.tick_params(labelbottom=False)
        self.ax_price.set_title(
            "TEST PERIOD  |  Days 400 – 499",
            fontsize=8, color=DIM, loc="left", pad=5,
        )

        self.ln_price, = self.ax_price.plot([], [], color=CYAN, lw=1.8, zorder=3)
        self.vline = self.ax_price.axvline(0, color=GOLD, lw=1.0,
                                            alpha=0.55, ls="--", zorder=4)

        self.sc_buy  = self.ax_price.scatter([], [], marker="^", c=GREEN,
                                              s=150, zorder=6,
                                              edgecolors="white", linewidths=0.6)
        self.sc_sell = self.ax_price.scatter([], [], marker="v", c=RED,
                                              s=150, zorder=6,
                                              edgecolors="white", linewidths=0.6)

        # Portfolio sparkline on secondary y-axis
        self.ax2 = self.ax_price.twinx()
        self.ax2.tick_params(labelsize=7, colors=GOLD)
        self.ax2.spines["right"].set_edgecolor(BORDER)
        self.ax2.set_facecolor(PANEL)
        self.ln_port, = self.ax2.plot([], [], color=GOLD, lw=1.1,
                                       alpha=0.55, zorder=1)
        self.ax2.set_ylabel("Portfolio", color=GOLD, fontsize=7)

        # Agent label (top-right of price chart)
        self.agent_lbl = self.ax_price.text(
            0.995, 0.97, "Q-LEARNING", ha="right", va="top",
            transform=self.ax_price.transAxes,
            fontsize=9, color=BLUE, family="monospace", fontweight="bold",
        )

    # ── RSI chart setup ────────────────────────────────────────────
    def _init_rsi_chart(self):
        n = self.n
        self.ax_rsi.set_xlim(-1, n)
        self.ax_rsi.set_ylim(0, 100)
        self.ax_rsi.set_ylabel("RSI (14)", fontsize=8, color=TEXT)
        self.ax_rsi.tick_params(labelbottom=False)
        self.ax_rsi.axhline(70, color=RED,   lw=0.7, ls="--", alpha=0.8)
        self.ax_rsi.axhline(30, color=GREEN, lw=0.7, ls="--", alpha=0.8)
        self.ax_rsi.axhline(50, color=DIM,   lw=0.4, ls=":", alpha=0.4)
        self.ax_rsi.axhspan(70, 100, alpha=0.04, color=RED)
        self.ax_rsi.axhspan(0,   30, alpha=0.04, color=GREEN)
        self.ax_rsi.text(n-1, 73, "OB 70", color=RED,   fontsize=6,
                         ha="right", va="bottom")
        self.ax_rsi.text(n-1, 27, "OS 30", color=GREEN, fontsize=6,
                         ha="right", va="top")
        self.ln_rsi, = self.ax_rsi.plot([], [], color=PURPLE, lw=1.2)

    # ── MACD chart setup ───────────────────────────────────────────
    def _init_macd_chart(self):
        n = self.n; m = self.macd
        lim = max(abs(m.min()), abs(m.max())) * 1.35
        self.ax_macd.set_xlim(-1, n)
        self.ax_macd.set_ylim(-lim, lim)
        self.ax_macd.set_ylabel("MACD Hist", fontsize=8, color=TEXT)
        self.ax_macd.set_xlabel("Test Day Index", fontsize=8, color=DIM)
        self.ax_macd.axhline(0, color=DIM, lw=0.5)
        self.ln_macd, = self.ax_macd.plot([], [], color=GOLD, lw=1.0)

    # ── Portfolio card ─────────────────────────────────────────────
    def _init_portfolio_card(self):
        ax = self.ax_port
        ax.text(0.5, 0.91, "PORTFOLIO  VALUE", ha="center", va="top",
                transform=ax.transAxes, fontsize=8, color=DIM,
                family="monospace", fontweight="bold")
        self.t_val = ax.text(0.5, 0.54, "INR 1,00,000",
                              ha="center", va="center",
                              transform=ax.transAxes,
                              fontsize=17, fontweight="bold",
                              color=TEXT, family="monospace")
        self.t_pct = ax.text(0.5, 0.19, "  0.00%",
                              ha="center", va="center",
                              transform=ax.transAxes,
                              fontsize=12, color=DIM, family="monospace")

    # ── Action card ────────────────────────────────────────────────
    def _init_action_card(self):
        ax = self.ax_action
        ax.text(0.5, 0.88, "TRADING  SIGNAL", ha="center", va="top",
                transform=ax.transAxes, fontsize=8, color=DIM,
                family="monospace", fontweight="bold")
        self.t_action = ax.text(0.5, 0.43, "—   HOLD",
                                 ha="center", va="center",
                                 transform=ax.transAxes,
                                 fontsize=21, fontweight="bold",
                                 color=DIM, family="monospace")

    # ── Stats card ─────────────────────────────────────────────────
    def _init_stats_card(self):
        ax = self.ax_stats
        ax.text(0.5, 0.97, "LIVE  STATISTICS", ha="center", va="top",
                transform=ax.transAxes, fontsize=8, color=DIM,
                family="monospace", fontweight="bold")

        rows = [
            ("DAY",      "0 / 100"),
            ("AGENT",    "Q-LEARNING"),
            ("TRADES",   "0"),
            ("WIN RATE", "—"),
            ("RETURN",   "0.00%"),
            ("SPEED",    "200ms  /frame"),
        ]
        self.sv = {}
        for i, (k, v) in enumerate(rows):
            y = 0.83 - i * 0.14
            ax.text(0.06, y, f"{k}:", ha="left", va="center",
                    transform=ax.transAxes,
                    fontsize=8, color=DIM, family="monospace")
            self.sv[k] = ax.text(
                0.97, y, v, ha="right", va="center",
                transform=ax.transAxes,
                fontsize=8, color=TEXT, family="monospace", fontweight="bold",
            )

        ax.text(0.5, 0.02,
                "SPACE:pause   ← →:speed   Q / R:agent",
                ha="center", va="bottom", transform=ax.transAxes,
                fontsize=6, color=DIM, family="monospace")

    # ── Helpers ────────────────────────────────────────────────────
    def _win_rate(self, trades):
        bp = []; wins = 0; tot = 0
        for _, px, side in trades:
            if side == "BUY":
                bp.append(px)
            elif side == "SELL" and bp:
                tot += 1
                if px > bp.pop(0): wins += 1
        return wins / tot * 100 if tot > 0 else 0.0

    def _reset_charts(self):
        """Clear all animated artists (called when switching agent or replaying)."""
        self.ln_price.set_data([], [])
        self.ln_port.set_data([], [])
        self.ln_rsi.set_data([], [])
        self.ln_macd.set_data([], [])
        self.sc_buy.set_offsets(np.empty((0, 2)))
        self.sc_sell.set_offsets(np.empty((0, 2)))
        for attr in ("_macd_fp", "_macd_fn"):
            obj = getattr(self, attr)
            if obj is not None:
                obj.remove()
                setattr(self, attr, None)

    # ── Core animation callback ────────────────────────────────────
    def animate(self, frame):
        if self.paused:
            return

        f = frame % self.n       # loop seamlessly
        if f == 0 and frame > 0:
            self._reset_charts()  # clean replay on loop

        self.frame = f

        ag     = self.agents[self.current]
        log    = ag["log"]
        trades = ag["trades"]
        c      = self.close
        rsi    = self.rsi
        macd   = self.macd
        xs     = np.arange(f + 1)

        # ── Price line ────────────────────────────────────────────
        self.ln_price.set_data(xs, c[:f+1])
        self.vline.set_xdata([f, f])

        # ── BUY / SELL markers ────────────────────────────────────
        tbuy  = [(s, p) for s,p,sd in trades if sd == "BUY"  and s <= f]
        tsell = [(s, p) for s,p,sd in trades if sd == "SELL" and s <= f]

        if tbuy:
            bx, by = zip(*tbuy)
            self.sc_buy.set_offsets(np.column_stack([list(bx), list(by)]))
        else:
            self.sc_buy.set_offsets(np.empty((0, 2)))

        if tsell:
            sx, sy = zip(*tsell)
            self.sc_sell.set_offsets(np.column_stack([list(sx), list(sy)]))
        else:
            self.sc_sell.set_offsets(np.empty((0, 2)))

        # ── Portfolio sparkline ───────────────────────────────────
        pvs = [d["pv"] for d in log[:f+1]]
        if pvs:
            lo = min(pvs) * 0.9975; hi = max(pvs) * 1.0025
            if abs(hi - lo) < 10: lo -= 50; hi += 50
            self.ax2.set_ylim(lo, hi)
            self.ln_port.set_data(xs, pvs)

        # ── RSI ───────────────────────────────────────────────────
        self.ln_rsi.set_data(xs, rsi[:f+1])

        # ── MACD filled histogram ──────────────────────────────────
        mv = macd[:f+1]
        self.ln_macd.set_data(xs, mv)
        if self._macd_fp is not None: self._macd_fp.remove()
        if self._macd_fn is not None: self._macd_fn.remove()
        if f >= 1:
            self._macd_fp = self.ax_macd.fill_between(
                xs, mv, 0, where=(mv >= 0), alpha=0.35, color=GREEN)
            self._macd_fn = self.ax_macd.fill_between(
                xs, mv, 0, where=(mv < 0),  alpha=0.35, color=RED)
        else:
            self._macd_fp = None
            self._macd_fn = None

        # ── Portfolio value card ───────────────────────────────────
        pv  = log[f]["pv"]
        pct = (pv - self.CAPITAL) / self.CAPITAL * 100
        col = GREEN if pv >= self.CAPITAL else RED
        arr = "▲" if pv >= self.CAPITAL else "▼"
        self.t_val.set_text(f"INR {pv:>10,.0f}")
        self.t_val.set_color(col)
        self.t_pct.set_text(f"{arr}  {pct:+.2f}%")
        self.t_pct.set_color(col)

        # ── Action / signal card ───────────────────────────────────
        trade = log[f]["trade"]
        if trade == "BUY":
            self.t_action.set_text("▲   BUY")
            self.t_action.set_color(GREEN)
            self.ax_action.set_facecolor("#0D2818")
        elif trade == "SELL":
            self.t_action.set_text("▼   SELL")
            self.t_action.set_color(RED)
            self.ax_action.set_facecolor("#2D1016")
        else:
            self.t_action.set_text("—   HOLD")
            self.t_action.set_color(DIM)
            self.ax_action.set_facecolor(PANEL)

        # ── Stats card ────────────────────────────────────────────
        tsf  = [(s,p,sd) for s,p,sd in trades if s <= f]
        wr   = self._win_rate(tsf)
        an   = "Q-LEARNING" if self.current == "q" else "REINFORCE"
        ac   = BLUE if self.current == "q" else PURPLE
        spd  = f"{self.SPEEDS[self.speed_idx]}ms / frame"

        self.sv["DAY"].set_text(f"{f+1} / 100")
        self.sv["AGENT"].set_text(an);  self.sv["AGENT"].set_color(ac)
        self.sv["TRADES"].set_text(str(len(tsf)))
        self.sv["WIN RATE"].set_text(f"{wr:.0f}%" if tsf else "—")
        self.sv["RETURN"].set_text(f"{pct:+.2f}%")
        self.sv["RETURN"].set_color(col)
        self.sv["SPEED"].set_text(spd)

        # ── Agent label on chart ───────────────────────────────────
        self.agent_lbl.set_text(an)
        self.agent_lbl.set_color(ac)

        # ── LIVE blink ────────────────────────────────────────────
        self.blink = not self.blink
        self.live_dot.set_alpha(1.0 if self.blink else 0.15)

    # ── Keyboard controls ──────────────────────────────────────────
    def on_key(self, event):
        k = event.key
        if k == " ":
            self.paused = not self.paused
        elif k == "right":
            self.speed_idx = min(self.speed_idx + 1, len(self.SPEEDS) - 1)
            self.anim.event_source.interval = self.SPEEDS[self.speed_idx]
        elif k == "left":
            self.speed_idx = max(self.speed_idx - 1, 0)
            self.anim.event_source.interval = self.SPEEDS[self.speed_idx]
        elif k.lower() == "q" and self.current != "q":
            self.current = "q"; self._reset_charts()
        elif k.lower() == "r" and self.current != "rf":
            self.current = "rf"; self._reset_charts()
        elif k == "escape":
            plt.close("all")

    # ── Launch ────────────────────────────────────────────────────
    def run(self):
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.anim = FuncAnimation(
            self.fig,
            self.animate,
            frames=self.n * 10_000,   # effectively infinite
            interval=self.SPEEDS[self.speed_idx],
            repeat=True,
            blit=False,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.show()


# ═══════════════════════════════════════════════════════════════════
# SECTION 8 — MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 62)
    print("   AUTONOMOUS RL TRADING AGENT  —  LIVE ANIMATED DASHBOARD")
    print("=" * 62)
    print("\n  Training agents on 400 days of data (~60s)...")
    print("  The animated window will open when training completes.\n")

    np.random.seed(42)
    t0 = time.time()

    # ── 1. Data ──────────────────────────────────────────────────
    print("[1/5] Generating synthetic OHLCV data...")
    df = generate_ohlcv()
    df = compute_indicators(df)
    df = discretise(df)
    print(f"      Price range: INR {df['Close'].min():.2f} – INR {df['Close'].max():.2f}")

    # ── 2. Split ──────────────────────────────────────────────────
    TRAIN_END = 400
    df_train  = df.iloc[:TRAIN_END].copy()
    df_test   = df.iloc[TRAIN_END:].copy().reset_index(drop=True)
    print(f"      Train: 400 days  |  Test: 100 days\n")

    # ── 3. Environments ───────────────────────────────────────────
    env_tr  = StockEnv(df_train)
    env_tq  = StockEnv(df_test)
    env_trf = StockEnv(df_test)
    dims    = env_tr.state_dims
    na      = env_tr.n_actions

    # ── 4. Train ──────────────────────────────────────────────────
    print("[2/5] Training Q-Learning Agent (800 episodes)...")
    q_agent = QAgent(dims, na)
    train_q(env_tr, q_agent)
    print(f"      Done.  Final ε = {q_agent.eps:.4f}\n")

    print("[3/5] Training REINFORCE Agent (600 episodes)...")
    rf_agent = RFAgent(dims, na)
    train_rf(env_tr, rf_agent)
    print(f"      Done.  EMA baseline = {rf_agent.baseline:.4f}\n")

    # ── 5. Evaluate ───────────────────────────────────────────────
    print("[4/5] Evaluating both agents on test set (greedy)...")
    q_log,  q_trades  = evaluate(env_tq,  q_agent)
    rf_log, rf_trades = evaluate(env_trf, rf_agent)

    print(f"      Q-Agent   : INR {q_log[-1]['pv']:>10,.2f}  |  Trades: {len(q_trades)}")
    print(f"      REINFORCE : INR {rf_log[-1]['pv']:>10,.2f}  |  Trades: {len(rf_trades)}")
    print(f"\n  Training & evaluation: {time.time()-t0:.1f}s total")

    # ── 6. Launch Dashboard ───────────────────────────────────────
    test_data = {
        "close": df_test["Close"].values,
        "rsi":   df_test["rsi"].values,
        "macd":  df_test["macd_hist"].values,
    }
    agents_data = {
        "q":  {"log": q_log,  "trades": q_trades},
        "rf": {"log": rf_log, "trades": rf_trades},
    }

    print("\n[5/5] Launching animated dashboard...")
    print("=" * 62)
    print("  Controls:")
    print("    SPACE       Pause / Resume")
    print("    ← / →       Slower / Faster")
    print("    Q           Q-Learning agent view")
    print("    R           REINFORCE agent view")
    print("    ESC         Quit")
    print("=" * 62 + "\n")

    db = TradingDashboard(test_data, agents_data)
    db.run()


if __name__ == "__main__":
    main()
