import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Output directory (same folder as this script, cross-platform) ──────────
OUTPUT_DIR = Path(__file__).parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# for easily changing the simulation parameters

CONFIG = {
    # Simulation scale
    'EPISODES'       : 500,    # total training episodes
    'STEPS_PER_EP'   : 100,    # steps (ticks) per episode
    'LAMBDA_ARRIVAL' : 2,    # Poisson rate: avg vehicles/leg/step

    # Environment physics
    'DEPLETION_RATE' : 5,      # vehicles cleared per green step per leg

    # Q-learning hyperparameters
    'EPSILON_START'  : 1.0,    # exploration starts fully random
    'EPSILON_END'    : 0.01,   # floor — never stop exploring entirely
    'ALPHA'          : 0.1,    # learning rate
    'GAMMA'          : 0.9,    # discount factor

    # Plot settings
    'MA_WINDOW'      : 20,     # moving-average smoothing window (episodes)

    # Reproducibility
    'SEED'           : 42,
}

# Colour palette and global matplotlib style

PALETTE = {
    'north': '#4C72B0',
    'south': '#55A868',
    'east' : '#C44E52',
    'west' : '#8172B3',
    'rl'   : '#2196F3',
    'fixed': '#FF7043',
    'bg'   : '#F7F7F7',
    'grid' : '#E0E0E0',
}

plt.rcParams.update({
    'font.family'      : 'DejaVu Sans',
    'axes.facecolor'   : PALETTE['bg'],
    'figure.facecolor' : 'white',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.color'       : PALETTE['grid'],
    'grid.linestyle'   : '--',
    'grid.linewidth'   : 0.7,
    'axes.labelsize'   : 10,
    'axes.titlesize'   : 11,
    'axes.titleweight' : 'bold',
    'axes.titlepad'    : 8,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 9,
    'legend.frameon'   : True,
    'legend.framealpha': 0.9,
    'legend.edgecolor' : PALETTE['grid'],
    'legend.fontsize'  : 8,
    'figure.dpi'       : 120,
})

# Step 1 — Pre-generate ALL traffic arrivals

def generate_arrivals(
    episodes      : int   = CONFIG['EPISODES'],
    steps_per_ep  : int   = CONFIG['STEPS_PER_EP'],
    lambda_arrival: float = CONFIG['LAMBDA_ARRIVAL'],
    seed          : int   = CONFIG['SEED'],
) -> np.ndarray:
    """
    Draw every vehicle arrival for the entire experiment in one shot.

    """
    rng = np.random.default_rng(seed)
    return rng.poisson(lambda_arrival, size=(episodes, steps_per_ep, 4))

# Step 2 — Environment

class TrafficJunction:
    """
    Simulates a 4-leg signalised intersection.
    
    """

    LEVEL_LOW    = 4   # queue boundary: Low / Medium
    LEVEL_MEDIUM = 9   # queue boundary: Medium / High

    def __init__(self, depletion_rate: int = CONFIG['DEPLETION_RATE']) -> None:
        self.depletion_rate = depletion_rate
        self.reset()

    def reset(self) -> tuple:

        self.queues              = np.zeros(4, dtype=int)
        self.cumulative_arrivals = np.zeros(4, dtype=int)
        self.queue_history       = []          # one entry per step: raw queue array
        return self._get_state()

    def _get_state(self) -> tuple:

        def level(q: int) -> int:
            if q <= self.LEVEL_LOW   : return 0
            if q <= self.LEVEL_MEDIUM: return 1
            return 2
        return tuple(level(q) for q in self.queues)

    def step(
        self,
        action  : int,
        arrivals: np.ndarray,
    ) -> tuple[tuple, float]:
        """
        Advance the simulation by one time-step.

        """
        # Add arriving vehicles to every leg
        self.queues              += arrivals
        self.cumulative_arrivals += arrivals

        # Deplete the two legs that have green
        green_legs = [0, 1] if action == 0 else [2, 3]
        for i in green_legs:
            self.queues[i] = max(0, self.queues[i] - self.depletion_rate)

        reward = -int(self.queues.sum())
        self.queue_history.append(self.queues.copy())
        return self._get_state(), reward

# Step 3 — Q-Learning functions

def build_q_table() -> np.ndarray:
    return np.zeros((3, 3, 3, 3, 2), dtype=float)


def choose_action(
    state  : tuple,
    q_table: np.ndarray,
    epsilon: float,
    rng    : np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(2))            # random: 0 or 1
    return int(np.argmax(q_table[state]))      # greedy: best known action


def q_update(
    q_table   : np.ndarray,
    state     : tuple,
    action    : int,
    reward    : float,
    next_state: tuple,
    alpha     : float = CONFIG['ALPHA'],
    gamma     : float = CONFIG['GAMMA'],
) -> None:
    """
    Apply the Q-learning update rule in-place.

    Q(s,a) ← Q(s,a) + α · [r + γ·max Q(s',a') − Q(s,a)]
                                   └── TD target ──────┘
                            └──────── TD error ─────────┘

    Parameters
    ----------
    q_table    : the table being updated (modified in place)
    state      : current state  s
    action     : action taken   a
    reward     : reward received r
    next_state : resulting state s'
    alpha      : learning rate — how much to shift Q toward the new estimate
    gamma      : discount — how much future rewards are worth today
    """
    td_error = reward + gamma * np.max(q_table[next_state]) - q_table[state][action]
    q_table[state][action] += alpha * td_error

# Step 4 — Single shared simulation loop

def run_simulation(cfg: dict = CONFIG) -> dict:
    """
    Run the full experiment and return all results.

    """
    episodes       = cfg['EPISODES']
    steps_per_ep   = cfg['STEPS_PER_EP']
    lambda_arrival = cfg['LAMBDA_ARRIVAL']
    epsilon_start  = cfg['EPSILON_START']
    epsilon_end    = cfg['EPSILON_END']
    alpha          = cfg['ALPHA']
    gamma          = cfg['GAMMA']
    seed           = cfg['SEED']
    depletion_rate = cfg['DEPLETION_RATE']

    # ── Pre-generate all traffic arrivals (shared by both agents) ──────────
    all_arrivals = generate_arrivals(episodes, steps_per_ep, lambda_arrival, seed)

    # ── Dedicated RNG for the agent's ε-greedy coin flips only ────────────
    # Using seed+999 keeps it independent from the traffic RNG (seed)
    # while still being fully reproducible.
    agent_rng = np.random.default_rng(seed + 999)

    q_table = build_q_table()
    rl_env  = TrafficJunction(depletion_rate=depletion_rate)
    fix_env = TrafficJunction(depletion_rate=depletion_rate)

    # Linear epsilon decay: drops by a fixed amount each episode
    epsilon_decay   = (epsilon_start - epsilon_end) / episodes
    current_epsilon = epsilon_start

    rl_ep_avg_queues    = []
    fixed_ep_avg_queues = []
    ep_cum_arrivals     = []

    for ep in range(episodes):

        ep_arrivals = all_arrivals[ep]   # shape: (steps_per_ep, 4)

        # ── RL agent ──────────────────────────────────────────────────────
        state = rl_env.reset()
        for step in range(steps_per_ep):
            action             = choose_action(state, q_table, current_epsilon, agent_rng)
            next_state, reward = rl_env.step(action, ep_arrivals[step])
            q_update(q_table, state, action, reward, next_state, alpha, gamma)
            state = next_state

        # Decay epsilon after each episode (not each step)
        current_epsilon = max(epsilon_end, current_epsilon - epsilon_decay)

        rl_ep_avg_queues.append(
            float(np.mean([q.sum() for q in rl_env.queue_history]))
        )
        ep_cum_arrivals.append(rl_env.cumulative_arrivals.copy())

        # ── Fixed-time controller — identical arrivals ─────────────────────
        fix_env.reset()
        for step in range(steps_per_ep):
            # 10-step NS green, then 10-step EW green, repeating
            action = 0 if (step // 10) % 2 == 0 else 1
            fix_env.step(action, ep_arrivals[step])

        fixed_ep_avg_queues.append(
            float(np.mean([q.sum() for q in fix_env.queue_history]))
        )

    return {
        'q_table'            : q_table,
        'rl_ep_avg_queues'   : rl_ep_avg_queues,
        'fixed_ep_avg_queues': fixed_ep_avg_queues,
        'ep_cum_arrivals'    : ep_cum_arrivals,
    }


# Step 5 — Plots

def _moving_avg(data: list, w: int) -> np.ndarray:
    """Compute a simple moving average with a window of w episodes."""
    return np.convolve(data, np.ones(w) / w, mode='valid')


# Custom first Graph
def plot_cumulative_arrivals(ep_cum_arrivals : int) -> None:
    """Task 1: Simple 2x2 grid for vehicle arrivals per leg."""
    data = np.array(ep_cum_arrivals)
    legs = ['North Leg', 'South Leg', 'East Leg', 'West Leg']
    keys = ['north', 'south', 'east', 'west']
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle('Vehicle Arrivals per Leg (500 Episodes)', fontsize=14, fontweight='bold')

    for i, ax in enumerate(axs.flat):
        color = PALETTE[keys[i]]
        ax.plot(data[:, i], color=color, linewidth=1.5)
        ax.set_title(legs[i])
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Vehicles')
        ax.grid(True, linestyle=':', alpha=0.6)
    
    plt.subplots_adjust(left=0.1, right=0.9, top=0.88, bottom=0.1, 
                        hspace=0.4, wspace=0.3)
    
    plt.savefig('task1_cumulative_arrivals.png', 
                dpi=300, 
                bbox_inches='tight', 
                pad_inches=0.3)
    plt.tight_layout(pad=3.0,rect=[0, 0.03, 1, 0.95])
    plt.show()


def plot_task4_bar(avg_rl: float, avg_fixed: float) -> None:
    """
    Task 4 — Bar chart comparing average queue length of both controllers.

    """
    labels = ['Fixed-Time\nSignal', 'RL Agent\n(Q-Learning)']
    values = [avg_fixed, avg_rl]
    colors = [PALETTE['fixed'], PALETTE['rl']]
    pct    = (avg_fixed - avg_rl) / avg_fixed * 100
    v_max  = max(values)

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)

    bars = ax.bar(labels, values, color=colors, width=0.42,
                  zorder=3, edgecolor='white', linewidth=1.2)

    # Numeric label above each bar
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + v_max * 0.015,
            f'{val:.2f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold',
        )

    # Improvement bracket
    x0   = bars[0].get_x() + bars[0].get_width() / 2
    x1   = bars[1].get_x() + bars[1].get_width() / 2
    y_br = v_max * 1.10
    ax.annotate('', xy=(x1, y_br), xytext=(x0, y_br),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.4))
    ax.text((x0 + x1) / 2, y_br + v_max * 0.025,
            f'{pct:.1f}% reduction',
            ha='center', fontsize=9, color='#333')

    ax.set_ylabel('Average Queue Length (vehicles)')
    ax.set_title('Task 4 — RL Agent vs Fixed-Time Baseline')
    ax.set_ylim(0, v_max * 1.35)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f'))

    plt.savefig(OUTPUT_DIR / 'task4_bar_comparison.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("  task4_bar_comparison.png saved.")


def plot_learning_curves(
    rl_data   : list,
    fixed_data: list,
    window    : int = CONFIG['MA_WINDOW'],
    episodes  : int = CONFIG['EPISODES'],
) -> None:
    """
    Task 4 — Stacked learning curves: RL (top) and Fixed-Time (bottom).

    """
    xs      = np.arange(episodes)
    xs_s    = np.arange(window - 1, episodes)
    rl_s    = _moving_avg(rl_data,    window)
    fix_s   = _moving_avg(fixed_data, window)
    rl_mean = float(np.mean(rl_data[-50:]))
    fx_mean = float(np.mean(fixed_data))

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(12, 7),
        sharex=True,
        constrained_layout=True,
    )
    fig.suptitle(
        f'Task 4 — Learning Curves: RL Agent vs Fixed-Time ({episodes} Episodes)',
        fontsize=13, fontweight='bold',
    )

    # ── RL subplot ────────────────────────────────────────────────
    ax1.fill_between(xs, rl_data, alpha=0.10, color=PALETTE['rl'])
    ax1.plot(xs, rl_data, color=PALETTE['rl'], alpha=0.25, linewidth=0.7)
    ax1.plot(xs_s, rl_s,  color=PALETTE['rl'], linewidth=2.2,
             label=f'{window}-ep moving avg')
    ax1.axhline(rl_mean, color=PALETTE['rl'], linestyle=':', linewidth=1.4,
                label=f'Last-50 mean = {rl_mean:.2f}')
    ax1.set_title('Reinforcement Learning Agent (Q-Learning)',
                  loc='left', color=PALETTE['rl'])
    ax1.set_ylabel('Avg Queue Length (vehicles)')
    ax1.legend(loc='upper right')

    # ── Fixed-Time subplot ────────────────────────────────────────
    ax2.fill_between(xs, fixed_data, alpha=0.10, color=PALETTE['fixed'])
    ax2.plot(xs, fixed_data, color=PALETTE['fixed'], alpha=0.25, linewidth=0.7)
    ax2.plot(xs_s, fix_s,    color=PALETTE['fixed'], linewidth=2.2,
             linestyle='--', label=f'{window}-ep moving avg')
    ax2.axhline(fx_mean, color=PALETTE['fixed'], linestyle=':', linewidth=1.4,
                label=f'Overall mean = {fx_mean:.2f}')
    ax2.set_title('Fixed-Time Baseline (10-step NS / 10-step EW cycle)',
                  loc='left', color=PALETTE['fixed'])
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Avg Queue Length (vehicles)')
    ax2.legend(loc='upper right')

    plt.savefig(OUTPUT_DIR / 'task4_learning_curves.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("  task4_learning_curves.png saved.")


# Main

if __name__ == '__main__':

    ep = CONFIG['EPISODES']   # shorthand for print messages

    print("=" * 60)
    print("  Traffic Signal Control — Q-Learning  |  CE29208")
    print(f"  Episodes: {ep}  |  Steps/ep: {CONFIG['STEPS_PER_EP']}"
          f"  |  λ: {CONFIG['LAMBDA_ARRIVAL']}  |  seed: {CONFIG['SEED']}")
    print("=" * 60)

    print(f"\n[1/2]  Running simulation ({ep} episodes, shared arrivals) …")
    results = run_simulation(CONFIG)
    print("       Done. ✓")

    rl_avgs    = results['rl_ep_avg_queues']
    fixed_avgs = results['fixed_ep_avg_queues']
    cum_arr    = results['ep_cum_arrivals']

    avg_rl    = float(np.mean(rl_avgs[-50:]))
    avg_fixed = float(np.mean(fixed_avgs))
    pct       = (avg_fixed - avg_rl) / avg_fixed * 100

    print("\n" + "─" * 60)
    print(f"  Fixed-Time avg queue ({ep} eps)     : {avg_fixed:.2f} vehicles")
    print(f"  RL Agent   avg queue (last 50 eps) : {avg_rl:.2f} vehicles")
    print(f"  Improvement                        : {pct:.1f}%")
    print("─" * 60)

    verdict = "outperforms" if avg_rl < avg_fixed else "does not yet outperform"
    print(f"  → RL Agent {verdict} the Fixed-Time controller.")
    if avg_rl < avg_fixed:
        print("    By prioritising the most congested direction, the agent\n"
              "    keeps total queue lengths consistently shorter.")

    print("\n[2/2]  Generating plots …")
    plot_cumulative_arrivals(cum_arr)
    plot_task4_bar(avg_rl, avg_fixed)
    plot_learning_curves(rl_avgs, fixed_avgs,
                         window=CONFIG['MA_WINDOW'], episodes=ep)
    print(f"\n✔  All plots saved to: {OUTPUT_DIR}")
    print("=" * 60)
