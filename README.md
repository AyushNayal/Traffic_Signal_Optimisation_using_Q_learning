# Traffic Signal Control using Q-Learning

A Reinforcement Learning agent trained to dynamically control traffic signals at a 4-leg intersection, achieving a **69% reduction in average queue length** compared to a fixed-time baseline controller.

> Assignment for **CE29208: AI/ML Applications in Civil Engineering**  
> Indian Institute of Technology, Kharagpur

---

## Results

| Controller | Avg. Queue Length | Efficiency Gain |
|---|---|---|
| Fixed-Time Baseline (10s NS / 10s EW) | 33.79 vehicles | — |
| Q-Learning Agent (last 50 episodes) | 10.47 vehicles | **69.0%** |

**Learning Curve — RL Agent vs Fixed-Time Baseline (500 Episodes)**

![Learning Curves](assets/task4_learning_curves.png)

**Final Performance Comparison**

![Bar Comparison](assets/task4_bar_comparison.png)

**Cumulative Vehicle Arrivals per Leg**

![Vehicle Arrivals](assets/task1_cumulative_arrivals.png)

---

## Problem Setup

The intersection is modelled as a **4-leg junction** (North, South, East, West). At each time step, the agent observes the current queue levels and decides which pair of legs gets the green signal.

### State Space
Queue lengths on each of the 4 legs are discretised into 3 levels, giving **3⁴ = 81 possible states**:

| Level | Label | Queue Size |
|---|---|---|
| 0 | Low | 0 – 4 vehicles |
| 1 | Medium | 5 – 9 vehicles |
| 2 | High | ≥ 10 vehicles |

### Action Space
Two discrete actions:
- `0` → North-South green
- `1` → East-West green

### Reward Function
The reward at each step is the **negative total queue length** across all legs:

```
R = −(q_N + q_S + q_E + q_W)
```

This directly incentivises the agent to keep queues short.

---

## Methodology

### Q-Learning (Bellman Update)

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

| Hyperparameter | Value |
|---|---|
| Learning rate α | 0.1 |
| Discount factor γ | 0.9 |
| Episodes | 500 |
| Steps per episode | 100 |
| Poisson arrival rate λ | 2.0 vehicles/leg/step |
| Depletion rate | 5 vehicles/step (green legs) |

### Exploration Strategy — Linear ε-Decay

Rather than a fixed ε = 0.1, this implementation uses **linear decay from ε = 1.0 → 0.01** over 500 episodes. This ensures:

- **Early episodes:** near-total random exploration fills the Q-table across all 81 states.
- **Later episodes:** the agent exploits its learned policy, and performance metrics reflect genuine intelligence rather than forced randomness.

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/traffic-signal-rl.git
cd traffic-signal-rl
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the simulation**
```bash
python main.py
```

This will train the Q-Learning agent for 500 episodes, print the performance summary to the console, and save the three plots to the `assets/` folder.

---

## Project Structure

```
traffic-signal-rl/
├── main.py               # Full simulation: environment, agent, training loop, plots
├── requirements.txt      # Python dependencies
├── README.md
├── assets/               # Generated output plots (committed for preview)
│   ├── task1_cumulative_arrivals.png
│   ├── task4_learning_curves.png
│   └── task4_bar_comparison.png
└── report/
    └── 24CE10040_Transportation_Engineering_Task_2.pdf
```

---

## Key Design Decisions

**Why pre-generate arrivals?**  
Both the RL agent and the fixed-time baseline use the same Poisson-sampled arrival sequences (seeded at 42). This guarantees a fair comparison — any performance difference is purely due to the control policy, not luck in traffic patterns.

**Why is the depletion rate (5) higher than the arrival rate (λ=2)?**  
With 4 legs and λ=2, the expected total arrival per step is ~8 vehicles. The green signal clears 5 vehicles from each of 2 legs (10 total), so the system can theoretically drain faster than it fills. This gives the agent the mathematical ability to clear backlogs, making learning meaningful.

**Why a Q-table and not a neural network?**  
With only 81 states and 2 actions, a tabular Q-table is exact, interpretable, and converges reliably. Deep RL would be overkill here and would obscure the core RL concepts the assignment targets.

---

## Dependencies

- `numpy` — array operations, Poisson RNG, Q-table
- `matplotlib` — all visualisations

See `requirements.txt` for pinned versions.
