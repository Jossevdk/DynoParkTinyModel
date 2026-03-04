# DynoPark Tiny Model

**Dynamic Parking Price Optimization Simulator**

Simulates one year of citywide parking operations and optimizes dynamic pricing for two facilities (Centre and Border garages) across three elasticity scenarios. Generates standalone HTML dashboards comparing baseline (fixed pricing) vs optimized (dynamic pricing) performance.

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python run_all.py
```

## Outputs

| File | Description |
|------|-------------|
| `data/static_baseline.csv` | Hourly data for baseline (fixed pricing) |
| `data/dynamic_optimized_low.csv` | Optimized hourly data — low elasticity |
| `data/dynamic_optimized_medium.csv` | Optimized hourly data — medium elasticity |
| `data/dynamic_optimized_high.csv` | Optimized hourly data — high elasticity |
| `data/summary_low.json` | KPI summary — low elasticity |
| `data/summary_medium.json` | KPI summary — medium elasticity |
| `data/summary_high.json` | KPI summary — high elasticity |
| `dashboards/dashboard_low.html` | Interactive dashboard — low elasticity |
| `dashboards/dashboard_medium.html` | Interactive dashboard — medium elasticity |
| `dashboards/dashboard_high.html` | Interactive dashboard — high elasticity |

Open any `dashboard_*.html` directly in a browser (no server required).

## Project Structure

```
DynoParkTinyModel/
├── run_all.py             # Entry point — runs all scenarios
├── config.json            # All model parameters
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── parking/               # Core library
│   ├── __init__.py
│   ├── demand.py          # Arrival & duration generation
│   ├── choice.py          # Flow matrix & car routing
│   ├── sim.py             # Hourly simulation engine
│   ├── pricing.py         # State multipliers & revenue
│   ├── optimize.py        # Greedy price controller
│   ├── metrics.py         # Weekly aggregates & KPIs
│   └── io.py              # CSV/JSON export & HTML dashboards
├── data/                  # Generated data files
└── dashboards/            # Generated HTML dashboards
```

## Model Assumptions

### Facilities
| Facility | Capacity | Pricing |
|----------|----------|---------|
| Centre garage | 500 | Dynamic (4 states) |
| Border garage | 1000 | Dynamic (4 states) |
| Competitor garage | 500 | Fixed |
| Street parking | 500 | Fixed |

### Baseline Prices (€/hour)
| Facility | Short (<4h) | Long (≥4h) |
|----------|-------------|------------|
| Centre | 2.00 | 2.25 |
| Border | 1.50 | 1.75 |
| Competitor | 2.00 | 2.25 |
| Street | 2.50 | 2.50 |

### Dynamic Pricing States
- **low** = 0.90 × mid rate
- **mid** = 1.00 × mid rate (baseline)
- **peak** = 1.10 × mid rate
- **event** = 1.30 × mid rate (only during event periods)

### Demand Model
- Poisson arrivals with 24-hour weekly patterns (weekday/weekend)
- Event multiplier of 1.6× during event periods
- Multiplicative Gaussian noise (σ=0.10)
- Parking duration sampled from categorical: {1h: 25%, 2h: 30%, 3h: 20%, 4h: 12%, 6h: 8%, 8h: 5%}

### Events
| Event | Start Date | Duration |
|-------|-----------|----------|
| Event A | 2025-04-14 | 3 days |
| Event B | 2025-07-07 | 5 days |
| Event C | 2025-10-06 | 10 days |

### Choice Model
Cars choose facilities based on a 16×4 flow matrix conditioned on the (Centre state, Border state) pair. Different matrices for low/medium/high elasticity scenarios represent varying driver sensitivity to price changes.

When a facility is full, its probability is set to 0 and remaining probabilities are renormalized. If all facilities are full, the car is counted as a turnaway.

### Optimization
Greedy hourly controller choosing the best (Centre state, Border state) pair to maximize:
- **Objective**: J_t = −w_c·Occ_Centre + w_r·Occ_Border − w_s·Occ_Street  (w_c=1, w_r=1, w_s=2)
- Subject to: total optimized revenue ≥ 95% of baseline revenue

### Limitations
- No inter-hour price smoothing (prices can jump between states every hour)
- Choice model uses fixed flow matrices rather than continuous elasticity functions
- Street parking is aggregated as one facility (20 locations, 500 total spaces)
- No spatial modeling (travel time/distance to facilities not considered)
- Greedy optimization without full rollout (trades optimality for speed)
- Same demand realization for baseline and optimized (correct for comparison, but doesn't capture induced demand)

## Configuration

All parameters are in `config.json`. Key configurable items:
- `random_seed`: for reproducibility
- `facilities`: capacities and dynamic/fixed flags
- `baseline_prices`: per-facility rates
- `events`: dates and durations
- `demand`: lambda patterns, noise, duration distribution
- `flow_matrices`: elasticity-specific route choice probabilities
- `optimization`: horizon, weights, targets, revenue floor
