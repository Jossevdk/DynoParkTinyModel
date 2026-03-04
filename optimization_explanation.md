# DynoPark Optimization Logic

The DynoPark engine calculates dynamic pricing for parking facilities by maximizing a **Score Function** on an hourly basis. It uses a **Greedy Hourly Controller** approach, meaning it looks at the current demand, existing occupancy, and time of day, and then evaluates every possible price state combination (e.g., Centre on `low`, Border on `peak`) to pick the combination that generates the highest immediate score.

---

## 1. The Core Objective (`J_t`)
The primary goal of the simulator is to shift parking traffic out of the city center and off the streets, and redirect it into the Border garages. 

This goal is represented by the weighted objective formula:
```math
J_{obj} = (-w_{c} \times \text{Occ}_{Centre}) + (w_{r} \times \text{Occ}_{Border}) - (w_{s} \times \text{Occ}_{Street})
```
- **$w_c$ (Centre Weight)**: Negative multiplier. Every car parking in the Centre reduces the score.
- **$w_r$ (Border Weight)**: Positive multiplier. Every car parking at the Border increases the score.
- **$w_s$ (Street Weight)**: Negative multiplier. Every car parking on the Street heavily penalizes the score.

By iterating through price states (e.g., raising Centre prices to `peak` and dropping Border to `low`), the algorithm evaluates how user choice probabilities shift. The price states that result in the most optimal physical separation of cars maximizes $J_{obj}$.

---

## 2. Occupancy Target Penalty
While $J_{obj}$ pushes as many cars to the border as possible, we don't necessarily want 100% capacity at the border and 0% at the center. The config defines ideal "regime targets" for different times of day (e.g., 60% for Centre during Low traffic, 85% during High traffic).

The algorithm calculates an **absolute distance penalty**:
```math
\text{Penalty}_{target} = -0.5 \times | \text{ActualRate} - \text{TargetRate} |
```
This softly guides the algorithm to keep facilities near their target structural occupancies, rather than purely emptying the center at all costs.

---

## 3. Revenue Maximization
To ensure the municipality doesn't lose immense amounts of money by completely lowering prices or emptying garages, the algorithm natively factors in expected revenue:
```math
\text{Score}_{rev} = \alpha \times \text{EstimatedRevenue}
```
A small weighting multiplier ($\alpha$) is applied to the raw Euro revenue earned in that hour, gently nudging the algorithm to pick higher-yielding price states when occupancy targets are tied or stable.

---

## 4. Revenue Safeguard (The Floor)
The city sets a strict `revenue_floor_pct` (e.g., 95% of the baseline fixed-price revenue). The algorithm tracks how much money it has made cumulatively compared to how far through the year it is:
```math
\text{RevenueGap} = \text{TargetCumulativeRevenue} - \text{ActualEarnedRevenue}
```
If the algorithm falls behind its target pace (`RevenueGap > 0`), the **Revenue Maximization Override** triggers:
```math
\text{DynamicAlpha} = \alpha \times 10,000
```
This forces a massive positive magnification of the revenue score $\text{Score}_{rev}$. Essentially, if the algorithm is legally losing too much money compared to the fixed-price baseline, it temporarily abandons the occupancy routing goal ($J_{obj}$) and brute-force selects whichever price state combinations instantaneously generate the highest immediate cash yield, until the system returns above the acceptable floor.

---

## The Master Score Function
For every hour $h$, the algorithm estimates the outcome of all allowed combinations of `(CentreState, BorderState)`. It calculates the four sub-scores, sums them up:
```math
\text{Total Score} = J_{obj} + \text{Penalty}_{target} + \text{Score}_{rev} + \text{Safeguard}
```
Whichever pair of prices produces the absolute highest `Total Score` is locked in as the dynamic price for that hour.

---

## 5. Algorithmic Optimization Strategy
The model currently uses an **Exhaustive Greedy Search** (or State-Space Enumeration) to maximize the score at each timestep. Here is the step-by-step algorithmic flow:

1. **State Space Definition**: For any given hour, both the Centre and Border facilities have a finite set of allowed dynamic price states (`low`, `mid`, `peak`, and sometimes `event`). If it's a normal hour, there are 3 states each ($3 \times 3 = 9$ possible price pairs).
2. **Predictive Projection**: For each of the possible pairs (e.g., `(Centre=peak, Border=low)`), the algorithm uses the active `Flow Matrix` probability values for that specific scenario to mathematically project exactly how the $N$ incoming vehicles parsing the city this hour will distribute themselves among the 4 facilities.
3. **Simulated Scoring**: It temporarily simulates what the new occupancy levels, generated revenue, and structural penalties would be if that exact traffic flow occurred over the next hour.
4. **Greedy Selection**: It calculates the final **Total Score** for all 9 (or 16) possible futures. It explicitly picks the highest scoring combination, commits it to the actual simulation sequence, processes the cars structurally, and loops to the next hour.

Because the state-space per hour is so small, exhaustive enumeration is exceptionally fast and guarantees the mathematical optimum of the chosen Score Function *for the immediate upcoming hour* (without requiring costly deep multi-hour receding horizon rollout simulations).
