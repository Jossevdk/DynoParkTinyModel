import json
import pandas as pd
with open('metrics.txt', 'w') as out:
    df = pd.read_csv('data/static_baseline.csv')
    out.write(f'Total entering cars: {df["entries"].sum():,}\n')
    for s in ['low', 'medium', 'high']:
        with open(f'data/summary_{s}.json') as f:
            d = json.load(f)
            out.write(f'\n--- {s.upper()} ---\n')
            for fac in ['Centre', 'Border', 'Competitor', 'Street']:
                b = d['facility_kpis'][fac]['baseline_avg_occupancy_rate']*100
                o = d['facility_kpis'][fac]['optimized_avg_occupancy_rate']*100
                out.write(f'{fac:>10}: Base {b:.1f}% -> Opt {o:.1f}%\n')
