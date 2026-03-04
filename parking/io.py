"""
I/O utilities: export data to CSV/JSON and generate dashboard HTML files.
"""

import json
import os
import pandas as pd


def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def export_csv(df: pd.DataFrame, filepath: str):
    """Export DataFrame to CSV."""
    ensure_dir(os.path.dirname(filepath))
    df.to_csv(filepath, index=False)
    print(f"  Exported: {filepath} ({len(df)} rows)")


def export_json(data: dict, filepath: str):
    """Export dict to JSON."""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Exported: {filepath}")


def prepare_dashboard_data(baseline_df: pd.DataFrame, optimized_df: pd.DataFrame,
                            summary: dict, config: dict) -> dict:
    """Prepare data for the dashboard as a JSON-serializable dict."""
    from .metrics import (
        compute_weekly_facility, compute_weekly_citywide,
        compute_daily_facility, compute_daily_citywide
    )
    
    baseline_weekly_fac = compute_weekly_facility(baseline_df)
    optimized_weekly_fac = compute_weekly_facility(optimized_df)
    baseline_weekly_city = compute_weekly_citywide(baseline_df)
    optimized_weekly_city = compute_weekly_citywide(optimized_df)
    
    baseline_daily_fac = compute_daily_facility(baseline_df)
    optimized_daily_fac = compute_daily_facility(optimized_df)
    baseline_daily_city = compute_daily_citywide(baseline_df)
    optimized_daily_city = compute_daily_citywide(optimized_df)
    
    # Hourly prices for drill-down
    df_opt = optimized_df[["timestamp", "facility", "nominal_price"]].copy()
    df_opt = df_opt.rename(columns={"nominal_price": "opt_price"})
    df_base = baseline_df[["timestamp", "facility", "nominal_price"]].copy()
    df_base = df_base.rename(columns={"nominal_price": "base_price"})
    
    hourly = pd.merge(df_base, df_opt, on=["timestamp", "facility"])
    hourly["date"] = hourly["timestamp"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["timestamp"].dt.hour
    hourly_prices = hourly[["date", "hour", "facility", "base_price", "opt_price"]]
    
    # Hourly occupancy for drill-down
    df_base_occ = baseline_df[["timestamp", "facility", "occupancy", "capacity"]].copy()
    df_base_occ = df_base_occ.rename(columns={"occupancy": "base_occ"})
    df_opt_occ = optimized_df[["timestamp", "facility", "occupancy"]].copy()
    df_opt_occ = df_opt_occ.rename(columns={"occupancy": "opt_occ"})
    
    hourly_occ = pd.merge(df_base_occ, df_opt_occ, on=["timestamp", "facility"])
    hourly_occ["date"] = hourly_occ["timestamp"].dt.strftime("%Y-%m-%d")
    hourly_occ["hour"] = hourly_occ["timestamp"].dt.hour
    hourly_occupancy = hourly_occ[["date", "hour", "facility", "base_occ", "opt_occ", "capacity"]]
    
    # Facility capacities
    facilities = {f: config["facilities"][f]["capacity"] for f in config["facilities"]}
    
    # Convert to JSON-friendly format
    def df_to_records(df):
        return json.loads(df.to_json(orient="records", date_format="iso"))
    
    events = []
    for ev in config["events"]:
        events.append({"name": ev["name"], "start": ev["start"], "days": ev["days"]})
    
    return {
        "summary": summary,
        "events": events,
        "facilities": facilities,
        "hourly_prices": df_to_records(hourly_prices),
        "hourly_occupancy": df_to_records(hourly_occupancy),
        "baseline_weekly_facility": df_to_records(baseline_weekly_fac),
        "optimized_weekly_facility": df_to_records(optimized_weekly_fac),
        "baseline_weekly_citywide": df_to_records(baseline_weekly_city),
        "optimized_weekly_citywide": df_to_records(optimized_weekly_city),
        "baseline_daily_facility": df_to_records(baseline_daily_fac),
        "optimized_daily_facility": df_to_records(optimized_daily_fac),
        "baseline_daily_citywide": df_to_records(baseline_daily_city),
        "optimized_daily_citywide": df_to_records(optimized_daily_city),
    }


def generate_dashboard_html(dashboard_data: dict, scenario: str, output_path: str, year: int = 2025):
    """Generate a standalone HTML dashboard file with embedded data and Chart.js."""
    ensure_dir(os.path.dirname(output_path))
    
    data_json = json.dumps(dashboard_data, indent=2, default=str)
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DynoPark Dashboard — {scenario.upper()} Elasticity</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0f1117;
    --surface: #1a1d27;
    --surface2: #232736;
    --accent: #6c63ff;
    --accent2: #00d2ff;
    --green: #00e676;
    --red: #ff5252;
    --orange: #ffab40;
    --text: #e8eaf6;
    --text-dim: #9ea4b8;
    --border: #2a2e3d;
    --glass: rgba(26, 29, 39, 0.85);
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 24px;
  }}
  .header {{
    text-align: center;
    margin-bottom: 28px;
    padding: 28px 20px;
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(0,210,255,0.10));
    border-radius: 16px;
    border: 1px solid var(--border);
    backdrop-filter: blur(12px);
  }}
  .header h1 {{
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
  }}
  .header .subtitle {{ color: var(--text-dim); font-size: 0.95rem; }}
  .events-bar {{
    display: flex;
    gap: 12px;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 14px;
  }}
  .event-badge {{
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.82rem;
    color: var(--orange);
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 16px;
    margin-bottom: 28px;
  }}
  .kpi-card {{
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s, box-shadow 0.2s;
  }}
  .kpi-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(108,99,255,0.15);
  }}
  .kpi-card .label {{ font-size: 0.78rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi-card .value {{ font-size: 1.8rem; font-weight: 700; margin: 6px 0; }}
  .kpi-card .delta {{ font-size: 0.85rem; font-weight: 600; }}
  .positive {{ color: var(--green); }}
  .negative {{ color: var(--red); }}
  .neutral {{ color: var(--text-dim); }}
  .section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 24px;
  }}
  .section h2 {{
    font-size: 1.15rem;
    font-weight: 600;
    margin-bottom: 16px;
    color: var(--accent2);
  }}
  .facility-btns {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 20px;
  }}
  .facility-btn {{
    padding: 10px 22px;
    border: 1px solid var(--border);
    background: var(--surface2);
    color: var(--text);
    border-radius: 10px;
    cursor: pointer;
    font-size: 0.9rem;
    font-weight: 500;
    transition: all 0.2s;
  }}
  .facility-btn:hover {{ border-color: var(--accent); background: rgba(108,99,255,0.12); }}
  .facility-btn.active {{
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-color: transparent;
    color: #fff;
    font-weight: 600;
  }}
  .chart-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 20px;
  }}
  @media (max-width: 900px) {{ .chart-row {{ grid-template-columns: 1fr; }} }}
  .chart-box {{
    background: var(--surface2);
    border-radius: 12px;
    padding: 16px;
    border: 1px solid var(--border);
  }}
  .chart-box h3 {{ font-size: 0.88rem; color: var(--text-dim); margin-bottom: 10px; font-weight: 500; }}
  canvas {{ max-width: 100%; }}
  .toggle-bar {{
    display: flex;
    gap: 10px;
    margin-bottom: 20px;
  }}
  .toggle-btn {{
    padding: 8px 20px;
    border: 1px solid var(--border);
    background: var(--surface2);
    color: var(--text-dim);
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.85rem;
    transition: all 0.2s;
  }}
  .toggle-btn.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
</style>
</head>
<body>

<div class="header">
  <h1>🅿️ DynoPark — {scenario.upper()} Elasticity Scenario</h1>
  <div class="subtitle">Baseline (Fixed Pricing) vs Optimized (Dynamic Pricing) — 1 Year Simulation</div>
  <div class="events-bar" id="eventsBar"></div>
</div>

<div class="kpi-grid" id="kpiGrid"></div>

<div class="section">
  <h2>📊 Facility Analysis</h2>
  <div class="facility-btns" id="facilityBtns"></div>
  <div id="facilityKpiRow" class="kpi-grid" style="margin-bottom:20px;"></div>
  
  <div class="chart-row">
    <div class="chart-box">
      <h3>Weekly Occupancy Count — Baseline vs Optimized</h3>
      <canvas id="chartOcc"></canvas>
    </div>
    <div class="chart-box">
      <h3>Weekly Revenue — Baseline vs Optimized (with Δ%)</h3>
      <canvas id="chartRev"></canvas>
    </div>
  </div>

  <div class="chart-box" style="margin-bottom:20px;">
    <h3>Weekly Price Evaluation (Averages)</h3>
    <canvas id="chartPrices"></canvas>
  </div>
</div>

<div class="section">
  <h2>🕒 Hourly Occupancy Breakdown</h2>
  <div class="toggle-bar" style="align-items: center;">
    <label for="dayPicker" style="color: var(--text-dim); font-size: 0.9rem;">Select Date:</label>
    <input type="date" id="dayPicker" class="toggle-btn" onchange="updateHourlyOccupancy()" value="2025-01-01">
  </div>
  <div class="chart-box">
    <h3 id="titleHourlyOcc">Hourly Occupancy — Baseline vs Optimized</h3>
    <canvas id="chartHourlyOcc"></canvas>
  </div>
</div>

<div class="section">
  <h2>🏙️ Citywide Overview</h2>
  <div class="chart-box">
    <h3>Citywide Weekly Revenue — Baseline vs Optimized (with Δ%)</h3>
    <canvas id="chartCityRev"></canvas>
  </div>
</div>

<script>
const DATA = {data_json};

const COLORS = {{
  Centre: '#6c63ff',
  Border: '#00d2ff',
  Competitor: '#ffab40',
  Street: '#ff5252',
  baseline: 'rgba(158,164,184,0.8)',
  optimized: 'rgba(108,99,255,0.9)',
  delta_pos: 'rgba(0,230,118,0.7)',
  delta_neg: 'rgba(255,82,82,0.7)',
  price_avg: 'rgba(255,171,64,0.9)',
  capacity_line: 'rgba(255,255,255,0.35)',
  delta_line: 'rgba(0,230,118,0.9)'
}};

const FACILITIES = ['Centre', 'Border', 'Competitor', 'Street'];
let activeFacility = 'Centre';
let chartOcc, chartRev, chartPrices, chartCityRev, chartHourlyOcc;

function init() {{
  renderEvents();
  renderKPIs();
  renderFacilityBtns();
  
  // Set date picker bounds
  if (DATA.hourly_occupancy && DATA.hourly_occupancy.length > 0) {{
    const dates = [...new Set(DATA.hourly_occupancy.map(d => d.date))].sort();
    const picker = document.getElementById('dayPicker');
    picker.min = dates[0];
    picker.max = dates[dates.length - 1];
    picker.value = dates[0];
  }}

  initCharts();
  updateFacility('Centre');
  updateCityCharts();
}}

function renderEvents() {{
  const bar = document.getElementById('eventsBar');
  DATA.events.forEach(ev => {{
    const end = new Date(ev.start);
    end.setDate(end.getDate() + ev.days - 1);
    const badge = document.createElement('span');
    badge.className = 'event-badge';
    badge.textContent = `${{ev.name}}: ${{ev.start}} (${{ev.days}} days)`;
    bar.appendChild(badge);
  }});
}}

function fmt(n) {{ return n.toLocaleString('en-US', {{maximumFractionDigits:0}}); }}
function fmtPct(n) {{ return n.toFixed(1) + '%'; }}

function renderKPIs() {{
  const s = DATA.summary;
  const grid = document.getElementById('kpiGrid');
  const cards = [
    {{ label: 'Baseline Revenue', value: '€' + fmt(s.total_baseline_revenue), delta: null }},
    {{ label: 'Optimized Revenue', value: '€' + fmt(s.total_optimized_revenue),
      delta: fmtPct(s.revenue_vs_baseline_pct - 100), cls: s.revenue_vs_baseline_pct >= 100 ? 'positive' : 'negative' }},
  ];
  FACILITIES.forEach(f => {{
    const fk = s.facility_kpis[f];
    if (fk) {{
      cards.push({{ label: f + ' Avg Occ', value: fmtPct(fk.optimized_avg_occupancy_rate * 100),
        delta: fmtPct((fk.optimized_avg_occupancy_rate - fk.baseline_avg_occupancy_rate) * 100),
        cls: f === 'Border' ? (fk.optimized_avg_occupancy_rate > fk.baseline_avg_occupancy_rate ? 'positive' : 'negative')
             : (fk.optimized_avg_occupancy_rate < fk.baseline_avg_occupancy_rate ? 'positive' : 'negative')
      }});
    }}
  }});
  grid.innerHTML = cards.map(c => `
    <div class="kpi-card">
      <div class="label">${{c.label}}</div>
      <div class="value">${{c.value}}</div>
      ${{c.delta !== null ? `<div class="delta ${{c.cls || 'neutral'}}">${{c.delta}}</div>` : ''}}
    </div>
  `).join('');
}}

function renderFacilityBtns() {{
  const cont = document.getElementById('facilityBtns');
  FACILITIES.forEach(f => {{
    const btn = document.createElement('button');
    btn.className = 'facility-btn' + (f === activeFacility ? ' active' : '');
    btn.textContent = f;
    btn.onclick = () => updateFacility(f);
    cont.appendChild(btn);
  }});
}}

function getWeeks(data, facility) {{
  return data.filter(d => d.facility === facility).sort((a,b) => a.week - b.week);
}}

function initCharts() {{
  const opts = (title) => ({{
    responsive: true,
    animation: {{ duration: 400 }},
    plugins: {{
      legend: {{ labels: {{ color: '#9ea4b8', font: {{ size: 12 }} }} }},
      title: {{ display: false }},
    }},
    scales: {{
      x: {{ ticks: {{ color: '#9ea4b8', maxTicksLimit: 20 }}, grid: {{ color: 'rgba(42,46,61,0.5)' }} }},
      y: {{ ticks: {{ color: '#9ea4b8' }}, grid: {{ color: 'rgba(42,46,61,0.5)' }} }},
    }},
  }});

  // Dual-axis options for revenue charts with delta%
  const dualOpts = () => ({{
    responsive: true,
    animation: {{ duration: 400 }},
    plugins: {{
      legend: {{ labels: {{ color: '#9ea4b8', font: {{ size: 12 }} }} }},
      title: {{ display: false }},
    }},
    scales: {{
      x: {{ ticks: {{ color: '#9ea4b8', maxTicksLimit: 20 }}, grid: {{ color: 'rgba(42,46,61,0.5)' }} }},
      y: {{ type: 'linear', position: 'left', ticks: {{ color: '#9ea4b8' }}, grid: {{ color: 'rgba(42,46,61,0.5)' }}, title: {{ display: true, text: 'Revenue (€)', color: '#9ea4b8' }} }},
      y1: {{ type: 'linear', position: 'right', ticks: {{ color: COLORS.delta_line }}, grid: {{ drawOnChartArea: false }}, title: {{ display: true, text: 'Δ%', color: COLORS.delta_line }} }},
    }},
  }});

  chartOcc = new Chart(document.getElementById('chartOcc'), {{ type: 'line', data: {{ labels: [], datasets: [] }}, options: opts() }});
  chartRev = new Chart(document.getElementById('chartRev'), {{ type: 'bar', data: {{ labels: [], datasets: [] }}, options: dualOpts() }});
  chartPrices = new Chart(document.getElementById('chartPrices'), {{ type: 'line', data: {{ labels: [], datasets: [] }}, options: opts() }});
  chartHourlyOcc = new Chart(document.getElementById('chartHourlyOcc'), {{ type: 'bar', data: {{ labels: [], datasets: [] }}, options: opts() }});
  chartCityRev = new Chart(document.getElementById('chartCityRev'), {{ type: 'bar', data: {{ labels: [], datasets: [] }}, options: dualOpts() }});
}}

function updateHourlyOccupancy() {{
  const dateStr = document.getElementById('dayPicker').value;
  if (!dateStr || !DATA.hourly_occupancy) return;

  const dayData = DATA.hourly_occupancy.filter(d => d.date === dateStr && d.facility === activeFacility).sort((a,b) => a.hour - b.hour);
  
  if (dayData.length === 0) return;

  const labels = dayData.map(d => d.hour + ':00');
  const cap = dayData[0].capacity;

  chartHourlyOcc.data = {{
    labels: labels,
    datasets: [
      {{ label: 'Baseline Occupancy', data: dayData.map(d => d.base_occ), backgroundColor: COLORS.baseline, borderRadius: 2 }},
      {{ label: 'Optimized Occupancy', data: dayData.map(d => d.opt_occ), backgroundColor: COLORS[activeFacility] || COLORS.optimized, borderRadius: 2 }},
      {{ label: 'Max Capacity', data: dayData.map(() => cap), type: 'line', borderColor: COLORS.capacity_line, borderDash: [6, 4], borderWidth: 2, pointRadius: 0, fill: false }},
    ]
  }};
  document.getElementById('titleHourlyOcc').textContent = `Hourly Occupancy — ${{activeFacility}} — ${{dateStr}}`;
  chartHourlyOcc.update();
}}

function updateFacility(fac) {{
  activeFacility = fac;
  document.querySelectorAll('.facility-btn').forEach(b => {{
    b.classList.toggle('active', b.textContent === fac);
  }});

  const bw = getWeeks(DATA.baseline_weekly_facility, fac);
  const ow = getWeeks(DATA.optimized_weekly_facility, fac);
  const weeks = bw.map(d => 'W' + d.week);

  // Facility KPIs (no peak occ)
  const fk = DATA.summary.facility_kpis[fac];
  if (fk) {{
    const row = document.getElementById('facilityKpiRow');
    row.innerHTML = [
      {{ label: fac + ' Base Rev', value: '€' + fmt(fk.baseline_revenue) }},
      {{ label: fac + ' Opt Rev', value: '€' + fmt(fk.optimized_revenue),
        delta: fmtPct((fk.optimized_revenue/fk.baseline_revenue-1)*100), cls: fk.optimized_revenue >= fk.baseline_revenue ? 'positive' : 'negative' }},
      {{ label: 'Baseline Avg Occ', value: fmtPct(fk.baseline_avg_occupancy_rate*100) }},
      {{ label: 'Optimized Avg Occ', value: fmtPct(fk.optimized_avg_occupancy_rate*100),
        delta: fmtPct((fk.optimized_avg_occupancy_rate - fk.baseline_avg_occupancy_rate)*100),
        cls: fac === 'Border' ? (fk.optimized_avg_occupancy_rate > fk.baseline_avg_occupancy_rate ? 'positive' : 'negative')
             : (fk.optimized_avg_occupancy_rate < fk.baseline_avg_occupancy_rate ? 'positive' : 'negative') }},
    ].map(c => `
      <div class="kpi-card">
        <div class="label">${{c.label}}</div>
        <div class="value">${{c.value}}</div>
        ${{c.delta ? `<div class="delta ${{c.cls || 'neutral'}}">${{c.delta}}</div>` : ''}}
      </div>
    `).join('');
  }}

  // Occupancy chart — avg lines + capacity line (no peak lines)
  const cap = DATA.facilities[fac] || 500;
  chartOcc.data = {{
    labels: weeks,
    datasets: [
      {{ label: 'Baseline Avg Count', data: bw.map(d => d.avg_occupancy), borderColor: COLORS.baseline, backgroundColor: 'transparent', tension: 0.3, borderWidth: 2 }},
      {{ label: 'Optimized Avg Count', data: ow.map(d => d.avg_occupancy), borderColor: COLORS[fac] || COLORS.optimized, backgroundColor: 'transparent', tension: 0.3, borderWidth: 2 }},
      {{ label: 'Max Capacity', data: weeks.map(() => cap), borderColor: COLORS.capacity_line, borderDash: [6, 4], borderWidth: 2, pointRadius: 0, backgroundColor: 'transparent' }},
    ]
  }};
  chartOcc.update();

  // Revenue chart with delta% line on secondary axis
  const deltaRev = bw.map((d, i) => {{
    const b = d.total_revenue;
    const o = ow[i] ? ow[i].total_revenue : 0;
    return b > 0 ? ((o - b) / b) * 100 : 0;
  }});
  chartRev.data = {{
    labels: weeks,
    datasets: [
      {{ label: 'Baseline', data: bw.map(d => d.total_revenue), backgroundColor: COLORS.baseline, borderRadius: 4, yAxisID: 'y' }},
      {{ label: 'Optimized', data: ow.map(d => d.total_revenue), backgroundColor: COLORS[fac] || COLORS.optimized, borderRadius: 4, yAxisID: 'y' }},
      {{ label: 'Δ% Revenue', data: deltaRev, type: 'line', borderColor: COLORS.delta_line, backgroundColor: 'transparent', borderWidth: 2, tension: 0.3, pointRadius: 2, yAxisID: 'y1' }},
    ]
  }};
  chartRev.update();

  // Price tracking chart (Averages)
  chartPrices.data = {{
    labels: weeks,
    datasets: [
      {{ label: 'Baseline Avg Price (€)', data: bw.map(d => d.avg_price), borderColor: COLORS.baseline, backgroundColor: 'transparent', tension: 0.1, borderWidth: 2 }},
      {{ label: 'Optimized Avg Price (€)', data: ow.map(d => d.avg_price), borderColor: COLORS.price_avg, backgroundColor: 'transparent', tension: 0.1, borderWidth: 3 }},
    ]
  }};
  chartPrices.update();

  // Also update the hourly occupancy chart for the newly active facility
  updateHourlyOccupancy();
}}

function updateCityCharts() {{
  const bc = DATA.baseline_weekly_citywide.sort((a,b) => a.week - b.week);
  const oc = DATA.optimized_weekly_citywide.sort((a,b) => a.week - b.week);
  const weeks = bc.map(d => 'W' + d.week);

  const deltaRev = bc.map((d, i) => {{
    const b = d.total_revenue;
    const o = oc[i] ? oc[i].total_revenue : 0;
    return b > 0 ? ((o - b) / b) * 100 : 0;
  }});

  chartCityRev.data = {{
    labels: weeks,
    datasets: [
      {{ label: 'Baseline', data: bc.map(d => d.total_revenue), backgroundColor: COLORS.baseline, borderRadius: 4, yAxisID: 'y' }},
      {{ label: 'Optimized', data: oc.map(d => d.total_revenue), backgroundColor: COLORS.optimized, borderRadius: 4, yAxisID: 'y' }},
      {{ label: 'Δ% Revenue', data: deltaRev, type: 'line', borderColor: COLORS.delta_line, backgroundColor: 'transparent', borderWidth: 2, tension: 0.3, pointRadius: 2, yAxisID: 'y1' }},
    ]
  }};
  chartCityRev.update();
}}

document.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>"""
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Dashboard: {output_path}")
