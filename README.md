# Bengaluru Traffic Congestion and Mitigation

A machine learning project that predicts traffic congestion at 20 Bengaluru hotspots, shows the results on an interactive dashboard, and tests signal-control ideas in the SUMO traffic simulator.

## What it does

- **Cleans and audits** the traffic dataset, with a before-and-after quality report.
- **Predicts** waiting time, congestion score and vehicle count for any hotspot, day and hour.
- **Classifies** congestion as **Low, Medium or High**.
- **Finds** the best times to travel and the hours when the road is used efficiently.
- **Simulates** fixed and adaptive traffic signals in SUMO through TraCI.
- **Generates a PDF report** from the dashboard with one click.

## Models used

| Model | Purpose |
|---|---|
| **Random Forest Regression** | Predicts waiting time, congestion score and vehicle count from hotspot, hour and weekday |
| **PCA** | Combines vehicles, queue, waiting time and speed into a single congestion index (first component explains 82% of the variance) |
| **Feature selection** (VIF, mutual information, Random Forest importance, RFE, L1) | Chooses the most useful inputs |

## Results

| Target | Test R² | CV R² | MAE |
|---|---|---|---|
| Waiting time | 0.60 | 0.42 | 0.37 min |
| Congestion score | 0.62 | 0.37 | 4.28 |
| Vehicle count | 0.91 | 0.66 | 48 vehicles |

Congestion level accuracy (Low / Medium / High): **66%**.

Cross-validated R² is the more cautious figure, because the data covers only one week.

**SUMO simulation** (Silk Board, Monday 9 AM, demo grid network):

| Strategy | Avg waiting time | Travel time |
|---|---|---|
| Fixed-time (baseline) | 31.3 s | 113.3 s |
| Adaptive (queue-based) | 8.3 s | 89.9 s |
| Forecast-guided + adaptive | 7.9 s | 89.7 s |

## Dataset

`Bengaluru_Traffic_Condition_Dataset.xlsx`: 2,100 hourly readings from 20 hotspots, 17 to 23 August 2026. It includes traffic volume, queue length, waiting time, speed and a congestion score.

## Project structure

```
traffic_dashboard/
├── app.py                  # Flask backend: trains models, serves the API
├── data_cleaning.py        # Data audit and cleaning
├── report_pdf.py           # PDF report builder
├── requirements.txt
├── Bengaluru_Traffic_Condition_Dataset.xlsx
├── static/
│   └── index.html          # Interactive dashboard
└── sumo/
    ├── build_network.py    # Builds the demo road network
    ├── run_simulation.py   # SUMO + TraCI experiments
    ├── grid.net.xml
    └── sumo_results.json   # Latest simulation results
```

## How to run

You need Python 3.10 or newer. On Ubuntu, `python3-venv` must be installed.

```bash
cd traffic_dashboard
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 app.py
```

Wait for **Ready.** in the terminal, then open **http://127.0.0.1:5000**.

### Run the simulation

In a second terminal, with the same virtual environment active:

```bash
cd traffic_dashboard/sumo
python3 build_network.py      # only needed once
python3 run_simulation.py
```

Refresh the dashboard to see the **Traffic simulation** card. Other options:

```bash
python3 run_simulation.py --hotspot "Hebbal Flyover" --day Friday --hour 19
python3 run_simulation.py --gui        # watch the cars in sumo-gui
```

### Download the PDF report

Click **Download PDF report** on the dashboard. The report follows your current filters (hotspot, day, hour).

### Check the data cleaning

```bash
python3 data_cleaning.py
```

This prints the before-and-after quality report and saves the cleaned data.

## Dashboard features

- Filter by hotspot, day and hour. Everything on the page updates.
- Click chart bars, map dots, heatmap cells and table rows to explore.
- Predict traffic for any hotspot, day and hour.
- See low-traffic hours and efficient road-use hours.
- View model performance, the data cleaning proof and the simulation results.

## Limitations

- The data covers **one week** with one reading per hotspot per hour, so cross-validated scores are lower than test scores.
- Forecasts use hotspot, hour and weekday only. They are estimates, not live traffic.
- The SUMO network is a **demo 3×3 grid**, not a real Bengaluru junction. The baseline is SUMO's default signal plan, so the improvement overstates the gain over a well-tuned real junction.

## Future work

- Replace the demo grid with a real junction from OpenStreetMap.
- Calibrate the simulation against measured speeds and waiting times.
- Compare against an optimised fixed-time signal plan.
- Add live traffic data.
