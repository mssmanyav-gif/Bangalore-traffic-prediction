
import os
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "Bengaluru_Traffic_Condition_Dataset.xlsx")
RANDOM_STATE = 42
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PEAK_HOURS = [8, 9, 10, 17, 18, 19, 20]
TARGETS = {"average_waiting_time_min": "Waiting time",
           "congestion_score": "Congestion score",
           "traffic_volume": "Vehicle count"}

# ----------------------------------------------------------------------
# 1. Load + prepare data
# ----------------------------------------------------------------------
df = pd.read_excel(DATA_FILE, sheet_name="traffic_data")
df = df.drop(columns=["city", "time", "is_congested"]).drop_duplicates()
df["weekday_num"] = df["date"].dt.dayofweek
df["day"] = df["weekday_num"].map(dict(enumerate(DAYS)))
df["is_weekend"] = (df["weekday_num"] >= 5).astype(int)
df["is_peak"] = df["hour"].isin(PEAK_HOURS).astype(int)

LOW_T, HIGH_T = df["congestion_score"].quantile([1 / 3, 2 / 3])


def to_level(score):
    score = np.asarray(score, dtype=float)
    return np.where(score < LOW_T, "Low", np.where(score < HIGH_T, "Medium", "High"))


df["level"] = to_level(df["congestion_score"])
hotspots = (df[["hotspot_id", "hotspot_name"]].drop_duplicates()
            .sort_values("hotspot_id").reset_index(drop=True))
HOURS = sorted(df["hour"].unique().tolist())
ID_BY_NAME = dict(zip(hotspots["hotspot_name"], hotspots["hotspot_id"]))

FEATURE_BASE = ["hotspot_id", "hour", "weekday_num", "is_weekend", "is_peak"]
X = pd.get_dummies(df[FEATURE_BASE], columns=["hotspot_id"], dtype=int)
FEATURE_COLS = X.columns.tolist()


def featurize(frame):
    return pd.get_dummies(frame[FEATURE_BASE], columns=["hotspot_id"], dtype=int).reindex(
        columns=FEATURE_COLS, fill_value=0)


# ----------------------------------------------------------------------
# 2. Train models, measure performance
# ----------------------------------------------------------------------
print("Training models ...")
idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=RANDOM_STATE,
                                  stratify=df["level"])
metrics, models, test_pred = [], {}, {}
for tgt, label in TARGETS.items():
    m = RandomForestRegressor(**RF_PARAMS).fit(X.loc[idx_tr], df.loc[idx_tr, tgt])
    p = m.predict(X.loc[idx_te])
    cv = cross_val_score(RandomForestRegressor(**RF_PARAMS), X, df[tgt], cv=5, scoring="r2")
    metrics.append({"target": label,
                    "r2": round(float(r2_score(df.loc[idx_te, tgt], p)), 3),
                    "mae": round(float(mean_absolute_error(df.loc[idx_te, tgt], p)), 2),
                    "cv_r2": round(float(cv.mean()), 3)})
    test_pred[tgt] = p
    models[tgt] = RandomForestRegressor(**RF_PARAMS).fit(X, df[tgt])   # final model, all data
level_acc = float(accuracy_score(df.loc[idx_te, "level"], to_level(test_pred["congestion_score"])))

# PCA on the four traffic measurements
PCA_COLS = ["traffic_volume", "average_queue_length", "average_waiting_time_min",
            "average_speed_kmh"]
pca = PCA().fit(StandardScaler().fit_transform(df[PCA_COLS]))
pca_info = {"explained": [round(float(v), 3) for v in pca.explained_variance_ratio_],
            "components": PCA_COLS}

# ----------------------------------------------------------------------
# 3. Forecast grid: every hotspot x day x hour
# ----------------------------------------------------------------------
v_min, v_max = df["traffic_volume"].min(), df["traffic_volume"].max()
c_min, c_max = df["congestion_score"].min(), df["congestion_score"].max()


def predict_frame(frame):
    """frame needs hotspot_id, weekday_num, hour. Returns predictions + level + efficiency."""
    frame = frame.copy()
    frame["is_weekend"] = (frame["weekday_num"] >= 5).astype(int)
    frame["is_peak"] = frame["hour"].isin(PEAK_HOURS).astype(int)
    Xf = featurize(frame)
    frame["pred_wait"] = models["average_waiting_time_min"].predict(Xf)
    frame["pred_score"] = models["congestion_score"].predict(Xf)
    frame["pred_volume"] = models["traffic_volume"].predict(Xf)
    frame["pred_level"] = to_level(frame["pred_score"])
    frame["efficiency"] = (((frame["pred_volume"] - v_min) / (v_max - v_min))
                           * (1 - (frame["pred_score"] - c_min) / (c_max - c_min)))
    return frame


grid = pd.MultiIndex.from_product([hotspots["hotspot_id"], range(7), HOURS],
                                  names=["hotspot_id", "weekday_num", "hour"]).to_frame(index=False)
grid = predict_frame(grid).merge(hotspots, on="hotspot_id")
grid["day"] = grid["weekday_num"].map(dict(enumerate(DAYS)))
EFF_T = float(grid["efficiency"].quantile(0.75))
grid["efficient"] = (grid["efficiency"] >= EFF_T) & (grid["pred_level"] != "High")
print("Ready.")

# ----------------------------------------------------------------------
# 4. API
# ----------------------------------------------------------------------
app = Flask(__name__, static_folder=os.path.join(HERE, "static"))


def f(x, nd=1):
    return round(float(x), nd)


def parse_hour(value):
    """Return an int hour, or None when no hour filter is given."""
    if value in (None, "", "all"):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def select(frame, hotspot, day):
    if hotspot and hotspot != "all":
        frame = frame[frame["hotspot_name"] == hotspot]
    if day and day != "all":
        frame = frame[frame["day"] == day]
    return frame


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def meta():
    return jsonify({
        "hotspots": hotspots["hotspot_name"].tolist(), "days": DAYS, "hours": HOURS,
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "thresholds": {"low_below": f(LOW_T), "high_from": f(HIGH_T)},
    })


@app.route("/api/summary")
def summary():
    d = select(df, request.args.get("hotspot"), request.args.get("day"))
    hour = parse_hour(request.args.get("hour"))
    if hour is not None:
        d = d[d["hour"] == hour]
    counts = d["level"].value_counts()
    return jsonify({
        "records": int(len(d)),
        "avg_speed": f(d["average_speed_kmh"].mean(), 2),
        "avg_wait": f(d["average_waiting_time_min"].mean(), 2),
        "avg_score": f(d["congestion_score"].mean(), 2),
        "levels": {k: int(counts.get(k, 0)) for k in ["Low", "Medium", "High"]},
    })


@app.route("/api/hourly")
def hourly():
    hs, day = request.args.get("hotspot"), request.args.get("day")
    g = select(grid, hs, day).groupby("hour").agg(
        pred_volume=("pred_volume", "mean"), pred_score=("pred_score", "mean"),
        pred_wait=("pred_wait", "mean"), efficiency=("efficiency", "mean"),
        share_efficient=("efficient", "mean"))
    a = select(df, hs, day).groupby("hour").agg(
        actual_volume=("traffic_volume", "mean"), actual_score=("congestion_score", "mean"),
        actual_wait=("average_waiting_time_min", "mean"))
    out = g.join(a).reset_index()
    out["level"] = to_level(out["pred_score"])
    # efficient hours = the 3 hours with the best efficiency index that are not High congestion
    top3 = out[out["level"] != "High"].nlargest(3, "efficiency")["hour"].tolist()
    out["efficient"] = out["hour"].isin(top3)
    return jsonify([{
        "hour": int(r.hour), "pred_volume": f(r.pred_volume, 0), "actual_volume": f(r.actual_volume, 0),
        "pred_score": f(r.pred_score), "actual_score": f(r.actual_score),
        "pred_wait": f(r.pred_wait, 2), "actual_wait": f(r.actual_wait, 2),
        "level": r.level, "efficient": bool(r.efficient),
    } for r in out.itertuples()])


@app.route("/api/predict")
def predict():
    hs = request.args.get("hotspot", "")
    day = request.args.get("day", "")
    try:
        hour = int(request.args.get("hour", ""))
    except ValueError:
        return jsonify({"error": "hour must be a number"}), 400
    if hs not in ID_BY_NAME or day not in DAYS or hour not in HOURS:
        return jsonify({"error": f"Use a valid hotspot, day and hour ({HOURS[0]}-{HOURS[-1]})."}), 400
    row = predict_frame(pd.DataFrame([{"hotspot_id": ID_BY_NAME[hs],
                                       "weekday_num": DAYS.index(day), "hour": hour}])).iloc[0]
    return jsonify({
        "hotspot": hs, "day": day, "hour": hour,
        "waiting_time_min": f(row.pred_wait, 1), "vehicle_count": int(round(row.pred_volume)),
        "congestion_score": f(row.pred_score), "level": row.pred_level,
        "efficient": bool(row.efficiency >= EFF_T and row.pred_level != "High"),
    })


@app.route("/api/best-times")
def best_times():
    g = select(grid, request.args.get("hotspot"), request.args.get("day"))
    h = g.groupby("hour").agg(score=("pred_score", "mean"), eff=("efficiency", "mean"))
    lvl = to_level(h["score"])
    return jsonify({
        "best_hours": sorted(h["score"].nsmallest(3).index.tolist()),
        "worst_hour": int(h["score"].idxmax()),
        "low_hours": h.index[lvl == "Low"].tolist(),
        "efficient_hours": sorted(h[lvl != "High"]["eff"].nlargest(3).index.tolist()),
    })


COORDS = df.groupby("hotspot_name")[["latitude", "longitude"]].first()


@app.route("/api/hotspot-ranking")
def ranking():
    g = select(grid, "all", request.args.get("day"))
    hour = parse_hour(request.args.get("hour"))
    if hour is not None:
        g = g[g["hour"] == hour]
    r = (g.groupby("hotspot_name")
         .agg(score=("pred_score", "mean"), wait=("pred_wait", "mean"),
              volume=("pred_volume", "mean")).sort_values("score", ascending=False))
    return jsonify([{"hotspot": n, "score": f(x.score), "wait": f(x.wait, 2),
                     "volume": f(x.volume, 0), "level": str(to_level(x.score)),
                     "lat": f(COORDS.loc[n, "latitude"], 5), "lon": f(COORDS.loc[n, "longitude"], 5)}
                    for n, x in r.iterrows()])


@app.route("/api/heatmap")
def heatmap():
    g = select(grid, request.args.get("hotspot"), "all")
    pv = g.pivot_table(index="day", columns="hour", values="pred_score", aggfunc="mean").reindex(DAYS)
    return jsonify({"days": DAYS, "hours": HOURS,
                    "values": [[f(v) for v in row] for row in pv.values.tolist()]})


@app.route("/api/metrics")
def get_metrics():
    return jsonify({"models": metrics, "level_accuracy": round(level_acc, 3), "pca": pca_info,
                    "features": FEATURE_BASE})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
