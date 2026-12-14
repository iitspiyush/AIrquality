from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "OZONE", "NH3"]
TARGET = "PM2.5"
RANDOM_STATE = 42


def station_matrix(readings: pd.DataFrame) -> pd.DataFrame:
    wide = readings.pivot_table(index=["station", "state", "city", "latitude", "longitude"],
                                columns="pollutant_id", values="pollutant_avg")
    wide = wide.reindex(columns=POLLUTANTS)
    wide.columns.name = None
    return wide.reset_index()


def pm25_estimation(wide: pd.DataFrame) -> dict:
    data = wide.dropna(subset=[TARGET])
    features = [p for p in POLLUTANTS if p != TARGET] + ["latitude", "longitude"]
    X, y = data[features], data[TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Baseline (always predict the mean)": DummyRegressor(strategy="mean"),
        "Linear regression": make_pipeline(SimpleImputer(strategy="median"),
                                           StandardScaler(), LinearRegression()),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                             random_state=RANDOM_STATE, n_jobs=-1)),
    }

    scores, predictions = [], {}
    for name, model in candidates.items():
        pred = cross_val_predict(model, X, y, cv=cv)
        predictions[name] = pred
        scores.append({"Model": name, "R²": r2_score(y, pred),
                       "MAE (AQI points)": mean_absolute_error(y, pred)})
    scores = pd.DataFrame(scores)

    forest = candidates["Random forest"].fit(X, y)
    importances = pd.Series(forest[-1].feature_importances_, index=features).sort_values()

    best = scores.loc[scores["R²"].idxmax(), "Model"]
    return {
        "scores": scores,
        "best_model": best,
        "actual": y.to_numpy(),
        "predicted": predictions[best],
        "stations": data["station"].to_numpy(),
        "importances": importances,
        "n_stations": len(data),
    }


def cluster_stations(wide: pd.DataFrame, k: int = 4) -> dict:
    data = wide.dropna(subset=POLLUTANTS, thresh=4).copy()
    X = SimpleImputer(strategy="median").fit_transform(data[POLLUTANTS])
    X = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    coords = pca.transform(X)

    data["cluster_id"] = km.labels_
    data["pc1"], data["pc2"] = coords[:, 0], coords[:, 1]

    profile = data.groupby("cluster_id")[POLLUTANTS].mean()
    z = (profile - profile.mean()) / profile.std(ddof=0).replace(0, np.nan)
    names = {}
    for cid, row in z.iterrows():
        overall = profile.loc[cid].mean()
        if overall == profile.mean(axis=1).min():
            label = "Lower pollution"
        else:
            top = row.sort_values(ascending=False)
            standouts = [p for p, v in top.items() if v > 0.5][:2] or [top.index[0]]
            label = "High " + " & ".join(standouts)
        names[cid] = f"{label} ({(data['cluster_id'] == cid).sum()} stations)"
    data["cluster"] = data["cluster_id"].map(names)
    profile.index = profile.index.map(names)

    return {
        "stations": data,
        "profile": profile.round(1),
        "explained_variance": pca.explained_variance_ratio_.sum(),
    }
