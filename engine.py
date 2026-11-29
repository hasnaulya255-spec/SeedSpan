"""Engine forecast hibrida: ETS (Holt-Winters damped) + XGBoost pada residual (iklim, harga, musim tanam)."""
import os, warnings, numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BASE = ["hujan", "suhu", "lembap", "harga", "mt1", "mt2", "mt3"]

def load():
    r = lambda n, **k: pd.read_csv(f"{D}/{n}.csv", **k)
    return (pd.read_parquet(f"{D}/demand_retail.parquet"), r("retail_meta", dtype=str),
            r("iklim_kecamatan", parse_dates=["bulan"], dtype={"kode_kec": str, "kode_kab": str}),
            r("harga_komoditas", parse_dates=["bulan"]), r("musim_tanam", parse_dates=["bulan", "onset"], dtype={"kode_kab": str}),
            r("varietas"))

def _feat(df):
    o, m = df[BASE].copy(), df.index.month
    o["msin"], o["mcos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
    return o

def exog(cl, pr, ms, kabs, kecs, kom, hist_dates, H):
    c = cl[cl.kode_kec.isin(kecs)].groupby("bulan")[["hujan", "suhu", "lembap"]].mean()
    m = ms[ms.kode_kab.isin(kabs)].copy()
    for i in (1, 2, 3): m[f"mt{i}"] = (m.mt == i).astype(float)
    a = c.join(m.groupby("bulan")[["mt1", "mt2", "mt3"]].mean()).join(pr[pr.komoditas == kom].set_index("bulan")["harga"])
    clim = a.groupby(a.index.month).mean()
    ratio = a["harga"].iloc[-12:].mean()/a["harga"].mean()          # ASUMSI: level harga 12 bln terakhir bertahan
    fut = pd.date_range(hist_dates[-1]+pd.offsets.MonthBegin(1), periods=H, freq="MS")
    f = clim.loc[fut.month, BASE].copy(); f.index = fut; f["harga"] *= ratio   # ASUMSI: iklim & MT = klimatologi 10 th
    return _feat(a.loc[hist_dates]), _feat(f), fut

def _ets(y, H):
    try:
        m = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
                                 initialization_method="estimated").fit()
        return np.asarray(m.fittedvalues), np.asarray(m.forecast(H))
    except Exception:
        return np.r_[y[:12], y[:-12]], np.resize(y[-12:], H)

def _hybrid(y, Xh, Xf, H):
    fit, fc = _ets(y, H)
    xg = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=.05, subsample=.8, random_state=0, verbosity=0)
    xg.fit(Xh, y-fit)
    return fc, np.clip(fc+xg.predict(Xf), 0, None)

def wape(a, f): return float(np.abs(a-f).sum()/max(a.sum(), 1e-9))

def backtest(y, X, origins=(72, 84, 96, 108), H=12):
    A, N, E, Hy = [], [], [], []
    for o in origins:
        Xtr = X.iloc[:o]; te = X.index[o:o+H]
        Xf = Xtr.groupby(Xtr.index.month).mean().loc[te.month]; Xf.index = te   # tanpa kebocoran data
        e, h = _hybrid(y[:o], Xtr, Xf, H)
        A.append(y[o:o+H]); N.append(y[o-12:o-12+H]); E.append(np.clip(e, 0, None)); Hy.append(h)
    A, N, E, Hy = map(np.concatenate, (A, N, E, Hy))
    return dict(wape_naive=wape(A, N), wape_ets=wape(A, E), wape_hybrid=wape(A, Hy)), np.clip(A/np.maximum(Hy, 1)-1, -.9, 3)

def forecast_node(agg, cl, pr, ms, var, kabs, kecs, H=24):
    dates = pd.DatetimeIndex(sorted(agg.bulan.unique())); out = {}
    kom = dict(zip(var.varietas, var.komoditas))
    for v, g in agg.groupby("varietas", observed=True):
        y = g.set_index("bulan").qty_kg.reindex(dates).fillna(0).values.astype(float)
        Xh, Xf, fut = exog(cl, pr, ms, kabs, kecs, kom[v], dates, H)
        met, errs = backtest(y, Xh); _, fc = _hybrid(y, Xh, Xf, H)
        out[v] = dict(komoditas=kom[v], hist=pd.Series(y, index=dates), fc=pd.Series(fc, index=fut), met=met, errs=errs)
    return out
