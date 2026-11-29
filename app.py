import os, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go
import data_gen, engine
st.set_page_config(page_title="SeedSpan Jabar", layout="wide")
if not os.path.exists(f"{data_gen.D}/demand_retail.parquet"):
    with st.spinner("Membuat data dummy..."): data_gen.main()
BLN = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]

@st.cache_resource
def get_data(): return engine.load()
DEM, META, CL, PR, MS, VAR = get_data()

@st.cache_data(show_spinner="Menghitung forecast & backtest...")
def run(kab, kec, desa, H):
    m = META
    if kab != "Semua": m = m[m.kab == kab]
    if kec != "Semua": m = m[m.kec == kec]
    if desa != "Semua": m = m[m.desa == desa]
    d = DEM if len(m) == len(META) else DEM[DEM.kode_desa.isin(m.kode_desa)]
    agg = d.groupby(["varietas", "bulan"], observed=True).qty_kg.sum().reset_index()
    kabs, kecs = list(m.kode_kab.unique()), list(m.kode_kec.unique())
    return engine.forecast_node(agg, CL, PR, MS, VAR, kabs, kecs, H), agg, kabs, kecs, len(m)

# ---------- Sidebar
st.sidebar.title("SeedSpan Jawa Barat")
H = st.sidebar.select_slider("Horizon forecast (bulan)", [12, 24, 36], 24)
kab, kec, desa = "Semua", "Semua", "Semua"
kab = st.sidebar.selectbox("Kabupaten/Kota", ["Semua"]+sorted(META.kab.unique()))
if kab != "Semua":
    kec = st.sidebar.selectbox("Kecamatan", ["Semua"]+sorted(META[META.kab == kab].kec.unique()))
    if kec != "Semua":
        desa = st.sidebar.selectbox("Desa/Kelurahan", ["Semua"]+sorted(META[(META.kab == kab) & (META.kec == kec)].desa.unique()))
label = desa if desa != "Semua" else kec if kec != "Semua" else kab if kab != "Semua" else "Provinsi Jawa Barat"
res, agg, kabs, kecs, n_ret = run(kab, kec, desa, H)
st.title(f"SeedSpan — {label}")
st.caption(f"Wilayah nyata (Kepmendagri 2025); demand, iklim, harga, musim tanam = DUMMY 10 tahun. Cakupan: {n_ret} retail, {len(kecs)} kecamatan.")
t0, t1, t2, t3, t4, t5 = st.tabs(["Wilayah Sampel", "Input Demand", "Historis & Puncak", "Forecast", "Faktor Eksternal", "Rencana Produksi Pusat"])

# ---------- 0. Wilayah sampel
with t0:
    w = data_gen.wilayah()
    tot = w[w.lvl == 2].assign(kab=lambda x: x.kode.str[:5]).groupby("kab").size()
    totd = w[w.lvl == 3].assign(kab=lambda x: x.kode.str[:5]).groupby("kab").size()
    kn = dict(zip(w[w.lvl == 1].kode, w[w.lvl == 1].nama))
    s = META.groupby("kode_kab").agg(kec_sampel=("kode_kec", "nunique"), desa_sampel=("kode_desa", "count"))
    s.insert(0, "Kab/Kota", [kn[k] for k in s.index]); s["kec_total"] = tot.reindex(s.index).values; s["desa_total"] = totd.reindex(s.index).values
    s["<10 kec"] = s.kec_sampel < 10
    st.dataframe(s.reset_index(drop=True), height=420)
    st.caption("Sampel acak (seed tetap) maks 10 kecamatan/kab-kota dan 10 desa/kelurahan/kecamatan; bila kurang dari 10, semua dipakai.")

# ---------- 1. Input demand
with t1:
    st.subheader("Koreksi / input demand retail (kg per bulan)")
    c = st.columns(5)
    k_ = c[0].selectbox("Kab/Kota", sorted(META.kab.unique()), key="ik")
    e_ = c[1].selectbox("Kecamatan", sorted(META[META.kab == k_].kec.unique()), key="ie")
    sub = META[(META.kab == k_) & (META.kec == e_)]
    d_ = c[2].selectbox("Desa/Kelurahan", sorted(sub.desa.unique()), key="id")
    v_ = c[3].selectbox("Varietas", list(VAR.varietas), key="iv")
    bl = sorted(DEM.bulan.unique(), reverse=True)[:36]
    b_ = c[4].selectbox("Bulan", bl, format_func=lambda x: pd.Timestamp(x).strftime("%b %Y"))
    kd = sub[sub.desa == d_].kode_desa.iloc[0]
    m = (DEM.kode_desa == kd) & (DEM.varietas == v_) & (DEM.bulan == b_)
    q = st.number_input("Demand (kg)", min_value=0.0, value=float(DEM.loc[m, "qty_kg"].iloc[0]), step=1.0)
    if st.button("Simpan"):
        DEM.loc[m, "qty_kg"] = np.float32(q); DEM.to_parquet(f"{data_gen.D}/demand_retail.parquet", index=False)
        st.cache_data.clear(); st.success("Tersimpan."); st.rerun()

# ---------- 2. Historis & puncak
with t2:
    h = agg.assign(m=agg.bulan.dt.month).groupby(["varietas", "m"], observed=True).qty_kg.sum().div(10).unstack(); h.columns = BLN
    st.plotly_chart(px.imshow(h, aspect="auto", color_continuous_scale="YlGn", labels=dict(color="kg/bln (rata-rata 10 th)")))
    st.dataframe(pd.DataFrame({"Bulan puncak": h.idxmax(axis=1), "Demand puncak (kg)": h.max(axis=1).round(0),
                               "Rasio puncak/rata-rata": (h.max(axis=1)/h.mean(axis=1)).round(2)}))
    tr = agg.pivot(index="bulan", columns="varietas", values="qty_kg").rolling(12).sum().dropna()
    st.plotly_chart(px.line(tr, title="Tren demand (total bergulir 12 bulan, kg)"))

# ---------- 3. Forecast
with t3:
    var = st.selectbox("Varietas", list(res)); r = res[var]; errs = r["errs"]
    fc = r["fc"]; p10, p90 = fc*(1+np.quantile(errs, .1)), fc*(1+np.quantile(errs, .9))
    f = go.Figure(); f.add_scatter(x=r["hist"].index, y=r["hist"], name="Historis")
    f.add_scatter(x=fc.index, y=p90.clip(lower=0), line=dict(width=0), showlegend=False)
    f.add_scatter(x=fc.index, y=p10.clip(lower=0), fill="tonexty", line=dict(width=0), name="Rentang P10–P90")
    f.add_scatter(x=fc.index, y=fc, name="Forecast P50"); f.update_layout(yaxis_title="kg/bulan", height=420)
    st.plotly_chart(f)
    mt = r["met"]; c = st.columns(3)
    c[0].metric("WAPE Seasonal Naive", f"{mt['wape_naive']:.1%}"); c[1].metric("WAPE ETS", f"{mt['wape_ets']:.1%}")
    c[2].metric("WAPE Hybrid ETS+XGB", f"{mt['wape_hybrid']:.1%}")
    st.caption("Backtest rolling-origin (4 origin × 12 bulan). Rentang dari sebaran galat backtest (empiris, belum CQR).")
    st.dataframe(pd.DataFrame({"P10": p10.clip(lower=0), "P50": fc, "P90": p90}).round(0).rename(lambda x: x.strftime("%b %Y")))

# ---------- 4. Faktor eksternal
with t4:
    c = CL[CL.kode_kec.isin(kecs)].groupby("bulan")[["hujan", "suhu", "lembap"]].mean().reset_index()
    for col, t in [("hujan", "Curah hujan (mm/bln)"), ("suhu", "Suhu (°C)"), ("lembap", "Kelembapan (%)")]:
        st.plotly_chart(px.line(c, x="bulan", y=col, title=f"{t} — 10 tahun, rata-rata wilayah terpilih"))
    st.plotly_chart(px.line(PR, x="bulan", y="harga", color="komoditas", title="Harga komoditas (Rp/kg), 10 tahun"))
    kn = dict(zip(META.kode_kab, META.kab)); ks = st.selectbox("Musim tanam — kab/kota", kabs, format_func=lambda x: kn[x])
    z = MS[MS.kode_kab == ks].assign(th=lambda x: x.bulan.dt.year, bl=lambda x: x.bulan.dt.month).pivot(index="th", columns="bl", values="mt")
    z.columns = [BLN[i-1] for i in z.columns]
    st.plotly_chart(px.imshow(z, aspect="auto", color_continuous_scale="Blues", title="Fase musim tanam (1=MT1, 2=MT2, 3=MT3); onset ditentukan awal musim hujan"))

# ---------- 5. Rencana produksi pusat
with t5:
    c = st.columns(2)
    sl = c[0].slider("Service level (kuantil target stok)", 50, 95, 80, 5)/100; lead = c[1].slider("Lead time produksi (bulan)", 0, 6, 2)
    rows, plan, cards = [], {}, []
    for v, r in res.items():
        fc = r["fc"]; tgt = fc*(1+np.quantile(r["errs"], sl)); plan[v] = tgt
        wide = ((fc*(np.quantile(r["errs"], .9)-np.quantile(r["errs"], .1)))/fc.clip(lower=1)).mean(); mt = r["met"]
        rows.append({"Varietas": v, "Total P50 (kg)": fc.sum(), "Total target (kg)": tgt.sum(), "Safety buffer (kg)": tgt.sum()-fc.sum(),
                     "Puncak": fc.idxmax().strftime("%b %Y"), "WAPE hybrid": mt["wape_hybrid"], "WAPE naive": mt["wape_naive"]})
        cards.append((f"Mulai produksi {v} untuk puncak {fc.idxmax().strftime('%b %Y')} paling lambat {(fc.idxmax()-pd.DateOffset(months=lead)).strftime('%b %Y')}",
                      f"Target P{int(sl*100)} {tgt.max():,.0f} kg/bln vs P50 {fc.max():,.0f}", max(0, 1-mt["wape_hybrid"]-wide/2)))
        if mt["wape_hybrid"] > mt["wape_naive"]:
            cards.append((f"{v}: model hybrid kalah dari seasonal naive ({mt['wape_hybrid']:.0%} vs {mt['wape_naive']:.0%})", "Gunakan baseline sampai fitur/data diperbaiki", .5))
        if wide > .5: cards.append((f"{v}: ketidakpastian tinggi (lebar rentang {wide:.0%})", "Tambah safety stock / uji ulang model", .4))
    st.dataframe(pd.DataFrame(rows).round(3))
    P = pd.DataFrame(plan); P.index = P.index.strftime("%b %Y")
    st.plotly_chart(px.bar(P, barmode="stack", title=f"Target pasokan bulanan (P{int(sl*100)}) — produksi dimulai {lead} bulan sebelumnya"))
    st.subheader("Kartu tindakan")
    for t, why, cf in cards: st.info(f"**{t}**\n\nAlasan/dampak: {why} · Keyakinan: {cf:.0%}")
