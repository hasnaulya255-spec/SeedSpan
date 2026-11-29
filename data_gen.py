"""Generator data DUMMY SeedSpan Jawa Barat v2.
Wilayah = NYATA (Kepmendagri 300.2.2-2138/2025, data/wilayah_jabar.csv). Demand, iklim, harga, musim tanam = SINTETIS.
Sampel: maks 10 kecamatan/kab-kota dan maks 10 desa/kelurahan/kecamatan (jika kurang, semua dipakai). Histori 10 tahun."""
import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N_KEC, N_DESA, N_BLN = 10, 10, 120
END = "2026-10-01"
# komoditas, varietas, bulan puncak, amplitudo, basis kg/retail/bln, koef. anomali hujan, harga dasar Rp/kg (2016)
VAR = [("Cabai","Cabai Rawit-A",3,.55,14,-1.0,40000),("Cabai","Cabai Merah-B",4,.50,16,-1.0,35000),
 ("Tomat","Tomat-C",5,.40,12,-.8,7000),("Tomat","Tomat-D",10,.45,10,-.8,7000),
 ("Jagung","Jagung Hibrida-E",11,.60,25,.5,4000),("Jagung","Jagung Manis-F",2,.35,18,.5,4500),
 ("Terung","Terung-G",6,.30,9,-.5,7000),("Kacang Panjang","KP-H",8,.40,8,.5,9000),
 ("Mentimun","Timun-I",7,.35,9,.3,6000),("Bawang Merah","BM-J",6,.50,11,-.7,25000)]
# ASUMSI KASAR zona: (ketinggian dasar km, pengali curah hujan) -- bukan data BMKG
ZONA = {"Kabupaten Bogor":(.4,1.3),"Kabupaten Sukabumi":(.4,1.2),"Kabupaten Cianjur":(.6,1.1),"Kabupaten Bandung":(.9,1.0),
 "Kabupaten Garut":(.8,1.0),"Kabupaten Tasikmalaya":(.3,1.0),"Kabupaten Ciamis":(.2,1.0),"Kabupaten Kuningan":(.5,.95),
 "Kabupaten Cirebon":(.03,.8),"Kabupaten Majalengka":(.2,.9),"Kabupaten Sumedang":(.35,.95),"Kabupaten Indramayu":(.01,.7),
 "Kabupaten Subang":(.15,.85),"Kabupaten Purwakarta":(.15,.95),"Kabupaten Karawang":(.02,.8),"Kabupaten Bekasi":(.01,.8),
 "Kabupaten Bandung Barat":(.9,1.0),"Kabupaten Pangandaran":(.02,1.0),"Kota Bogor":(.25,1.35),"Kota Sukabumi":(.5,1.2),
 "Kota Bandung":(.7,1.0),"Kota Cirebon":(.01,.75),"Kota Bekasi":(.02,.8),"Kota Depok":(.1,1.1),"Kota Cimahi":(.75,1.0),
 "Kota Tasikmalaya":(.35,1.0),"Kota Banjar":(.03,1.0)}
# indeks ENSO stilistik (+ = La Nina/basah, - = El Nino/kering); disederhanakan dari kejadian historis
ENSO = [("2016-11","2017-02",.3),("2017-11","2018-02",.4),("2018-08","2019-07",-.6),("2019-08","2019-11",-1.2),
        ("2020-09","2023-01",1.0),("2023-06","2024-03",-1.2),("2025-01","2025-03",.3),("2025-10","2026-10",.4)]
LEBARAN = ["2017-06","2018-06","2019-06","2020-05","2021-05","2022-05","2023-04","2024-04","2025-03","2026-03"]

def wilayah():
    w = pd.read_csv(f"{D}/wilayah_jabar.csv", dtype=str); w["lvl"] = w.kode.str.count(r"\.")
    return w

def sample_retail(seed=42):
    rng, w = np.random.default_rng(seed), wilayah()
    kab, kec, des = (w[w.lvl == i] for i in (1, 2, 3)); rows = []
    for kk, kn in zip(kab.kode, kab.nama):
        ks = kec[kec.kode.str.startswith(kk+".")]
        for i in sorted(rng.choice(len(ks), min(N_KEC, len(ks)), replace=False)):
            ck, cn = ks.iloc[i]["kode"], ks.iloc[i]["nama"]
            ds = des[des.kode.str.startswith(ck+".")]
            for j in sorted(rng.choice(len(ds), min(N_DESA, len(ds)), replace=False)):
                rows.append(dict(kode_desa=ds.iloc[j]["kode"], desa=ds.iloc[j]["nama"], kode_kec=ck, kec=cn, kode_kab=kk, kab=kn))
    return pd.DataFrame(rows)

def main(seed=42):
    os.makedirs(D, exist_ok=True); rng = np.random.default_rng(seed)
    meta = sample_retail(seed); meta.to_csv(f"{D}/retail_meta.csv", index=False)
    kabs = meta.drop_duplicates("kode_kab")[["kode_kab", "kab"]].reset_index(drop=True)
    kecs = meta.drop_duplicates("kode_kec")[["kode_kec", "kec", "kode_kab", "kab"]].reset_index(drop=True)
    T = N_BLN; dm = pd.date_range(end=END, periods=T, freq="MS"); mon = np.asarray(dm.month)
    enso = np.zeros(T)
    for a, b, v in ENSO: enso[(dm >= a) & (dm <= pd.Timestamp(b))] = v
    # ---- mikroklimat per kecamatan (10 th)
    K = len(kecs); rain = np.zeros((K, T)); rows = []
    for i, r in kecs.iterrows():
        alt0, mult = ZONA[r.kab]; alt = max(0, alt0+rng.normal(0, .12)); kf = rng.lognormal(0, .1)
        h = 250*mult*kf*(1+.7*np.cos(2*np.pi*(mon-1)/12))*(1+.25*enso)*rng.lognormal(0, .18, T)
        t = 27.5-6*alt+np.cos(2*np.pi*(mon-10)/12)-.5*enso+.03*np.arange(T)/12+rng.normal(0, .4, T)
        l = np.clip(78+8*np.cos(2*np.pi*(mon-1)/12)+4*enso+rng.normal(0, 3, T), 45, 98)
        rain[i] = h
        rows.append(pd.DataFrame(dict(kode_kec=r.kode_kec, kode_kab=r.kode_kab, bulan=dm, hujan=h.round(1), suhu=t.round(2), lembap=l.round(1))))
    pd.concat(rows).to_csv(f"{D}/iklim_kecamatan.csv", index=False)
    s = pd.DataFrame(rain.T, index=dm); anom = (s-s.groupby(s.index.month).transform("mean")).values.T      # (K,T)
    # ---- musim tanam per kab: onset = bulan basah pertama (hujan >=150mm) Sep-Des; MT1/2/3 masing-masing 4 bulan
    rk = pd.DataFrame(rain.T, index=dm).T.groupby(kecs.kode_kab.values).mean().T                           # (T, kab)
    ms, shift = [], np.zeros((len(kabs), T))
    for ki, kk in enumerate(kabs.kode_kab):
        on = []
        for y in range(2016, 2027):
            c = [d for d in pd.date_range(f"{y}-09-01", f"{y}-12-01", freq="MS") if d in dm and rk.loc[d, kk] >= 150]
            if c: on.append(c[0])
            elif pd.Timestamp(f"{y}-12-01") <= dm[-1]: on.append(pd.Timestamp(f"{y}-12-01"))
        on = [on[0]-pd.DateOffset(years=1)]+on; ix = np.searchsorted(pd.DatetimeIndex(on), dm, side="right")-1
        for t in range(T):
            o = on[ix[t]]; k = ((dm[t].year-o.year)*12+dm[t].month-o.month)//4
            ms.append((kk, dm[t], int(np.clip(k, 0, 2))+1, o)); shift[ki, t] = o.month-11
    pd.DataFrame(ms, columns=["kode_kab", "bulan", "mt", "onset"]).to_csv(f"{D}/musim_tanam.csv", index=False)
    # ---- harga komoditas (Rp/kg): tren inflasi, musiman, AR(1), lonjakan Lebaran, kopling ENSO
    leb = {pd.Timestamp(x+"-01") for x in LEBARAN}; leb |= {d-pd.DateOffset(months=1) for d in leb}
    prow, prel = [], {}
    for kom in dict.fromkeys(v[0] for v in VAR):
        v = next(x for x in VAR if x[0] == kom); e = np.zeros(T)
        for t in range(1, T): e[t] = .7*e[t-1]+rng.normal(0, .05)
        p = v[6]*1.04**(np.arange(T)/12)*(1+.2*np.cos(2*np.pi*(mon-(v[2]+2))/12))*(1+e)
        if kom in ("Cabai", "Bawang Merah"): p *= 1+.15*np.array([d in leb for d in dm])
        if kom in ("Cabai", "Tomat", "Bawang Merah"): p *= 1+.1*np.abs(enso)
        prel[kom] = p/p.mean(); prow += [dict(komoditas=kom, bulan=b, harga=round(x)) for b, x in zip(dm, p)]
    pd.DataFrame(prow).to_csv(f"{D}/harga_komoditas.csv", index=False)
    pd.DataFrame(VAR, columns=["komoditas", "varietas", "bulan_puncak", "amplitudo", "basis_kg", "koef_hujan", "harga_dasar"]).to_csv(f"{D}/varietas.csv", index=False)
    # ---- demand retail (kg/bln), 1 desa = 1 retail
    R, V = len(meta), len(VAR); kabi = meta.kode_kab.map(dict(zip(kabs.kode_kab, range(len(kabs))))).values
    keci = meta.kode_kec.map(dict(zip(kecs.kode_kec, range(K)))).values
    seas = np.array([[1+v[3]*np.cos(2*np.pi*(mon-v[2]-shift[k])/12) for k in range(len(kabs))] for v in VAR]).transpose(1, 0, 2)  # (kab,V,T)
    covid = np.where((dm >= "2020-04-01") & (dm <= "2020-09-01"), .92, 1.)
    mu = (np.array([v[4] for v in VAR])[None, :, None]*rng.lognormal(0, .5, R)[:, None, None]*seas[kabi]
          * np.clip(1+.0012*anom[keci][:, None, :]*np.array([v[5] for v in VAR])[None, :, None], .3, None)
          * np.array([prel[v[0]] for v in VAR])[None]**.3*(1.04**(np.arange(T)/12)*covid)[None, None])
    qty = rng.gamma(8, mu/8).astype("float32").round(1)
    ri, vi, ti = np.repeat(np.arange(R), V*T), np.tile(np.repeat(np.arange(V), T), R), np.tile(np.arange(T), R*V)
    df = pd.DataFrame(dict(kode_desa=pd.Categorical.from_codes(ri, meta.kode_desa.tolist()),
                           varietas=pd.Categorical.from_codes(vi, [v[1] for v in VAR]), bulan=dm.values[ti], qty_kg=qty.ravel()))
    df.to_parquet(f"{D}/demand_retail.parquet", index=False)
    return meta, df

if __name__ == "__main__":
    m, d = main(); print(len(m), "retail |", m.kode_kec.nunique(), "kecamatan |", len(d), "baris demand")
