"""Simulator Pertumbuhan Subscriber Netflix (model logistik) dengan RK4 vs Euler. Jalankan: streamlit run app.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from rk4_core import f_logistik, rk4_solver, euler_solver, metrik, kalibrasi, solusi_logistik

st.set_page_config(page_title="Simulator Subscriber Netflix (RK4)", layout="wide")
st.title("Simulator Pertumbuhan Subscriber Netflix")
st.caption("Model logistik dU/dt = r·U·(1 − U/K), diselesaikan dengan RK4 buatan sendiri dan dibandingkan dengan Euler.")


@st.cache_data
def muat(sumber):
    df = pd.read_csv(sumber)
    df["Tanggal"] = pd.to_datetime(df["Time Period"], dayfirst=True)
    df["U"] = df["Subscribers"] / 1e6
    df["t"] = (df["Tanggal"] - df["Tanggal"].iloc[0]).dt.days / 365.25
    return df


berkas = st.sidebar.file_uploader("Unggah CSV (Time Period, Subscribers)", type="csv")
try:
    df = muat(berkas if berkas else "netflix_subscription.csv")
except FileNotFoundError:
    st.error("Berkas netflix_subscription.csv tidak ditemukan. Unggah CSV lewat sidebar.")
    st.stop()

t, U = df["t"].to_numpy(), df["U"].to_numpy()
st.sidebar.header("Parameter")
if st.sidebar.button("Cari otomatis (least squares)"):
    (r_opt, K_opt), _ = kalibrasi(f_logistik, t, U, [0.3, 300.0], ([1e-4, U.max()], [3.0, 2000.0]))
    st.session_state["r"], st.session_state["K"] = float(r_opt), float(min(K_opt, 600.0))
st.session_state.setdefault("r", 0.34)
st.session_state.setdefault("K", min(max(300.0, float(U.max())), 600.0))
r = st.sidebar.slider("Laju pertumbuhan r (per tahun)", 0.05, 1.0, step=0.005, key="r")
K = st.sidebar.slider("Kapasitas pasar K (juta)", float(U.max()), 600.0, step=1.0, key="K")
h = st.sidebar.select_slider("Langkah h (tahun)", options=[1.0, 0.5, 0.25, 0.1, 0.05], value=0.25)
tahun_proyeksi = st.sidebar.slider("Proyeksi sampai (tahun setelah data akhir)", 0, 10, 5)

t_f = np.arange(0, t[-1] + tahun_proyeksi + 1e-9, 0.25)
tgl_f = df["Tanggal"].iloc[0] + pd.to_timedelta(t_f * 365.25, unit="D")
rk = rk4_solver(f_logistik, U[0], t_f, (r, K), h)
eu = euler_solver(f_logistik, U[0], t_f, (r, K), h)
ex = solusi_logistik(t_f, U[0], r, K)

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["Tanggal"], U, color="black", s=16, label="Data asli", zorder=3)
ax.plot(tgl_f, rk, color="green", lw=2, label="RK4")
ax.plot(tgl_f, eu, color="red", lw=1.3, ls="--", label="Euler")
ax.axvline(df["Tanggal"].iloc[-1], color="gray", ls=":")
ax.set_ylabel("Subscriber (juta)"); ax.set_xlabel("Tahun"); ax.grid(alpha=0.4); ax.legend()
st.pyplot(fig)

rk_d = rk4_solver(f_logistik, U[0], t, (r, K), h)
eu_d = euler_solver(f_logistik, U[0], t, (r, K), h)
c1, c2, c3 = st.columns(3)
for kol, nama, sim in [(c1, "RK4", rk_d), (c2, "Euler", eu_d)]:
    rmse, mape, r2 = metrik(U, sim)
    kol.metric(f"RMSE {nama} vs data", f"{rmse:.2f} juta"); kol.caption(f"MAPE {mape:.1f}% | R² {r2:.4f}")
c3.metric("Galat maks. terhadap solusi eksak (RK4 / Euler)",
          f"{np.abs(rk - ex).max():.5f} / {np.abs(eu - ex).max():.3f} juta")
st.info(f"Waktu penggandaan awal ≈ {np.log(2) / r:.2f} tahun | laju tambah maksimum ≈ {r * K / 4:.1f} juta/tahun "
        f"| proyeksi akhir (RK4): {rk[-1]:.1f} juta")
