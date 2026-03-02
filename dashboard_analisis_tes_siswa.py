import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes Lengkap", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes 50 Siswa - 20 Soal")
st.markdown("Analisis Butir Soal & Kemampuan Siswa (Classical Test Theory)")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
data = df.apply(pd.to_numeric, errors="coerce")
data.columns = [f"Soal {i+1}" for i in range(data.shape[1])]
df["Total_Skor"] = data.sum(axis=1)

st.divider()

# ==========================================================
# 1️⃣ DISTRIBUSI JAWABAN BENAR
# ==========================================================
st.header("1️⃣ Distribusi Jawaban Benar per Soal")

st.subheader("Tabel Respons Siswa")
st.dataframe(data)

jumlah_benar = data.sum()

fig1, ax1 = plt.subplots(figsize=(14,5))
bars1 = ax1.bar(range(len(jumlah_benar)), jumlah_benar.values)
ax1.set_title("Jumlah Jawaban Benar per Soal")
ax1.set_xticks(range(len(jumlah_benar)))
ax1.set_xticklabels(jumlah_benar.index, rotation=45)
ax1.set_ylabel("Jumlah Benar")

for bar in bars1:
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
             f"{int(bar.get_height())}", ha='center')

ax1.grid(axis='y', alpha=0.3)
st.pyplot(fig1)

st.divider()

# ==========================================================
# 2️⃣ STATISTIK SKOR TOTAL & PER SOAL
# ==========================================================
st.header("2️⃣ Statistik Skor Total dan Per Soal")

# Statistik total siswa
stat_total = df["Total_Skor"].describe()
st.subheader("Tabel Statistik Skor Total")
st.dataframe(stat_total)

# Histogram skor total
fig2, ax2 = plt.subplots(figsize=(8,5))
ax2.hist(df["Total_Skor"], bins=10, edgecolor="black")
ax2.set_title("Distribusi Skor Total")
ax2.set_xlabel("Total Skor")
ax2.set_ylabel("Frekuensi")
ax2.grid(alpha=0.3)
st.pyplot(fig2)

# Statistik per soal
st.subheader("Tabel Statistik Per Soal")
stat_per_soal = data.describe().T
st.dataframe(stat_per_soal)

st.divider()

# ==========================================================
# 3️⃣ DAYA PEMBEDA
# ==========================================================
st.header("3️⃣ Analisis Daya Pembeda (Metode 27%)")

sorted_df = df.sort_values("Total_Skor", ascending=False)
n = int(0.27 * len(df))
upper = sorted_df.head(n)
lower = sorted_df.tail(n)

D = upper.iloc[:, :20].mean() - lower.iloc[:, :20].mean()
D.index = data.columns

tabel_daya = pd.DataFrame({"Soal": D.index, "Daya Pembeda": D.values})
st.dataframe(tabel_daya)

fig3, ax3 = plt.subplots(figsize=(14,5))
bars3 = ax3.bar(range(len(D)), D.values)
ax3.set_xticks(range(len(D)))
ax3.set_xticklabels(D.index, rotation=45)
ax3.set_title("Grafik Daya Pembeda")
ax3.set_ylabel("Nilai D")
ax3.axhline(0.30, linestyle="--")
ax3.axhline(0.20, linestyle="--")

for bar in bars3:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
             f"{bar.get_height():.2f}", ha='center')

ax3.grid(axis='y', alpha=0.3)
st.pyplot(fig3)

st.divider()

# ==========================================================
# 4️⃣ RELIABILITAS KR-20
# ==========================================================
st.header("4️⃣ Reliabilitas Tes (KR-20)")

k = data.shape[1]
var_total = df["Total_Skor"].var()
p = data.mean()
q = 1 - p
sum_pq = np.sum(p*q)

kr20 = (k/(k-1)) * (1 - (sum_pq/var_total))

# Tabel komponen
tabel_reliabilitas = pd.DataFrame({
    "Jumlah Soal (k)": [k],
    "Varians Total": [var_total],
    "Σ(pq)": [sum_pq],
    "KR-20": [kr20]
})

st.subheader("Tabel Perhitungan KR-20")
st.dataframe(tabel_reliabilitas)

# Grafik komponen
fig4, ax4 = plt.subplots(figsize=(6,4))
ax4.bar(["KR-20"], [kr20])
ax4.set_ylim(0,1)
ax4.set_title("Koefisien Reliabilitas KR-20")
ax4.text(0, kr20+0.02, f"{kr20:.3f}", ha='center')
st.pyplot(fig4)

st.divider()

# ==========================================================
# 5️⃣ KORELASI ANTAR SOAL
# ==========================================================
st.header("5️⃣ Korelasi Antar Soal")

corr = data.corr()
st.subheader("Tabel Korelasi")
st.dataframe(corr)

fig5, ax5 = plt.subplots(figsize=(8,7))
im = ax5.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im)
ax5.set_xticks(range(len(corr.columns)))
ax5.set_yticks(range(len(corr.columns)))
ax5.set_xticklabels(corr.columns, rotation=90)
ax5.set_yticklabels(corr.columns)
ax5.set_title("Heatmap Korelasi Pearson")
st.pyplot(fig5)

st.divider()

# ==========================================================
# 6️⃣ SEGMENTASI SISWA
# ==========================================================
st.header("6️⃣ Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)
df["Cluster"] = cluster

cluster_mean = df.groupby("Cluster")["Total_Skor"].mean().sort_values(ascending=False)

st.subheader("Tabel Rata-rata Skor per Cluster")
st.dataframe(cluster_mean)

fig6, ax6 = plt.subplots(figsize=(6,4))
bars6 = ax6.bar(range(len(cluster_mean)), cluster_mean.values)
ax6.set_xticks(range(len(cluster_mean)))
ax6.set_xticklabels(cluster_mean.index)
ax6.set_title("Grafik Rata-rata Skor per Cluster")
ax6.set_ylabel("Rata-rata Skor")

for bar in bars6:
    ax6.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
             f"{bar.get_height():.2f}", ha='center')

st.pyplot(fig6)

st.success("Dashboard Analisis Super Lengkap Siap Digunakan 🎓")