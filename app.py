import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# 1. FUNGSI FUZZY LOGIC SUGENO (ORDE-0)
# ==========================================
def trimf(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    elif a < x < b:
        return (x - a) / (b - a)
    elif b <= x < c:
        return (c - x) / (c - b)
    return 0.0


def fuzzify_kriteria(nilai: float) -> dict:
    return {
        "Rendah": trimf(nilai, 0, 40, 60),
        "Sedang": trimf(nilai, 50, 70, 85),
        "Tinggi": trimf(nilai, 75, 90, 100),
    }


# Basis Aturan Lengkap (27 Aturan)
RULES = {
    ("Tinggi", "Tinggi", "Tinggi"): 95.0,
    ("Tinggi", "Tinggi", "Sedang"): 85.0,
    ("Tinggi", "Tinggi", "Rendah"): 72.0,
    ("Tinggi", "Sedang", "Tinggi"): 85.0,
    ("Tinggi", "Sedang", "Sedang"): 72.0,
    ("Tinggi", "Sedang", "Rendah"): 55.0,
    ("Tinggi", "Rendah", "Tinggi"): 72.0,
    ("Tinggi", "Rendah", "Sedang"): 55.0,
    ("Tinggi", "Rendah", "Rendah"): 55.0,
    ("Sedang", "Tinggi", "Tinggi"): 85.0,
    ("Sedang", "Tinggi", "Sedang"): 72.0,
    ("Sedang", "Tinggi", "Rendah"): 72.0,
    ("Sedang", "Sedang", "Tinggi"): 72.0,
    ("Sedang", "Sedang", "Sedang"): 72.0,
    ("Sedang", "Sedang", "Rendah"): 55.0,
    ("Sedang", "Rendah", "Tinggi"): 72.0,
    ("Sedang", "Rendah", "Sedang"): 55.0,
    ("Sedang", "Rendah", "Rendah"): 55.0,
    ("Rendah", "Tinggi", "Tinggi"): 72.0,
    ("Rendah", "Tinggi", "Sedang"): 72.0,
    ("Rendah", "Tinggi", "Rendah"): 55.0,
    ("Rendah", "Sedang", "Tinggi"): 72.0,
    ("Rendah", "Sedang", "Sedang"): 55.0,
    ("Rendah", "Sedang", "Rendah"): 55.0,
    ("Rendah", "Rendah", "Tinggi"): 55.0,
    ("Rendah", "Rendah", "Sedang"): 55.0,
    ("Rendah", "Rendah", "Rendah"): 55.0,
}


def kategori_kinerja(skor: float) -> str:
    if skor >= 88:
        return "Sangat Baik"
    elif skor >= 78:
        return "Baik"
    elif skor >= 65:
        return "Cukup"
    return "Kurang"


def evaluasi_sugeno(k: float, p: float, t: float):
    mu_k = fuzzify_kriteria(k)
    mu_p = fuzzify_kriteria(p)
    mu_t = fuzzify_kriteria(t)

    pembilang = 0.0
    penyebut = 0.0
    active_rules = []

    for (lbl_k, lbl_p, lbl_t), z_val in RULES.items():
        alpha = min(mu_k[lbl_k], mu_p[lbl_p], mu_t[lbl_t])
        if alpha > 0:
            pembilang += alpha * z_val
            penyebut += alpha
            active_rules.append({
                "Aturan": f"IF K={lbl_k} AND P={lbl_p} AND T={lbl_t}",
                "Alpha (α)": round(alpha, 4),
                "Output (z)": z_val,
                "α * z": round(alpha * z_val, 4),
            })

    skor = round(pembilang / penyebut, 2) if penyebut > 0 else 0.0
    return skor, kategori_kinerja(skor), mu_k, mu_p, mu_t, active_rules


# ==========================================
# 2. PREPROCESSING DATASET HR
# ==========================================
@st.cache_data
def load_and_process_data(filepath: str):
    df = pd.read_csv(filepath)

    # Normalisasi ke skala 0 - 100
    df["Kedisiplinan"] = (
        100 - (df["DaysLateLast30"] / 6.0 * 50) - (df["Absences"] / 20.0 * 50)
    ).clip(0, 100).round(2)

    df["Produktivitas"] = (
        (df["PerfScoreID"] / 4.0 * 70) + (df["SpecialProjectsCount"] / 8.0 * 30)
    ).clip(0, 100).round(2)

    df["Tanggung_Jawab"] = (
        (df["EngagementSurvey"] / 5.0 * 50) + (df["EmpSatisfaction"] / 5.0 * 50)
    ).clip(0, 100).round(2)

    # Terapkan Fuzzy Sugeno ke setiap baris
    hasil = df.apply(
        lambda row: evaluasi_sugeno(
            row["Kedisiplinan"], row["Produktivitas"], row["Tanggung_Jawab"]
        ),
        axis=1,
    )
    df["Skor_Sugeno"] = [h[0] for h in hasil]
    df["Kategori_Kinerja"] = [h[1] for h in hasil]
    return df


# ==========================================
# 3. ANTARMUKA STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Sistem Penilaian Kinerja Fuzzy Sugeno", layout="wide"
)
st.title("📊 Sistem Penilaian Kinerja Karyawan — Fuzzy Logic Sugeno")
st.markdown(
    "Evaluasi kinerja karyawan berbasis **Kedisiplinan**, **Produktivitas**, dan **Tanggung Jawab** pada `HRDataset_v14.csv`."
)

try:
    df = load_and_process_data("HRDataset_v14.csv")
except FileNotFoundError:
    st.error(
        "File `HRDataset_v14.csv` tidak ditemukan! Pastikan file dataset berada di folder/repository yang sama dengan `app.py`."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "📋 Hasil Dataset Karyawan",
    "🧮 Simulasi Manual Sugeno",
    "📈 Grafik Analisis",
])

# --- TAB 1: DATASET ---
with tab1:
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        dept_list = ["Semua Departemen"] + sorted(
            df["Department"].dropna().unique().tolist()
        )
        selected_dept = st.selectbox("Filter Departemen:", dept_list)
    with col_f2:
        kat_list = ["Semua Kategori", "Sangat Baik", "Baik", "Cukup", "Kurang"]
        selected_kat = st.selectbox("Filter Kategori Kinerja:", kat_list)
    with col_f3:
        search_name = st.text_input("Cari Nama Karyawan:")

    filtered_df = df.copy()
    if selected_dept != "Semua Departemen":
        filtered_df = filtered_df[filtered_df["Department"] == selected_dept]
    if selected_kat != "Semua Kategori":
        filtered_df = filtered_df[
            filtered_df["Kategori_Kinerja"] == selected_kat
        ]
    if search_name:
        filtered_df = filtered_df[
            filtered_df["Employee_Name"].str.contains(
                search_name, case=False, na=False
            )
        ]

    # Ringkasan Metrik
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Karyawan", len(filtered_df))
    m2.metric("Rata-rata Skor Sugeno", f"{filtered_df['Skor_Sugeno'].mean():.2f}")
    m3.metric("Skor Tertinggi", f"{filtered_df['Skor_Sugeno'].max():.2f}")
    m4.metric("Skor Terendah", f"{filtered_df['Skor_Sugeno'].min():.2f}")

    cols_show = [
        "EmpID",
        "Employee_Name",
        "Department",
        "Position",
        "Kedisiplinan",
        "Produktivitas",
        "Tanggung_Jawab",
        "Skor_Sugeno",
        "Kategori_Kinerja",
    ]
    st.dataframe(filtered_df[cols_show], use_container_width=True)

    csv_export = filtered_df[cols_show].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh Hasil Penilaian (CSV)",
        csv_export,
        "hasil_fuzzy_sugeno.csv",
        "text/csv",
    )

# --- TAB 2: SIMULASI MANUAL ---
with tab2:
    st.subheader("Uji Perhitungan Fuzzy Sugeno secara Interaktif")
    c1, c2, c3 = st.columns(3)
    in_k = c1.slider("Nilai Kedisiplinan (K)", 0.0, 100.0, 80.0, 0.5)
    in_p = c2.slider("Nilai Produktivitas (P)", 0.0, 100.0, 82.0, 0.5)
    in_t = c3.slider("Nilai Tanggung Jawab (T)", 0.0, 100.0, 78.0, 0.5)

    skor_sim, kat_sim, mu_k, mu_p, mu_t, rules_sim = evaluasi_sugeno(
        in_k, in_p, in_t
    )

    st.success(
        f"**Hasil Akhir Defuzzifikasi (Z):** `{skor_sim}` — Kategori: **{kat_sim}**"
    )

    # Diagram Kurva Fungsi Keanggotaan Segitiga + Posisi Input
    st.markdown("#### 1. Visualisasi Kurva Fungsi Keanggotaan (Triangular MF)")
    x_vals = np.linspace(0, 100, 201)
    mf_rows = []
    for x in x_vals:
        mf_rows.append({"Nilai": x, "Himpunan": "Rendah", "Derajat": trimf(x, 0, 40, 60)})
        mf_rows.append({"Nilai": x, "Himpunan": "Sedang", "Derajat": trimf(x, 50, 70, 85)})
        mf_rows.append({"Nilai": x, "Himpunan": "Tinggi", "Derajat": trimf(x, 75, 90, 100)})
    df_mf_curve = pd.DataFrame(mf_rows)

    df_markers = pd.DataFrame([
        {"Nilai": in_k, "Kriteria": f"Kedisiplinan ({in_k})"},
        {"Nilai": in_p, "Kriteria": f"Produktivitas ({in_p})"},
        {"Nilai": in_t, "Kriteria": f"Tanggung Jawab ({in_t})"},
    ])

    base_curve = (
        alt.Chart(df_mf_curve)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Nilai:Q", title="Skor Kriteria (0 - 100)"),
            y=alt.Y("Derajat:Q", title="Derajat Keanggotaan (μ)", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color(
                "Himpunan:N",
                scale=alt.Scale(
                    domain=["Rendah", "Sedang", "Tinggi"],
                    range=["#e74c3c", "#f39c12", "#2ecc71"],
                ),
                legend=alt.Legend(title="Himpunan Fuzzy"),
            ),
        )
    )

    input_lines = (
        alt.Chart(df_markers)
        .mark_rule(strokeDash=[6, 4], strokeWidth=2)
        .encode(
            x="Nilai:Q",
            color=alt.Color("Kriteria:N", legend=alt.Legend(title="Input Aktif")),
            tooltip=["Kriteria", "Nilai"],
        )
    )

    st.altair_chart(
        (base_curve + input_lines).properties(height=300),
        use_container_width=True,
    )

    col_t1, col_t2 = st.columns([1, 1.3])
    with col_t1:
        st.markdown("#### 2. Derajat Keanggotaan (Fuzzifikasi)")
        df_mu = pd.DataFrame(
            [mu_k, mu_p, mu_t],
            index=["Kedisiplinan (K)", "Produktivitas (P)", "Tanggung Jawab (T)"],
        )
        st.table(df_mu.style.format("{:.3f}"))

    with col_t2:
        st.markdown("#### 3. Kontribusi Aturan Aktif (α × z)")
        if rules_sim:
            df_rules_sim = pd.DataFrame(rules_sim)
            fig_rules = (
                alt.Chart(df_rules_sim)
                .mark_bar(color="#3498db")
                .encode(
                    x=alt.X("α * z:Q", title="Nilai Terbobot (α × z)"),
                    y=alt.Y("Aturan:N", sort="-x", title="Aturan Aktif"),
                    tooltip=["Aturan", "Alpha (α)", "Output (z)", "α * z"],
                )
                .properties(height=220)
            )
            st.altair_chart(fig_rules, use_container_width=True)

    st.markdown("#### 4. Detail Tabel Rule Evaluation")
    if rules_sim:
        st.dataframe(pd.DataFrame(rules_sim), use_container_width=True)

# --- TAB 3: VISUALISASI ---
with tab3:
    warna_kategori = alt.Scale(
        domain=["Sangat Baik", "Baik", "Cukup", "Kurang"],
        range=["#2ecc71", "#3498db", "#f1c40f", "#e74c3c"],
    )

    # BARIS 1: Donut Chart & Bar Chart Departemen
    g1, g2 = st.columns(2)
    with g1:
        kat_counts = df["Kategori_Kinerja"].value_counts().reset_index()
        kat_counts.columns = ["Kategori_Kinerja", "Jumlah"]
        fig_pie = (
            alt.Chart(kat_counts)
            .mark_arc(innerRadius=55)
            .encode(
                theta=alt.Theta(field="Jumlah", type="quantitative"),
                color=alt.Color(
                    field="Kategori_Kinerja",
                    type="nominal",
                    scale=warna_kategori,
                    legend=alt.Legend(title="Kategori Kinerja"),
                ),
                tooltip=["Kategori_Kinerja", "Jumlah"],
            )
            .properties(title="1. Proporsi Kategori Kinerja Karyawan", height=320)
        )
        st.altair_chart(fig_pie, use_container_width=True)

    with g2:
        avg_dept = (
            df.groupby("Department", as_index=False)["Skor_Sugeno"]
            .mean()
            .round(2)
        )
        fig_bar = (
            alt.Chart(avg_dept)
            .mark_bar(color="#2980b9")
            .encode(
                x=alt.X("Skor_Sugeno:Q", title="Rata-rata Skor Sugeno"),
                y=alt.Y("Department:N", sort="-x", title="Departemen"),
                tooltip=["Department", "Skor_Sugeno"],
            )
            .properties(title="2. Rata-rata Skor Fuzzy Sugeno per Departemen", height=320)
        )
        st.altair_chart(fig_bar, use_container_width=True)

    st.divider()

    # BARIS 2: Stacked Bar Kategori per Departemen & Histogram Distribusi Skor
    g3, g4 = st.columns(2)
    with g3:
        fig_stacked = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("count():Q", title="Jumlah Karyawan"),
                y=alt.Y("Department:N", sort="-x", title="Departemen"),
                color=alt.Color(
                    "Kategori_Kinerja:N",
                    scale=warna_kategori,
                    legend=alt.Legend(title="Kategori"),
                ),
                tooltip=["Department", "Kategori_Kinerja", "count()"],
            )
            .properties(title="3. Komposisi Kategori Kinerja per Departemen", height=320)
        )
        st.altair_chart(fig_stacked, use_container_width=True)

    with g4:
        fig_hist = (
            alt.Chart(df)
            .mark_bar(color="#8e44ad")
            .encode(
                x=alt.X("Skor_Sugeno:Q", bin=alt.Bin(maxbins=15), title="Rentang Skor Sugeno"),
                y=alt.Y("count():Q", title="Jumlah Karyawan"),
                tooltip=[alt.Tooltip("Skor_Sugeno:Q", bin=True, title="Rentang Skor"), "count()"],
            )
            .properties(title="4. Histogram Sebaran Skor Sugeno Karyawan", height=320)
        )
        st.altair_chart(fig_hist, use_container_width=True)

    st.divider()

    # BARIS 3: Scatter Plot Kriteria & Heatmap Rata-rata Kriteria per Departemen
    g5, g6 = st.columns(2)
    with g5:
        fig_scatter = (
            alt.Chart(df)
            .mark_circle(size=75, opacity=0.8)
            .encode(
                x=alt.X("Produktivitas:Q", title="Nilai Produktivitas (0-100)"),
                y=alt.Y("Kedisiplinan:Q", title="Nilai Kedisiplinan (0-100)"),
                color=alt.Color(
                    "Kategori_Kinerja:N",
                    scale=warna_kategori,
                    legend=alt.Legend(title="Kategori"),
                ),
                tooltip=[
                    "Employee_Name",
                    "Department",
                    "Kedisiplinan",
                    "Produktivitas",
                    "Tanggung_Jawab",
                    "Skor_Sugeno",
                    "Kategori_Kinerja",
                ],
            )
            .interactive()
            .properties(title="5. Sebaran Produktivitas vs Kedisiplinan Karyawan", height=340)
        )
        st.altair_chart(fig_scatter, use_container_width=True)

    with g6:
        dept_criteria = (
            df.groupby("Department", as_index=False)[
                ["Kedisiplinan", "Produktivitas", "Tanggung_Jawab", "Skor_Sugeno"]
            ]
            .mean()
            .round(1)
        )
        dept_melted = dept_criteria.melt(
            id_vars="Department", var_name="Aspek", value_name="Rata_Rata"
        )

        heatmap_base = alt.Chart(dept_melted).encode(
            x=alt.X("Aspek:N", title="Aspek Penilaian"),
            y=alt.Y("Department:N", title="Departemen"),
        )
        heatmap_rect = heatmap_base.mark_rect().encode(
            color=alt.Color(
                "Rata_Rata:Q",
                scale=alt.Scale(scheme="blues"),
                legend=alt.Legend(title="Skor"),
            ),
            tooltip=["Department", "Aspek", "Rata_Rata"],
        )
        heatmap_text = heatmap_base.mark_text(baseline="middle", fontWeight="bold").encode(
            text="Rata_Rata:Q",
            color=alt.condition(
                alt.datum.Rata_Rata > 78, alt.value("white"), alt.value("black")
            ),
        )
        st.altair_chart(
            (heatmap_rect + heatmap_text).properties(
                title="6. Heatmap Rata-rata Skor Kriteria per Departemen", height=340
            ),
            use_container_width=True,
        )
