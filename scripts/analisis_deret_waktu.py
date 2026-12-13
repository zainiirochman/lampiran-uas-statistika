import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
OUT_DIR = BASE_DIR / "outputs"

API_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/Python_(programming_language)/daily/20250101/20251231"
)
HEADERS = {"User-Agent": "UNESA-S2-Informatika-Research/1.0 (academic-project)"}

CSV_PATH = DATA_DIR / "wikimedia_python_pageviews_2025.csv"
XLSX_PATH = DATA_DIR / "wikimedia_python_pageviews_2025.xlsx"
JSON_PATH = OUT_DIR / "hasil_analisis.json"

DAY_MAP_ID = {
    "Monday": "Senin",
    "Tuesday": "Selasa",
    "Wednesday": "Rabu",
    "Thursday": "Kamis",
    "Friday": "Jumat",
    "Saturday": "Sabtu",
    "Sunday": "Minggu",
}
DAY_ORDER_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def ensure_dirs():
    for d in [DATA_DIR, FIG_DIR, OUT_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def fetch_or_load_data(refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Mengambil data riil dari Wikimedia REST API atau memuat CSV lokal yang sudah tersimpan."""
    if CSV_PATH.exists() and not refresh:
        df = pd.read_csv(CSV_PATH)
        df["date"] = pd.to_datetime(df["date"])
        source_mode = "local_cached_csv"
    else:
        resp = requests.get(API_URL, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("items", [])
        if not items:
            raise RuntimeError("Respons Wikimedia API kosong.")
        rows = []
        for it in items:
            dt = pd.to_datetime(it["timestamp"][:8], format="%Y%m%d")
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "views": int(it["views"]),
                    "article": it["article"],
                    "project": it["project"],
                    "access": it["access"],
                    "agent": it["agent"],
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(CSV_PATH, index=False)
        df["date"] = pd.to_datetime(df["date"])
        source_mode = "wikimedia_rest_api"

    meta_rows = [
        {"Atribut": "Sumber Data", "Keterangan": "Wikimedia Foundation Pageviews REST API v1"},
        {"Atribut": "Endpoint API", "Keterangan": API_URL},
        {"Atribut": "Proyek", "Keterangan": "en.wikipedia (Wikipedia Bahasa Inggris)"},
        {"Atribut": "Artikel / Objek", "Keterangan": "Python_(programming_language)"},
        {"Atribut": "Jenis Akses", "Keterangan": "all-access (desktop, mobile-web, mobile-app)"},
        {"Atribut": "Agen Pengguna", "Keterangan": "user (lalu lintas manusia, mengecualikan bot/spider)"},
        {"Atribut": "Periode Pengamatan", "Keterangan": "2025-01-01 s.d. 2025-12-31"},
        {"Atribut": "Interval Waktu", "Keterangan": "Harian (konsisten, 365 titik waktu)"},
        {"Atribut": "Random Seed", "Keterangan": str(RANDOM_SEED)},
    ]
    df_export = df.copy()
    df_export["date"] = df_export["date"].dt.strftime("%Y-%m-%d")
    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        df_export.to_excel(writer, sheet_name="Data_Deret_Waktu", index=False)
        pd.DataFrame(meta_rows).to_excel(writer, sheet_name="Metadata_Sumber_Data", index=False)

    return df, source_mode


def calc_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    err = actual - forecast
    mape = float(np.mean(np.abs(err / actual)) * 100.0)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return {"mape": round(mape, 4), "rmse": round(rmse, 4), "mae": round(mae, 4)}


def run_stationarity_tests(series: pd.Series) -> dict:
    adf_res = adfuller(series.dropna(), autolag="AIC")
    kpss_res = kpss(series.dropna(), regression="c", nlags="auto")
    return {
        "n": int(len(series.dropna())),
        "adf_stat": round(float(adf_res[0]), 4),
        "adf_pvalue": round(float(adf_res[1]), 6),
        "adf_lags": int(adf_res[2]),
        "adf_crit_5pct": round(float(adf_res[4]["5%"]), 4),
        "kpss_stat": round(float(kpss_res[0]), 4),
        "kpss_pvalue": round(float(kpss_res[1]), 6),
        "kpss_lags": int(kpss_res[2]),
        "kpss_crit_5pct": round(float(kpss_res[3]["5%"]), 4),
    }


def setup_mpl_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def plot_gambar1_alur():
    """Gambar 1. Diagram alur penelitian & prosedur analisis deret waktu (lebar 1 kolom = 6,85 cm)."""
    fig, ax = plt.subplots(figsize=(2.7, 4.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 14)
    ax.axis("off")

    steps = [
        ("1. Pengumpulan Data\nWikimedia REST API (2025, n = 365)", "#E2E8F0", "#334155"),
        ("2. Pembersihan & Validasi\nCek missing, duplikat, & pencilan", "#E2E8F0", "#334155"),
        ("3. Eksplorasi & Dekomposisi\nPlot deret waktu, tren, musiman (s = 7)", "#DBEAFE", "#1E40AF"),
        ("4. Uji Stasioneritas & ACF/PACF\nUji ADF, KPSS, & diferensiasi (d = 1)", "#DBEAFE", "#1E40AF"),
        ("5. Pembagian & Estimasi Model\nLatih (80%) vs Uji (20%):\nARIMA, Holt-Winters, SARIMA", "#FEF3C7", "#92400E"),
        ("6. Diagnostik Residual\nUji Ljung-Box (white noise), Q-Q plot", "#DCFCE7", "#166534"),
        ("7. Evaluasi Akurasi & Peramalan\nMAPE, RMSE, MAE & proyeksi 14 hari", "#E0E7FF", "#3730A3"),
    ]

    ys = np.linspace(12.7, 1.3, len(steps))
    box_w = 8.5
    box_h = 1.25
    x0 = 0.25

    for idx, (text, fc, ec) in enumerate(steps):
        y_center = ys[idx]
        rect = mpatches.FancyBboxPatch(
            (x0, y_center - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + box_w / 2,
            y_center,
            text,
            ha="center",
            va="center",
            fontsize=6.2,
            color="#0F172A",
            linespacing=1.25,
            fontweight="medium",
        )
        if idx < len(steps) - 1:
            y_start = y_center - box_h / 2 - 0.12
            y_end = ys[idx + 1] + box_h / 2 + 0.12
            ax.annotate(
                "",
                xy=(x0 + box_w / 2, y_end),
                xytext=(x0 + box_w / 2, y_start),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=9),
            )

    ax.annotate(
        "",
        xy=(x0 + box_w + 0.16, ys[3] + 0.45),
        xytext=(x0 + box_w + 0.16, ys[3] - 0.45),
        arrowprops=dict(arrowstyle="-|>", color="#B45309", lw=0.9, connectionstyle="arc3,rad=0.65", mutation_scale=8),
    )
    ax.text(
        x0 + box_w + 0.65,
        ys[3],
        "Non-stasioner:\ndiferensiasi",
        fontsize=5.8,
        color="#B45309",
        ha="left",
        va="center",
    )

    out_path = FIG_DIR / "gambar1_alur_penelitian.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_gambar2_eksplorasi(s: pd.Series, train: pd.Series, test: pd.Series, decomp, weekday_df: pd.DataFrame):
    """Gambar 2. Eksplorasi data, profil mingguan, dan dekomposisi aditif (lebar 2 kolom = 14,2 cm)."""
    fig = plt.figure(figsize=(5.6, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.46, wspace=0.38)

    # Panel (a) Deret waktu penuh 2025 + train/test split + anotasi spike
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(train.index, train.values, color="#1D4ED8", lw=1.05, label="Data Latih (n = 292)")
    ax1.plot(test.index, test.values, color="#D97706", lw=1.15, label="Data Uji (n = 73)")
    ax1.axvline(test.index[0], color="#64748B", ls="--", lw=0.9)
    spike_dt = pd.Timestamp("2025-06-06")
    spike_val = s.loc[spike_dt]
    ax1.scatter([spike_dt], [spike_val], color="#DC2626", s=24, zorder=5)
    ax1.annotate(
        f"Lonjakan 6 Jun 2025\n({int(spike_val):,} views)".replace(",", "."),
        xy=(spike_dt, spike_val),
        xytext=(pd.Timestamp("2025-07-05"), 12600),
        fontsize=7.2,
        color="#991B1B",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.85),
    )
    ax1.set_title("(a) Deret Waktu Permintaan Akses Harian Artikel Python Tahun 2025", loc="left", pad=16)
    ax1.set_ylabel("Jumlah Kunjungan / Hari")
    ax1.set_ylim(1800, 17200)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2)

    # Panel (b) Rata-rata berdasarkan hari dalam seminggu
    ax2 = fig.add_subplot(gs[1, 0])
    colors_bar = ["#2563EB" if d not in ("Sabtu", "Minggu") else "#94A3B8" for d in weekday_df["hari"]]
    bars = ax2.bar(weekday_df["hari"], weekday_df["mean"], yerr=weekday_df["std"] / np.sqrt(52),
                   color=colors_bar, capsize=2.5, error_kw={"lw": 0.7, "ecolor": "#334155"}, width=0.65)
    ax2.set_title("(b) Rerata Trafik Menurut Hari", loc="left", pad=6)
    ax2.set_ylabel("Rerata Kunjungan / Hari")
    ax2.tick_params(axis="x", rotation=28)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 130, f"{int(round(h))}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_ylim(0, weekday_df["mean"].max() * 1.18)

    # Panel (c) Komponen Tren & Musiman
    ax3 = fig.add_subplot(gs[1, 1])
    l1, = ax3.plot(decomp.trend.index, decomp.trend.values, color="#0F766E", lw=1.25, label="Tren")
    ax3_twin = ax3.twinx()
    l2, = ax3_twin.plot(decomp.seasonal.index[:35], decomp.seasonal.values[:35], color="#7C3AED", lw=0.8, alpha=0.75, label="Musiman (5 mgg)")
    ax3.set_title("(c) Komponen Tren & Musiman (s = 7)", loc="left", pad=6)
    ax3.set_ylabel("Tren (Views)", color="#0F766E")
    ax3_twin.set_ylabel("Efek Musiman", color="#7C3AED")
    ax3_twin.spines["top"].set_visible(False)
    ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax3.grid(axis="y", ls=":", alpha=0.45)
    ax3.legend([l1, l2], ["Tren", "Musiman (s = 7)"], frameon=False, loc="upper right", fontsize=6.5)

    out_path = FIG_DIR / "gambar2_eksplorasi_dekomposisi.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_gambar3_acf_pacf(s_level: pd.Series, s_diff1: pd.Series):
    """Gambar 3. Plot ACF dan PACF level asli vs diferensiasi pertama (lebar 2 kolom = 14,2 cm)."""
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 3.8), sharex=True)
    nlags = 28

    def draw_corr(ax, series, kind, title):
        vals, confint = (
            acf(series, nlags=nlags, alpha=0.05)
            if kind == "ACF"
            else pacf(series, nlags=nlags, alpha=0.05, method="ywm")
        )
        lags = np.arange(1, nlags + 1)
        v = vals[1:]
        ci = 1.96 / np.sqrt(len(series))
        ax.axhspan(-ci, ci, color="#DBEAFE", alpha=0.65)
        ax.axhline(0, color="#334155", lw=0.7)
        ax.axhline(ci, color="#2563EB", ls="--", lw=0.6)
        ax.axhline(-ci, color="#2563EB", ls="--", lw=0.6)
        markerline, stemlines, baseline = ax.stem(lags, v, linefmt="#1E3A8A", markerfmt="o", basefmt=" ")
        plt.setp(stemlines, linewidth=0.9)
        plt.setp(markerline, markersize=3.0)
        ax.set_title(title, loc="left", pad=4, fontsize=8.5)
        ax.set_ylim(-0.65, 1.05)
        ax.set_xticks([7, 14, 21, 28])
        ax.grid(axis="y", ls=":", alpha=0.4)

    draw_corr(axes[0, 0], s_level, "ACF", "(a) ACF Level Asli (d = 0)")
    draw_corr(axes[0, 1], s_level, "PACF", "(b) PACF Level Asli (d = 0)")
    draw_corr(axes[1, 0], s_diff1, "ACF", "(c) ACF Setelah Diferensiasi (d = 1)")
    draw_corr(axes[1, 1], s_diff1, "PACF", "(d) PACF Setelah Diferensiasi (d = 1)")
    axes[1, 0].set_xlabel("Lag (Hari)")
    axes[1, 1].set_xlabel("Lag (Hari)")
    axes[0, 0].set_ylabel("Autokorelasi")
    axes[1, 0].set_ylabel("Autokorelasi")

    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    out_path = FIG_DIR / "gambar3_acf_pacf.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_gambar4_peramalan(
    train: pd.Series,
    test: pd.Series,
    preds_dict: dict,
    best_ci: pd.DataFrame,
    future_df: pd.DataFrame,
):
    """Gambar 4. Perbandingan prediksi data uji & proyeksi 14 hari Januari 2026 (lebar 2 kolom = 14,2 cm)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 4.3), gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.44})

    # Panel (a) Data uji (73 hari)
    ax1.plot(train.index[-30:], train.values[-30:], color="#94A3B8", lw=0.9, label="Akhir Data Latih (30 hari)")
    ax1.plot(test.index, test.values, color="#0F172A", lw=1.4, label="Data Uji Aktual")
    ax1.plot(test.index, preds_dict["ARIMA(1,1,1)"], color="#DC2626", ls="--", lw=1.0, label="ARIMA(1,1,1)")
    ax1.plot(test.index, preds_dict["Holt-Winters Aditif"], color="#D97706", ls="-.", lw=1.0, label="Holt-Winters Aditif")
    ax1.plot(test.index, preds_dict["SARIMA(1,1,1)(1,0,1)₇"], color="#1D4ED8", lw=1.45, label="SARIMA(1,1,1)(1,0,1)₇ (Terbaik)")
    ax1.fill_between(
        test.index,
        best_ci.iloc[:, 0].values,
        best_ci.iloc[:, 1].values,
        color="#3B82F6",
        alpha=0.14,
        label="Interval Kepercayaan 95%",
    )
    ax1.axvline(test.index[0], color="#475569", ls=":", lw=0.9)
    ax1.set_title("(a) Perbandingan Kinerja Peramalan pada Data Uji (20 Okt – 31 Des 2025)", loc="left", pad=5)
    ax1.set_ylabel("Jumlah Kunjungan / Hari")
    ax1.set_ylim(500, 7450)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", ncol=3, fontsize=6.6)

    # Panel (b) Proyeksi 14 hari Januari 2026
    recent = test.iloc[-28:]
    ax2.plot(recent.index, recent.values, color="#0F172A", lw=1.2, label="Aktual Desember 2025")
    f_dates = pd.to_datetime(future_df["date"])
    ax2.plot(f_dates, future_df["forecast"], color="#047857", marker="o", ms=3.0, lw=1.4, label="Proyeksi SARIMA(1,1,1)(1,0,1)₇")
    ax2.fill_between(
        f_dates,
        future_df["ci_lower"],
        future_df["ci_upper"],
        color="#10B981",
        alpha=0.18,
        label="Interval Kepercayaan 95%",
    )
    ax2.axvline(f_dates.iloc[0], color="#475569", ls="--", lw=0.8)
    ax2.set_title("(b) Proyeksi Permintaan Akses 14 Hari Pertama Januari 2026 (Refit Penuh 365 Hari)", loc="left", pad=5)
    ax2.set_ylabel("Jumlah Kunjungan / Hari")
    ax2.set_ylim(600, 6900)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper left", ncol=3, fontsize=6.7)

    out_path = FIG_DIR / "gambar4_perbandingan_peramalan.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_gambar5_diagnostik(resid: pd.Series):
    """Gambar 5. Diagnostik residual model terbaik SARIMA(1,1,1)(1,0,1)₇ (lebar 2 kolom = 14,2 cm)."""
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 3.9))

    # (a) Residual terhadap waktu
    ax = axes[0, 0]
    ax.plot(resid.index, resid.values, color="#1D4ED8", lw=0.75)
    ax.axhline(0, color="#DC2626", ls="--", lw=0.8)
    ax.set_title("(a) Residual Model terhadap Waktu", loc="left", pad=4, fontsize=8.5)
    ax.set_ylabel("Residual")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(axis="y", ls=":", alpha=0.4)

    # (b) ACF Residual
    ax = axes[0, 1]
    nlags = 21
    vals = acf(resid.values, nlags=nlags)
    ci = 1.96 / np.sqrt(len(resid))
    ax.axhspan(-ci, ci, color="#DBEAFE", alpha=0.65)
    ax.axhline(0, color="#334155", lw=0.7)
    markerline, stemlines, _ = ax.stem(np.arange(1, nlags + 1), vals[1:], linefmt="#1E3A8A", markerfmt="o", basefmt=" ")
    plt.setp(stemlines, linewidth=0.9)
    plt.setp(markerline, markersize=2.8)
    ax.set_title("(b) ACF Residual (Uji White Noise)", loc="left", pad=4, fontsize=8.5)
    ax.set_ylim(-0.3, 0.3)
    ax.set_xticks([7, 14, 21])
    ax.grid(axis="y", ls=":", alpha=0.4)

    # (c) Histogram residual (fokus rentang utama + catatan ekstrem)
    ax = axes[1, 0]
    ax.hist(resid.values, bins=32, density=True, color="#60A5FA", edgecolor="white", alpha=0.85)
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), color="#DC2626", lw=1.1, label="Kurva Normal")
    ax.set_title("(c) Histogram Sebaran Residual", loc="left", pad=4, fontsize=8.5)
    ax.set_xlabel("Nilai Residual")
    ax.set_ylabel("Densitas")
    ax.legend(frameon=False, fontsize=6.8)
    ax.grid(axis="y", ls=":", alpha=0.4)

    # (d) Q-Q Plot
    ax = axes[1, 1]
    qqplot(resid.values, line="s", ax=ax, markersize=2.5, markerfacecolor="#1D4ED8", markeredgecolor="#1D4ED8", alpha=0.75)
    for line in ax.get_lines():
        if line.get_linestyle() == "-":
            line.set_color("#DC2626")
            line.set_linewidth(1.0)
    ax.set_title("(d) Normal Q-Q Plot Residual", loc="left", pad=4, fontsize=8.5)
    ax.set_xlabel("Kuantil Teoretis")
    ax.set_ylabel("Kuantil Sampel")
    ax.grid(ls=":", alpha=0.4)

    fig.tight_layout(h_pad=1.05, w_pad=1.0)
    out_path = FIG_DIR / "gambar5_diagnostik_residual.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analisis Deret Waktu Pageviews Python 2025")
    parser.add_argument("--refresh", action="store_true", help="Unduh ulang data dari Wikimedia REST API")
    args = parser.parse_args()

    ensure_dirs()
    setup_mpl_style()

    df, source_mode = fetch_or_load_data(refresh=args.refresh)
    df = df.sort_values("date").reset_index(drop=True)

    n_raw = len(df)
    n_missing = int(df["views"].isna().sum())
    n_dup = int(df["date"].duplicated().sum())
    s = df.set_index("date")["views"].asfreq("D").astype(float)
    n_after_freq = len(s)
    n_missing_freq = int(s.isna().sum())

    q1 = float(s.quantile(0.25))
    med = float(s.quantile(0.50))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    iqr_upper = q3 + 1.5 * iqr
    iqr_lower = q1 - 1.5 * iqr
    z_scores = (s - s.mean()) / s.std()

    outliers_iqr = []
    for dt, val in s[(s > iqr_upper) | (s < iqr_lower)].items():
        outliers_iqr.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "views": int(val),
                "z_score": round(float(z_scores.loc[dt]), 2),
            }
        )

    desc_stats = {
        "n": int(len(s)),
        "start_date": s.index.min().strftime("%Y-%m-%d"),
        "end_date": s.index.max().strftime("%Y-%m-%d"),
        "mean": round(float(s.mean()), 2),
        "std": round(float(s.std(ddof=1)), 2),
        "min": int(s.min()),
        "min_date": s.idxmin().strftime("%Y-%m-%d"),
        "q1": round(q1, 2),
        "median": round(med, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "max": int(s.max()),
        "max_date": s.idxmax().strftime("%Y-%m-%d"),
        "skewness": round(float(stats.skew(s.values)), 3),
        "kurtosis_excess": round(float(stats.kurtosis(s.values)), 3),
        "iqr_upper_fence": round(iqr_upper, 2),
        "iqr_lower_fence": round(iqr_lower, 2),
        "outliers_iqr": outliers_iqr,
    }

    tmp_wd = pd.DataFrame({"views": s.values, "day_en": s.index.day_name()})
    tmp_wd["hari"] = tmp_wd["day_en"].map(DAY_MAP_ID)
    wd_grp = (
        tmp_wd.groupby("hari")["views"]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reindex(DAY_ORDER_ID)
        .reset_index()
    )
    weekday_profile = []
    for _, row in wd_grp.iterrows():
        weekday_profile.append(
            {
                "hari": row["hari"],
                "n": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
                "std": round(float(row["std"]), 2),
                "median": round(float(row["median"]), 2),
                "min": int(row["min"]),
                "max": int(row["max"]),
            }
        )

    decomp = seasonal_decompose(s, model="additive", period=7)
    seasonal_pattern_7 = {
        DAY_MAP_ID[dt.day_name()]: round(float(val), 2)
        for dt, val in decomp.seasonal.iloc[:7].items()
    }

    stationarity = {
        "level": run_stationarity_tests(s),
        "diff1": run_stationarity_tests(s.diff().dropna()),
        "seasonal_diff7": run_stationarity_tests(s.diff(7).dropna()),
        "both_d1_D1": run_stationarity_tests(s.diff().diff(7).dropna()),
    }

    acf_lvl = acf(s, nlags=28)
    pacf_lvl = pacf(s, nlags=28, method="ywm")
    s_d1 = s.diff().dropna()
    acf_d1 = acf(s_d1, nlags=28)
    pacf_d1 = pacf(s_d1, nlags=28, method="ywm")

    corr_summary = {
        "level_acf_lags": {str(k): round(float(acf_lvl[k]), 4) for k in [1, 2, 7, 14, 21, 28]},
        "level_pacf_lags": {str(k): round(float(pacf_lvl[k]), 4) for k in [1, 2, 7, 14, 21, 28]},
        "diff1_acf_lags": {str(k): round(float(acf_d1[k]), 4) for k in [1, 2, 7, 14, 21, 28]},
        "diff1_pacf_lags": {str(k): round(float(pacf_d1[k]), 4) for k in [1, 2, 7, 14, 21, 28]},
    }

    train_n = int(round(len(s) * 0.80))
    train = s.iloc[:train_n]
    test = s.iloc[train_n:]

    model_results = []
    test_preds_for_plot = {}
    best_model_fit = None
    best_ci_df = None
    best_resid_series = None

    sarima_specs = [
        ("ARIMA(1,1,1)", (1, 1, 1), (0, 0, 0, 0)),
        ("ARIMA(2,1,1)", (2, 1, 1), (0, 0, 0, 0)),
        ("SARIMA(1,1,1)(0,1,1)₇", (1, 1, 1), (0, 1, 1, 7)),
        ("SARIMA(1,1,1)(1,1,1)₇", (1, 1, 1), (1, 1, 1, 7)),
        ("SARIMA(1,1,1)(1,0,1)₇", (1, 1, 1), (1, 0, 1, 7)),
    ]

    for name, order, sorder in sarima_specs:
        fit = SARIMAX(
            train,
            order=order,
            seasonal_order=sorder,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit(disp=False, maxiter=300)
        fc_obj = fit.get_forecast(steps=len(test))
        pred = fc_obj.predicted_mean
        metrics = calc_metrics(test.values, pred.values)

        resid_eval = fit.resid.iloc[10:]
        lb = acorr_ljungbox(resid_eval, lags=[7, 14, 21, 28], return_df=True)
        lb_dict = {
            str(lag): {
                "stat": round(float(lb.loc[lag, "lb_stat"]), 4),
                "pvalue": round(float(lb.loc[lag, "lb_pvalue"]), 4),
            }
            for lag in [7, 14, 21, 28]
        }
        white_noise = all(lb.loc[lag, "lb_pvalue"] > 0.05 for lag in [7, 14, 21, 28])

        model_results.append(
            {
                "model": name,
                "family": "SARIMA" if sorder != (0, 0, 0, 0) else "ARIMA",
                "order": list(order),
                "seasonal_order": list(sorder),
                "converged": bool(fit.mle_retvals.get("converged", True)),
                "aic": round(float(fit.aic), 2),
                "bic": round(float(fit.bic), 2),
                "mape": round(metrics["mape"], 2),
                "rmse": round(metrics["rmse"], 2),
                "mae": round(metrics["mae"], 2),
                "ljung_box": lb_dict,
                "white_noise_pass": bool(white_noise),
            }
        )

        if name in ("ARIMA(1,1,1)", "SARIMA(1,1,1)(1,0,1)₇"):
            test_preds_for_plot[name] = pred.values
        if name == "SARIMA(1,1,1)(1,0,1)₇":
            best_model_fit = fit
            best_ci_df = fc_obj.conf_int(alpha=0.05)
            best_resid_series = resid_eval

    for hw_name, seas_mode in [("Holt-Winters Aditif", "add"), ("Holt-Winters Multiplikatif", "mul")]:
        hw = ExponentialSmoothing(train, trend="add", seasonal=seas_mode, seasonal_periods=7).fit(optimized=True)
        pred_hw = hw.forecast(steps=len(test))
        metrics_hw = calc_metrics(test.values, pred_hw.values)
        lb_hw = acorr_ljungbox(hw.resid, lags=[7, 14, 21, 28], return_df=True)
        lb_dict_hw = {
            str(lag): {
                "stat": round(float(lb_hw.loc[lag, "lb_stat"]), 4),
                "pvalue": round(float(lb_hw.loc[lag, "lb_pvalue"]), 4),
            }
            for lag in [7, 14, 21, 28]
        }
        white_noise_hw = all(lb_hw.loc[lag, "lb_pvalue"] > 0.05 for lag in [7, 14, 21, 28])

        model_results.append(
            {
                "model": hw_name,
                "family": "Exponential Smoothing",
                "order": None,
                "seasonal_order": [seas_mode, 7],
                "converged": True,
                "aic": round(float(hw.aic), 2),
                "bic": round(float(hw.bic), 2),
                "mape": round(metrics_hw["mape"], 2),
                "rmse": round(metrics_hw["rmse"], 2),
                "mae": round(metrics_hw["mae"], 2),
                "ljung_box": lb_dict_hw,
                "white_noise_pass": bool(white_noise_hw),
                "params_smoothing": {
                    "alpha": round(float(hw.params["smoothing_level"]), 4),
                    "beta": round(float(hw.params["smoothing_trend"]), 4),
                    "gamma": round(float(hw.params["smoothing_seasonal"]), 4),
                },
            }
        )
        if hw_name == "Holt-Winters Aditif":
            test_preds_for_plot[hw_name] = pred_hw.values

    ci_params = best_model_fit.conf_int(alpha=0.05)
    best_params = []
    for pname in best_model_fit.param_names:
        best_params.append(
            {
                "parameter": pname,
                "coef": round(float(best_model_fit.params[pname]), 4),
                "std_err": round(float(best_model_fit.bse[pname]), 4),
                "z_stat": round(float(best_model_fit.tvalues[pname]), 3),
                "p_value": round(float(best_model_fit.pvalues[pname]), 6),
                "ci_lower": round(float(ci_params.loc[pname, 0]), 4),
                "ci_upper": round(float(ci_params.loc[pname, 1]), 4),
            }
        )

    jb_stat, jb_pval = stats.jarque_bera(best_resid_series.values)
    best_diag = {
        "n_resid_eval": int(len(best_resid_series)),
        "resid_mean": round(float(best_resid_series.mean()), 2),
        "resid_std": round(float(best_resid_series.std(ddof=1)), 2),
        "jarque_bera_stat": round(float(jb_stat), 2),
        "jarque_bera_pvalue": round(float(jb_pval), 6),
        "ljung_box": [r for r in model_results if r["model"] == "SARIMA(1,1,1)(1,0,1)₇"][0]["ljung_box"],
    }

    full_fit = SARIMAX(
        s,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False, maxiter=300)
    fut_fc = full_fit.get_forecast(steps=14)
    fut_mean = fut_fc.predicted_mean
    fut_ci = fut_fc.conf_int(alpha=0.05)

    future_records = []
    for dt, val in fut_mean.items():
        future_records.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "hari": DAY_MAP_ID[dt.day_name()],
                "forecast": round(float(val), 1),
                "ci_lower": round(float(fut_ci.loc[dt, "lower views"]), 1),
                "ci_upper": round(float(fut_ci.loc[dt, "upper views"]), 1),
            }
        )
    future_df = pd.DataFrame(future_records)

    full_params = []
    full_ci_p = full_fit.conf_int(alpha=0.05)
    for pname in full_fit.param_names:
        full_params.append(
            {
                "parameter": pname,
                "coef": round(float(full_fit.params[pname]), 4),
                "std_err": round(float(full_fit.bse[pname]), 4),
                "z_stat": round(float(full_fit.tvalues[pname]), 3),
                "p_value": round(float(full_fit.pvalues[pname]), 6),
                "ci_lower": round(float(full_ci_p.loc[pname, 0]), 4),
                "ci_upper": round(float(full_ci_p.loc[pname, 1]), 4),
            }
        )

    plot_gambar1_alur()
    plot_gambar2_eksplorasi(s, train, test, decomp, wd_grp)
    plot_gambar3_acf_pacf(s, s_d1)
    plot_gambar4_peramalan(train, test, test_preds_for_plot, best_ci_df, future_df)
    plot_gambar5_diagnostik(best_resid_series)

    summary = {
        "metadata": {
            "random_seed": RANDOM_SEED,
            "source_mode": source_mode,
            "api_url": API_URL,
            "n_raw": n_raw,
            "n_missing_raw": n_missing,
            "n_duplicates": n_dup,
            "n_after_asfreq": n_after_freq,
            "n_missing_after_asfreq": n_missing_freq,
            "train_size": int(len(train)),
            "train_start": train.index.min().strftime("%Y-%m-%d"),
            "train_end": train.index.max().strftime("%Y-%m-%d"),
            "test_size": int(len(test)),
            "test_start": test.index.min().strftime("%Y-%m-%d"),
            "test_end": test.index.max().strftime("%Y-%m-%d"),
        },
        "descriptive": desc_stats,
        "weekday_profile": weekday_profile,
        "seasonal_component_7days": seasonal_pattern_7,
        "stationarity": stationarity,
        "acf_pacf": corr_summary,
        "model_comparison": model_results,
        "best_model": {
            "name": "SARIMA(1,1,1)(1,0,1)₇",
            "parameters_train": best_params,
            "diagnostics_train": best_diag,
            "parameters_full_365": full_params,
            "full_aic": round(float(full_fit.aic), 2),
            "full_bic": round(float(full_fit.bic), 2),
            "forecast_14_days_2026": future_records,
        },
    }

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] Sumber data: {source_mode} | n={n_after_freq} titik harian ({desc_stats['start_date']} s.d. {desc_stats['end_date']})")
    print(f"[OK] Statistik deskriptif: mean={desc_stats['mean']}, std={desc_stats['std']}, median={desc_stats['median']}, min={desc_stats['min']}, max={desc_stats['max']}")
    print(f"[OK] Uji Stasioneritas Level: ADF p={stationarity['level']['adf_pvalue']:.4f}, KPSS p={stationarity['level']['kpss_pvalue']:.4f}")
    print(f"[OK] Uji Stasioneritas Diff1: ADF p={stationarity['diff1']['adf_pvalue']:.4f}, KPSS p={stationarity['diff1']['kpss_pvalue']:.4f}")
    print("[OK] Perbandingan Model pada Data Uji (n=73):")
    for r in model_results:
        lb14 = r["ljung_box"]["14"]["pvalue"]
        print(f"     - {r['model']:28s} | AIC={r['aic']:7.2f} | MAPE={r['mape']:5.2f}% | RMSE={r['rmse']:6.2f} | MAE={r['mae']:6.2f} | LB14_p={lb14:.4f} | WN={r['white_noise_pass']}")
    print(f"[OK] Disimpan ke {JSON_PATH} dan 5 grafik 300 dpi di {FIG_DIR}")


if __name__ == "__main__":
    main()
