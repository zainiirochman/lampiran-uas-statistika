import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
HASIL = BASE / "outputs" / "hasil_analisis.json"
URL_TMPL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
            "{access}/user/Python_(programming_language)/daily/20260101/20260114")
HEADERS = {"User-Agent": "UNESA-S2-Informatika-Research/1.0 (academic-project)"}
NAMA_MODEL = "SARIMA(1,1,1)(1,0,1)₇"
HARI = {"Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu", "Thursday": "Kamis",
        "Friday": "Jumat", "Saturday": "Sabtu", "Sunday": "Minggu"}
BULAN = {1: "Januari"}


def id_num(x, d=0):
    """Format angka gaya Indonesia: 1.234,5"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def ambil_json(url=None, path=None):
    if path:
        return json.load(open(path, encoding="utf-8"))
    import requests
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def ke_df(payload, kolom):
    rows = [{"date": pd.to_datetime(i["timestamp"][:8], format="%Y%m%d"), kolom: int(i["views"])}
            for i in payload["items"]]
    return pd.DataFrame(rows)


def metrik(aktual, prediksi):
    err = aktual - prediksi
    return {
        "mape": float(np.mean(np.abs(err / aktual)) * 100),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }


def rentang_tanggal(tgl):
    """[1,2,3,5] -> '1–3 dan 5 Januari 2026'"""
    tgl = sorted(tgl)
    if not tgl:
        return ""
    grup, mulai, prev = [], tgl[0], tgl[0]
    for t in tgl[1:]:
        if t == prev + 1:
            prev = t
            continue
        grup.append((mulai, prev)); mulai = prev = t
    grup.append((mulai, prev))
    teks = [f"{a}" if a == b else f"{a}–{b}" for a, b in grup]
    return (", ".join(teks[:-1]) + " dan " + teks[-1] if len(teks) > 1 else teks[0]) + " Januari 2026"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="file JSON aktual (format respons API Wikimedia, access=all-access)")
    ap.add_argument("--platform", action="store_true",
                    help="unduh juga rincian per platform (desktop, mobile-web, mobile-app)")
    args = ap.parse_args()

    hasil = json.load(open(HASIL, encoding="utf-8"))
    fc = pd.DataFrame(hasil["best_model"]["forecast_14_days_2026"])
    fc["date"] = pd.to_datetime(fc["date"])
    mape_uji = next(m["mape"] for m in hasil["model_comparison"] if m["model"] == NAMA_MODEL)
    kurt = hasil["descriptive"]["kurtosis_excess"]

    akt = ke_df(ambil_json(URL_TMPL.format(access="all-access"), args.json), "aktual")
    df = fc.merge(akt, on="date", how="inner").sort_values("date").reset_index(drop=True)
    if df.empty:
        raise SystemExit("Tidak ada tanggal yang cocok antara proyeksi dan data aktual.")
    n = len(df)

    m = metrik(df["aktual"].values, df["forecast"].values)
    df["galat"] = df["aktual"] - df["forecast"]
    df["ape_persen"] = (df["galat"].abs() / df["aktual"] * 100).round(2)
    df["dalam_CI95"] = (df["aktual"] >= df["ci_lower"]) & (df["aktual"] <= df["ci_upper"])
    df["posisi"] = np.where(df["aktual"] > df["ci_upper"], "di atas CI",
                            np.where(df["aktual"] < df["ci_lower"], "di bawah CI", "dalam CI"))
    n_dalam = int(df["dalam_CI95"].sum())
    cover = n_dalam / n * 100

    t_stat, p_val = stats.ttest_1samp(df["galat"], 0.0)
    h1, h2 = df.iloc[:7], df.iloc[7:]
    m1 = metrik(h1["aktual"].values, h1["forecast"].values)
    m2 = metrik(h2["aktual"].values, h2["forecast"].values) if len(h2) else None
    tgl_atas = [d.day for d in df.loc[df["posisi"] == "di atas CI", "date"]]
    tgl_bawah = [d.day for d in df.loc[df["posisi"] == "di bawah CI", "date"]]
    weekend = df[df["date"].dt.dayofweek >= 5]
    mape_weekend = metrik(weekend["aktual"].values, weekend["forecast"].values)["mape"] if len(weekend) else np.nan
    mape_weekday = metrik(df[df["date"].dt.dayofweek < 5]["aktual"].values,
                          df[df["date"].dt.dayofweek < 5]["forecast"].values)["mape"]

    pd.set_option("display.width", 160)
    tampil = df[["date", "hari", "forecast", "ci_lower", "ci_upper", "aktual", "galat", "ape_persen", "posisi"]]
    print(tampil.to_string(index=False))
    print(f"\nn = {n} hari")
    print(f"MAPE = {m['mape']:.2f}% | RMSE = {m['rmse']:.2f} | MAE = {m['mae']:.2f}")
    print(f"Bias rata-rata (aktual - proyeksi) = {m['bias']:+.1f} | uji-t H0: bias=0 -> t={t_stat:.3f}, p={p_val:.4f}")
    print(f"Cakupan CI 95% = {cover:.1f}% ({n_dalam}/{n} hari)")
    print(f"MAPE hari 1-7 = {m1['mape']:.2f}% | hari 8-{n} = {m2['mape']:.2f}%" if m2 else "")
    print(f"MAPE hari kerja = {mape_weekday:.2f}% | akhir pekan = {mape_weekend:.2f}%")
    print(f"Di atas CI: {tgl_atas} | di bawah CI: {tgl_bawah}")
    print(f"MAPE data uji (SARIMA, dari hasil_analisis.json) = {mape_uji}%")

    plat = None
    if args.platform:
        plat = df[["date"]].copy()
        for acc in ["desktop", "mobile-web", "mobile-app"]:
            try:
                d = ke_df(ambil_json(URL_TMPL.format(access=acc)), acc)
                plat = plat.merge(d, on="date", how="left")
            except Exception as e:
                print(f"[peringatan] gagal mengambil {acc}: {e}")
        print("\nRincian per platform (user):")
        print(plat.to_string(index=False))
        plat.to_csv(BASE / "outputs" / "validasi_jan2026_platform.csv", index=False)

    (BASE / "outputs").mkdir(exist_ok=True)
    (BASE / "figures").mkdir(exist_ok=True)
    df.to_csv(BASE / "outputs" / "validasi_jan2026.csv", index=False)
    ringkas = {
        "n": n, "mape": round(m["mape"], 2), "rmse": round(m["rmse"], 2), "mae": round(m["mae"], 2),
        "bias": round(m["bias"], 1), "t": round(float(t_stat), 3), "p": round(float(p_val), 4),
        "cakupan_persen": round(cover, 1), "n_dalam_ci": n_dalam,
        "mape_hari_1_7": round(m1["mape"], 2), "mape_hari_8_dst": round(m2["mape"], 2) if m2 else None,
        "mape_hari_kerja": round(mape_weekday, 2), "mape_akhir_pekan": round(float(mape_weekend), 2),
        "tanggal_di_atas_ci": tgl_atas, "tanggal_di_bawah_ci": tgl_bawah,
        "mape_data_uji_sarima": mape_uji, "kurtosis_berlebih": kurt,
    }
    json.dump(ringkas, open(BASE / "outputs" / "validasi_ringkasan.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    ax.fill_between(df["date"], df["ci_lower"], df["ci_upper"], color="#BFDBFE", alpha=0.6, label="CI 95% proyeksi")
    ax.plot(df["date"], df["forecast"], color="#1D4ED8", marker="o", ms=3, label="Proyeksi")
    ax.plot(df["date"], df["aktual"], color="#B91C1C", marker="s", ms=3, label="Aktual")
    luar_ci = df[~df["dalam_CI95"]]
    ax.scatter(luar_ci["date"], luar_ci["aktual"], s=60, facecolors="none", edgecolors="#B91C1C",
               linewidths=1.2, label="Aktual di luar CI")
    ax.set_ylabel("Kunjungan / hari")
    ax.set_title("Validasi proyeksi 1–14 Januari 2026 terhadap data aktual")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(BASE / "figures" / "gambar6_validasi_jan2026.png")
    print("\nDisimpan: outputs/validasi_jan2026.csv, validasi_ringkasan.json, narasi_validasi.txt, "
          "figures/gambar6_validasi_jan2026.png")


if __name__ == "__main__":
    main()