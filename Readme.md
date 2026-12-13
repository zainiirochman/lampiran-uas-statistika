# Instrumen Penelitian & Deskripsi Sumber Data Deret Waktu

**Project UAS – Analisis Statistik Terapan Bidang Informatika**  
**Metode:** Analisis Deret Waktu (_Time Series_)  
**Kelompok:** Kelompok 4 Deret Waktu (Kelas A S2 Informatika)  
**Anggota:**

1. Muhammad Zaini Rochman (`26051905037`)
2. Hendra Cahyo Setiawan (`26051905039`)

**Mata Kuliah:** Statistika dan Probabilitas
**Dosen Pengampu:** Dr. Wiyli Yustanti, S.Si., M.Kom.  
**Program Studi:** S2 Informatika, Fakultas Teknik, Universitas Negeri Surabaya

---

## 1. Deskripsi Sumber Data

| Atribut                        | Spesifikasi                                                                                                                                          |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Penyedia Data**              | Wikimedia Foundation (Wikimedia Analytics / Pageviews API)                                                                                           |
| **Endpoint Resmi**             | `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/Python_(programming_language)/daily/20250101/20251231` |
| **Lisensi Data**               | Terbuka / CC0 1.0 Public Domain Dedication (Wikimedia REST API Telemetry)                                                                            |
| **Proyek & Artikel**           | `en.wikipedia` — Artikel `Python_(programming_language)`                                                                                             |
| **Filter Platform (`access`)** | `all-access` (agregasi desktop, mobile-web, dan mobile-app)                                                                                          |
| **Filter Agen (`agent`)**      | `user` (lalu lintas pengguna manusia; _bot_, _crawler_, dan _automated spider_ dikecualikan secara otomatis oleh penyedia API)                       |
| **Periode Pengamatan**         | 1 Januari 2025 – 31 Desember 2025 (1 tahun kalender penuh)                                                                                           |
| **Interval Pengamatan**        | Harian (_daily_), konsisten tanpa celah tanggal ($n = 365$ titik waktu)                                                                              |
| **File Dataset Lampiran**      | `wikimedia_python_pageviews_2025.csv` dan `wikimedia_python_pageviews_2025.xlsx`                                                                     |

---

## 2. Struktur Kolom Dataset

Dataset disimpan dalam format CSV UTF-8 (`wikimedia_python_pageviews_2025.csv`) dan Excel (`wikimedia_python_pageviews_2025.xlsx`, sheet `Data_Deret_Waktu` dan `Metadata_Sumber_Data`) dengan struktur kolom sebagai berikut:

| Nama Kolom | Tipe Data                | Deskripsi Operasional                                                                    |
| ---------- | ------------------------ | ---------------------------------------------------------------------------------------- |
| `date`     | `YYYY-MM-DD` (Date)      | Tanggal pencatatan trafik harian berurutan waktu                                         |
| `views`    | Integer (kunjungan/hari) | Total permintaan akses halaman (_pageviews_) oleh pengguna manusia pada tanggal tersebut |
| `article`  | String                   | Pengidentifikasi halaman target (`Python_(programming_language)`)                        |
| `project`  | String                   | Domain proyek Wikimedia (`en.wikipedia`)                                                 |
| `access`   | String                   | Cakupan kanal akses (`all-access`)                                                       |
| `agent`    | String                   | Kategori agen pengakses (`user`)                                                         |

---

## 3. Protokol Pembersihan, Pemisahan Data, dan Reproduksibilitas

1. **Validasi & Pembersihan Data**:
   - Pengurutan kronologis berdasarkan indeks tanggal `date` dengan frekuensi eksplisit `.asfreq("D")`.
   - Pemeriksaan nilai hilang (_missing values_): ditemukan **0** nilai hilang.
   - Pemeriksaan duplikat tanggal: ditemukan **0** baris duplikat.
   - Identifikasi pencilan (_outliers_) dengan metode IQR ($Q_3 + 1,5 \times \text{IQR} = 6.133$) dan $Z$-score: teridentifikasi 3 titik ekstrem, yakni `2025-02-05` (6.140 kunjungan, $Z = 2,03$), `2025-06-06` (15.718 kunjungan, $Z = 11,29$), dan `2025-06-07` (7.883 kunjungan, $Z = 3,72$). Seluruh pengamatan dipertahankan karena merepresentasikan lonjakan trafik aktual (_real-world traffic surge_) yang penting untuk menguji ketahanan model dalam perencanaan kapasitas web.
2. **Pembagian Data Latih dan Data Uji**:
   - Dilakukan secara **kronologis 80:20** tanpa pengacakan urutan waktu (_no shuffling_):
     - **Data Latih (_Training_)**: 292 hari (`2025-01-01` s.d. `2025-10-19`)
     - **Data Uji (_Testing_)**: 73 hari (`2025-10-20` s.d. `2025-12-31`)
3. **Ketentuan Reproduksibilitas**:
   - `RANDOM_SEED = 42` (`np.random.seed(42)`).
   - Versi paket tercantum pada `requirements.txt`.
   - Menjalankan ulang script:
     ```bash
     python3 scripts/analisis_deret_waktu.py
     ```
     akan membaca `data/wikimedia_python_pageviews_2025.csv` (atau tambahkan `--refresh` untuk menarik ulang dari API Wikimedia) dan menghasilkan nilai identik di `outputs/hasil_analisis.json` serta 5 grafik 300 dpi di `figures/`.
   - Menjalankan ulang script:
     ```bash
     python3 scripts/validasi_proyeksi_jan2026.py
     ```
     mengakses data 2026 dari API dan menjalankan validasi proyeksi 14 hari terhadap data aktual 1 - 14 Januari 2026
