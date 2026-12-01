# Perbandingan Lima Metode Defuzzifikasi Fuzzy Mamdani untuk Evaluasi Kepuasan Pelanggan

Repositori implementasi, eksperimen komputasional, dan artefak visual penelitian **INF2509 Fuzzy Logic** yang membandingkan kinerja lima operator defuzzifikasi **Fuzzy Mamdani** (`Centroid`, `Bisector`, `MOM`, `SOM`, dan `LOM`) lintas tiga kurva fungsi keanggotaan (`trimf`, `trapmf+trimf`, dan `gaussmf`) terhadap 38.444 observasi kepuasan pelanggan.

## Penulis
**Program Studi Informatika — Universitas Islam Negeri K.H. Abdurrahman Wahid Pekalongan**
- Muhamad Faizal Kamaludin
- Moch. Fajrul Falah
- Muhammad Aji Mauliddinar
- Muhammad Rikzam Kamal (`rx@uingusdur.ac.id`, Penulis Korespondensi)

## Struktur Berkas Utama
- `fuzzyPelanggan.py` — Skrip utama eksperimen, *self-check* matematis, dan generator seluruh 15 CSV + 14 PNG (`300 dpi`).
- `Fuzzy_Mamdani_Kepuasan_Pelanggan.ipynb` — Notebook interaktif siap jalan di Google Colab maupun Jupyter lokal (sinkron dengan `fuzzyPelanggan.py`).
- `sumber dataset/customer_feedback_satisfaction.csv` — Dataset sumber (38.444 baris, 11 kolom, 0 *missing value*).
- `output_fuzzy/` — Hasil eksperimen (`15` tabel `.csv` dan `14` grafik `.png`).
- `Artikel_LogicLink_Fuzzy_Mamdani_Kepuasan_Pelanggan.docx` — Naskah artikel ilmiah (template *LogicLink*, APA Style 7).

## Ringkasan Metodologi & Hasil Utama
- **Pembagian Data:** *Stratified split* 80:20 (`random_state=42`) menjadi **30.755** data latih (digunakan untuk seleksi fitur OLS, estimasi rasio DGP non-sensor, batas kuantil, dan *Random Forest surrogate*) serta **7.689** data uji.
- **Masukan & Basis Aturan:** Tiga fitur hasil seleksi OLS dan audit bebas *target leakage* (`ProductQuality`, `ServiceQuality`, `Income`), 27 aturan pakar berbobot `2:2:1`, serta 4 himpunan keluaran terkalibrasi IKM-4 (PermenPAN-RB No. 14 Tahun 2017).
- **Progresi Kalibrasi (`Centroid`, ambang 80):**
  - *Exp 1 (uniform4 + aturan 4/6/13/4):* MAE `27,999` | Accuracy `0,4252` | ROC-AUC `0,9066`
  - *Exp 2 (IKM-4 + aturan 4/6/13/4):* MAE `15,366` | Accuracy `0,7750` | ROC-AUC `0,9060`
  - *Exp 3A (IKM-4 + aturan pakar 2/5/8/12):* MAE `10,010` (`-64,25%`) | Accuracy `0,8400` | ROC-AUC `0,9169`
- **Komparasi 3 MF × 5 Defuzzifikasi:** Pada kurva segitiga (`Exp 3A`), `Bisector` meraih Accuracy (`0,8477`) dan F1-Score (`0,8878`) tertinggi, sedangkan `Bisector + gaussmf` (`Exp 3C`) mencapai ROC-AUC tertinggi dari seluruh 15 kombinasi (`0,9228`). Pada data non-sensor (`y < 100`), `Centroid` mencatat galat terendah (`MAE 11,487`), sedangkan keunggulan agregat `LOM` (`MAE 8,402`) berasal dari *ceiling effect* 36,55% pada skor `100`.

## Cara Menjalankan

### 1. Google Colab (Disarankan)
1. Buka `Fuzzy_Mamdani_Kepuasan_Pelanggan.ipynb` di Google Colab.
2. Unggah `customer_feedback_satisfaction.csv` ke `/content/customer_feedback_satisfaction.csv`.
3. Jalankan seluruh sel berurutan (*Runtime → Run all*); pustaka `scikit-fuzzy` terpasang otomatis pada Blok 01.

### 2. Lokal (Python)
Pastikan Python 3 terpasang bersama pustaka berikut:

```bash
pip install numpy pandas scipy scikit-learn scikit-fuzzy matplotlib seaborn
```

Jalankan skrip utama untuk meregenerasi seluruh CSV dan grafik di `output_fuzzy/`:

```bash
python fuzzyPelanggan.py
```

Opsi argumen CLI yang tersedia:
```bash
python fuzzyPelanggan.py --dataset "sumber dataset/customer_feedback_satisfaction.csv" --output-dir "output_fuzzy" --show
```

## Referensi Dataset
Paliwal, J. (2024). *Customer feedback and satisfaction dataset* [Data set; lisensi Apache 2.0]. Kaggle. https://www.kaggle.com/datasets/jahnavipaliwal/customer-feedback-and-satisfaction
