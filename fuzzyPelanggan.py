"""
Sistem Inferensi Fuzzy Mamdani & Komparasi 5 Metode Defuzzifikasi
untuk Analisis Tingkat Kepuasan Pelanggan (Sesuai Materi INF2509 Pertemuan 9-14).

Dataset : customer_feedback_satisfaction.csv (Kaggle - Jahnavi Paliwal)
Cakupan :
  1. Audit dataset & target leakage (ANOVA 1-arah, korelasi, OLS 2-5 fitur, DGP <100)
  2. Stratified split 80:20 (train=30.755, test=7.689; Actual = SatisfactionScore >= 80)
  3. Progresi 3 eksperimen terkontrol ceteris paribus pada thr=80.0 (4-MF output)
  4. Komparasi 3 kurva MF (trimf, trapmf+trimf, gaussmf) x 5 metode defuzzifikasi
  5. Analisis efisiensi & latensi komputasi antar-5 metode defuzzifikasi Mamdani
  6. Analisis terstratifikasi ceiling effect (y==100 vs y<100), diagnostik MOM==LOM,
     rule pruning (27/27), stabilitas lintas negara, RF feature importance, top-5 error
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Konfigurasi global dan konstanta domain
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "sumber dataset" / "customer_feedback_satisfaction.csv"
OUTPUT_DIR = BASE_DIR / "output_fuzzy"

ACTUAL_SATISFACTION_THRESHOLD = 80.0
PRED_THRESHOLD = 80.0  # Konstan ceteris paribus untuk Exp 1-3 & evaluasi utama
SENSITIVITY_THRESHOLDS = [65, 70, 75, 80, 85]

INPUT_LABELS = ["Rendah", "Sedang", "Tinggi"]
OUTPUT_LABELS = ["Tidak Puas", "Kurang Puas", "Puas", "Sangat Puas"]
DEFUZZ_METHODS = {
    "Centroid": "centroid",
    "Bisector": "bisector",
    "MOM": "mom",
    "SOM": "som",
    "LOM": "lom",
}

# Semesta pembicaraan (linspace untuk hindari error endpoint float pada 1..10)
U_PQ = np.linspace(1.0, 10.0, 91)
U_SQ = np.linspace(1.0, 10.0, 91)
U_INC = np.arange(30000.0, 120001.0, 500.0)
U_SAT = np.arange(0.0, 101.0, 1.0)

EXPECTED_CSVS = [
    "tabel_01_audit_kategorikal_anova.csv",
    "tabel_02_korelasi_ols_dgp.csv",
    "tabel_03_27_rule_base.csv",
    "tabel_04_progresi_3_eksperimen.csv",
    "tabel_05_komparasi_3mf_x_5defuzz.csv",
    "tabel_06_efisiensi_latensi_5_defuzzifikasi.csv",
    "tabel_07_analisis_ceiling_effect.csv",
    "tabel_08_sensitivitas_threshold.csv",
    "tabel_09_statistik_skor_defuzzifikasi.csv",
    "tabel_10_korelasi_antar_metode.csv",
    "tabel_11_stabilitas_lintas_negara.csv",
    "tabel_12_rf_feature_importance.csv",
    "tabel_13_top5_kasus_gagal.csv",
    "tabel_14_uji_satu_kasus_transisi.csv",
    "hasil_prediksi_data_uji.csv",
]

EXPECTED_PNGS = [
    "01_distribusi_target_dan_korelasi.png",
    "02_mf_exp3a_trimf.png",
    "03_mf_perbandingan_3_kurva.png",
    "04_uji_satu_kasus_5_metode.png",
    "05_progresi_3_eksperimen.png",
    "06_metrik_per_metode.png",
    "07_metrik_per_kategori.png",
    "08_confusion_matrix_5_metode.png",
    "09_boxplot_distribusi_skor.png",
    "10_scatter_aktual_vs_prediksi_dan_residual.png",
    "11_3d_control_surface.png",
    "12_heatmap_korelasi_antar_metode.png",
    "13_sensitivitas_threshold_f1.png",
    "14_efisiensi_latensi_5_defuzzifikasi.png",
]


# Definisi fungsi keanggotaan (3 kurva) dan matriks 27 aturan
def build_mf_set(mf_type: str = "trimf", output_scheme: str = "ikm4") -> dict[str, dict[str, np.ndarray]]:
    """Membangun himpunan MF input & output bebas dead zone."""
    if output_scheme not in ("ikm4", "uniform4"):
        raise ValueError(f"output_scheme tidak dikenal: {output_scheme}")
    if mf_type != "trimf" and output_scheme != "ikm4":
        raise ValueError(f"output_scheme '{output_scheme}' hanya didukung untuk mf_type='trimf'")

    if mf_type == "trimf":
        pq = {
            "Rendah": fuzz.trimf(U_PQ, [1.0, 1.0, 5.0]),
            "Sedang": fuzz.trimf(U_PQ, [3.0, 5.5, 8.0]),
            "Tinggi": fuzz.trimf(U_PQ, [6.0, 10.0, 10.0]),
        }
        sq = {
            "Rendah": fuzz.trimf(U_SQ, [1.0, 1.0, 5.0]),
            "Sedang": fuzz.trimf(U_SQ, [3.0, 5.5, 8.0]),
            "Tinggi": fuzz.trimf(U_SQ, [6.0, 10.0, 10.0]),
        }
        inc = {
            "Rendah": fuzz.trimf(U_INC, [30000.0, 30000.0, 75000.0]),
            "Sedang": fuzz.trimf(U_INC, [45000.0, 75000.0, 105000.0]),
            "Tinggi": fuzz.trimf(U_INC, [75000.0, 120000.0, 120000.0]),
        }
        if output_scheme == "uniform4":
            sat = {
                "Tidak Puas": fuzz.trimf(U_SAT, [0.0, 0.0, 35.0]),
                "Kurang Puas": fuzz.trimf(U_SAT, [15.0, 40.0, 65.0]),
                "Puas": fuzz.trimf(U_SAT, [45.0, 70.0, 95.0]),
                "Sangat Puas": fuzz.trimf(U_SAT, [75.0, 100.0, 100.0]),
            }
        else:
            # Kalibrasi 4 mutu IKM PermenPAN-RB No. 14/2017 (D:<65, C:65-76.6, B:76.6-88.3, A:>=88.3)
            sat = {
                "Tidak Puas": fuzz.trimf(U_SAT, [0.0, 0.0, 65.0]),
                "Kurang Puas": fuzz.trimf(U_SAT, [55.0, 70.0, 82.0]),
                "Puas": fuzz.trimf(U_SAT, [74.0, 85.0, 96.0]),
                "Sangat Puas": fuzz.trimf(U_SAT, [86.0, 100.0, 100.0]),
            }
    elif mf_type == "trapmf+trimf":
        pq = {
            "Rendah": fuzz.trapmf(U_PQ, [1.0, 1.0, 2.5, 5.0]),
            "Sedang": fuzz.trimf(U_PQ, [3.0, 5.5, 8.0]),
            "Tinggi": fuzz.trapmf(U_PQ, [6.0, 8.5, 10.0, 10.0]),
        }
        sq = {
            "Rendah": fuzz.trapmf(U_SQ, [1.0, 1.0, 2.5, 5.0]),
            "Sedang": fuzz.trimf(U_SQ, [3.0, 5.5, 8.0]),
            "Tinggi": fuzz.trapmf(U_SQ, [6.0, 8.5, 10.0, 10.0]),
        }
        inc = {
            "Rendah": fuzz.trapmf(U_INC, [30000.0, 30000.0, 45000.0, 75000.0]),
            "Sedang": fuzz.trimf(U_INC, [45000.0, 75000.0, 105000.0]),
            "Tinggi": fuzz.trapmf(U_INC, [75000.0, 105000.0, 120000.0, 120000.0]),
        }
        sat = {
            "Tidak Puas": fuzz.trapmf(U_SAT, [0.0, 0.0, 45.0, 65.0]),
            "Kurang Puas": fuzz.trimf(U_SAT, [55.0, 70.0, 82.0]),
            "Puas": fuzz.trimf(U_SAT, [74.0, 85.0, 96.0]),
            "Sangat Puas": fuzz.trapmf(U_SAT, [86.0, 94.0, 100.0, 100.0]),
        }
    elif mf_type == "gaussmf":
        pq = {
            "Rendah": fuzz.gaussmf(U_PQ, 1.0, 1.8),
            "Sedang": fuzz.gaussmf(U_PQ, 5.5, 1.5),
            "Tinggi": fuzz.gaussmf(U_PQ, 10.0, 1.8),
        }
        sq = {
            "Rendah": fuzz.gaussmf(U_SQ, 1.0, 1.8),
            "Sedang": fuzz.gaussmf(U_SQ, 5.5, 1.5),
            "Tinggi": fuzz.gaussmf(U_SQ, 10.0, 1.8),
        }
        inc = {
            "Rendah": fuzz.gaussmf(U_INC, 30000.0, 18000.0),
            "Sedang": fuzz.gaussmf(U_INC, 75000.0, 15000.0),
            "Tinggi": fuzz.gaussmf(U_INC, 120000.0, 18000.0),
        }
        sat = {
            "Tidak Puas": fuzz.gaussmf(U_SAT, 0.0, 26.0),
            "Kurang Puas": fuzz.gaussmf(U_SAT, 70.0, 6.0),
            "Puas": fuzz.gaussmf(U_SAT, 85.0, 5.5),
            "Sangat Puas": fuzz.gaussmf(U_SAT, 100.0, 6.5),
        }
    else:
        raise ValueError(f"mf_type tidak dikenal: {mf_type}")

    return {"pq": pq, "sq": sq, "inc": inc, "sat": sat}


def build_rule_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Menyusun matriks aturan seragam (Exp 1-2: 4/6/13/4) dan bobot pakar (Exp 3: 2/5/8/12)."""
    rule_uniform = np.zeros((3, 3, 3), dtype=int)
    rule_expert = np.zeros((3, 3, 3), dtype=int)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                s_uni = i + j + k
                rule_uniform[i, j, k] = 0 if s_uni <= 1 else (1 if s_uni == 2 else (2 if s_uni <= 4 else 3))
                s_exp = 2 * i + 2 * j + k
                rule_expert[i, j, k] = 0 if s_exp <= 1 else (1 if s_exp <= 3 else (2 if s_exp <= 5 else 3))
    return rule_uniform, rule_expert


RULE_MATRIX_UNIFORM, RULE_MATRIX_EXPERT = build_rule_matrices()
MF_EXP1 = build_mf_set("trimf", "uniform4")
MF_TRIMF = build_mf_set("trimf", "ikm4")
MF_TRAPMF = build_mf_set("trapmf+trimf", "ikm4")
MF_GAUSSMF = build_mf_set("gaussmf", "ikm4")


# Mesin inferensi Fuzzy Mamdani (MIN-MAX) dan 5 metode defuzzifikasi
def _fuzzify_arrays(
    pq_arr: np.ndarray,
    sq_arr: np.ndarray,
    inc_arr: np.ndarray,
    mf_set: dict[str, dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuzzifikasi batch dengan perlindungan np.clip pada batas domain semesta."""
    pq_c = np.clip(np.asarray(pq_arr, dtype=float), U_PQ[0], U_PQ[-1])
    sq_c = np.clip(np.asarray(sq_arr, dtype=float), U_SQ[0], U_SQ[-1])
    inc_c = np.clip(np.asarray(inc_arr, dtype=float), U_INC[0], U_INC[-1])
    pq_mu = np.column_stack([fuzz.interp_membership(U_PQ, mf_set["pq"][l], pq_c) for l in INPUT_LABELS])
    sq_mu = np.column_stack([fuzz.interp_membership(U_SQ, mf_set["sq"][l], sq_c) for l in INPUT_LABELS])
    inc_mu = np.column_stack([fuzz.interp_membership(U_INC, mf_set["inc"][l], inc_c) for l in INPUT_LABELS])
    return pq_mu, sq_mu, inc_mu


def mamdani_inference_single(
    product_quality: float,
    service_quality: float,
    income: float,
    mf_set: dict[str, dict[str, np.ndarray]] = MF_TRIMF,
    rule_matrix: np.ndarray = RULE_MATRIX_EXPERT,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Inferensi Mamdani 1 observasi (AND=MIN, implikasi=MIN, agregasi=MAX) beserta log aturan aktif."""
    pq_mu, sq_mu, inc_mu = _fuzzify_arrays(
        np.array([product_quality]), np.array([service_quality]), np.array([income]), mf_set
    )
    aggregated = np.zeros(len(U_SAT), dtype=float)
    active_rules: list[dict[str, object]] = []
    rule_no = 0

    for i in range(3):
        for j in range(3):
            for k in range(3):
                rule_no += 1
                alpha = float(min(pq_mu[0, i], sq_mu[0, j], inc_mu[0, k]))
                if alpha <= 0.0:
                    continue
                out_name = OUTPUT_LABELS[rule_matrix[i, j, k]]
                clipped = np.fmin(alpha, mf_set["sat"][out_name])
                aggregated = np.fmax(aggregated, clipped)
                active_rules.append({
                    "Rule": f"R{rule_no}",
                    "ProductQuality": INPUT_LABELS[i],
                    "ServiceQuality": INPUT_LABELS[j],
                    "Income": INPUT_LABELS[k],
                    "Consequent": out_name,
                    "FiringStrength": round(alpha, 4),
                })

    if aggregated.max() <= 0.0:
        raise ValueError("Tidak ada aturan fuzzy yang aktif.")
    return aggregated, active_rules


def compare_defuzzification(aggregated: np.ndarray) -> dict[str, float]:
    """Menghitung skor crisp dari kurva agregasi untuk 5 metode defuzzifikasi via scikit-fuzzy."""
    return {
        name: float(fuzz.defuzz(U_SAT, aggregated, method))
        for name, method in DEFUZZ_METHODS.items()
    }


def defuzz_batch_vectorized(x: np.ndarray, mfx: np.ndarray, method: str) -> np.ndarray:
    """
    Defuzzifikasi batch ter-vektorisasi NumPy yang identik secara matematis
    dengan `skfuzzy.defuzz` (integrasi piecewise-linear eksak untuk centroid/bisector).
    """
    if method == "centroid":
        x0, x1 = x[:-1], x[1:]
        dx = x1 - x0
        y0, y1 = mfx[:, :-1], mfx[:, 1:]
        area = 0.5 * dx * (y0 + y1)
        moment = (dx / 6.0) * (y0 * (2.0 * x0 + x1) + y1 * (x0 + 2.0 * x1))
        total_area = area.sum(axis=1)
        if np.any(total_area <= 0.0):
            raise ValueError("Total area fungsi keanggotaan nol pada centroid.")
        return moment.sum(axis=1) / total_area

    if method == "bisector":
        x0, x1 = x[:-1], x[1:]
        dx = x1 - x0
        y0, y1 = mfx[:, :-1], mfx[:, 1:]
        seg_area = 0.5 * dx * (y0 + y1)
        cum = np.cumsum(seg_area, axis=1)
        total_area = cum[:, -1]
        if np.any(total_area <= 0.0):
            raise ValueError("Total area fungsi keanggotaan nol pada bisector.")
        half = total_area * 0.5
        idx = np.argmax(cum >= half[:, None], axis=1)
        rows = np.arange(len(mfx))
        prev_cum = np.where(idx > 0, cum[rows, np.maximum(idx - 1, 0)], 0.0)
        rem = np.maximum(half - prev_cum, 0.0)
        a_y0 = y0[rows, idx]
        a_y1 = y1[rows, idx]
        a_dx = dx[idx]
        a_x0 = x0[idx]
        slope = (a_y1 - a_y0) / a_dx
        linear_mask = np.abs(slope) < 1e-12
        safe_y0 = np.where(a_y0 > 0.0, a_y0, 1.0)
        safe_slope = np.where(linear_mask, 1.0, slope)
        disc = np.maximum(a_y0 ** 2 + 2.0 * slope * rem, 0.0)
        t = np.where(
            linear_mask,
            np.where(a_y0 > 0.0, rem / safe_y0, 0.0),
            (-a_y0 + np.sqrt(disc)) / safe_slope,
        )
        return a_x0 + t

    mx = mfx.max(axis=1, keepdims=True)
    if np.any(mx <= 0.0):
        raise ValueError(f"Maksimum fungsi keanggotaan nol pada metode {method}.")
    is_max = mfx == mx
    if method == "mom":
        return (is_max * x[None, :]).sum(axis=1) / is_max.sum(axis=1)
    if method == "som":
        return x[np.argmax(is_max, axis=1)]
    if method == "lom":
        return x[len(x) - 1 - np.argmax(is_max[:, ::-1], axis=1)]
    raise ValueError(f"Metode defuzzifikasi tidak dikenal: {method}")


def benchmark_latency_ms(fn, repeats: int = 5) -> float:
    """Mengukur median waktu eksekusi end-to-end (ms) setelah 1 kali warm-up."""
    fn()
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(timings))


def _mamdani_aggregate(
    pq_arr: np.ndarray,
    sq_arr: np.ndarray,
    inc_arr: np.ndarray,
    mf_set: dict[str, dict[str, np.ndarray]],
    rule_matrix: np.ndarray,
    count_rules: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Tahap fuzzifikasi, evaluasi 27 aturan, implikasi MIN, dan agregasi MAX Mamdani."""
    n = len(pq_arr)
    pq_mu, sq_mu, inc_mu = _fuzzify_arrays(pq_arr, sq_arr, inc_arr, mf_set)
    alphas_out = np.zeros((n, len(OUTPUT_LABELS)), dtype=float)
    rule_counts = np.zeros((3, 3, 3), dtype=int) if count_rules else None

    for i in range(3):
        for j in range(3):
            m_ij = np.minimum(pq_mu[:, i], sq_mu[:, j])
            for k in range(3):
                a = np.minimum(m_ij, inc_mu[:, k])
                if rule_counts is not None:
                    rule_counts[i, j, k] = int(np.count_nonzero(a > 0.0))
                out_idx = rule_matrix[i, j, k]
                alphas_out[:, out_idx] = np.maximum(alphas_out[:, out_idx], a)

    sat_stack = np.vstack([mf_set["sat"][lbl] for lbl in OUTPUT_LABELS])
    agg = np.max(np.minimum(alphas_out[:, :, None], sat_stack[None, :, :]), axis=1)
    if np.any(agg.max(axis=1) <= 0.0):
        raise ValueError("Terdapat baris uji tanpa aturan fuzzy yang aktif.")
    return agg, rule_counts


def mamdani_batch_predict(
    df_in: pd.DataFrame,
    mf_set: dict[str, dict[str, np.ndarray]],
    rule_matrix: np.ndarray,
    methods: tuple[str, ...] = ("Centroid", "Bisector", "MOM", "SOM", "LOM"),
    benchmark_repeats: int = 5,
) -> tuple[dict[str, np.ndarray], dict[str, float], np.ndarray]:
    """
    Inferensi Mamdani massal ter-vektorisasi NumPy (identik <1e-12 dengan skfuzzy.defuzz)
    beserta audit frekuensi aktif 27 aturan dan benchmark latensi apples-to-apples (median).
    """
    pq_arr = df_in["ProductQuality"].to_numpy(dtype=float)
    sq_arr = df_in["ServiceQuality"].to_numpy(dtype=float)
    inc_arr = df_in["Income"].to_numpy(dtype=float)

    agg, rule_counts = _mamdani_aggregate(pq_arr, sq_arr, inc_arr, mf_set, rule_matrix, count_rules=True)
    assert rule_counts is not None

    preds: dict[str, np.ndarray] = {}
    latencies_ms: dict[str, float] = {}
    for name in methods:
        sk_method = DEFUZZ_METHODS[name]
        preds[name] = defuzz_batch_vectorized(U_SAT, agg, sk_method)
        if benchmark_repeats > 0:
            latencies_ms[name] = benchmark_latency_ms(
                lambda sm=sk_method: defuzz_batch_vectorized(
                    U_SAT,
                    _mamdani_aggregate(pq_arr, sq_arr, inc_arr, mf_set, rule_matrix, count_rules=False)[0],
                    sm,
                ),
                repeats=benchmark_repeats,
            )
        else:
            latencies_ms[name] = 0.0

    return preds, latencies_ms, rule_counts


# Evaluasi metrik regresi, residual, dan klasifikasi
def compute_full_metrics(
    y_cont: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    thr: float = PRED_THRESHOLD,
) -> dict[str, float | int]:
    """Menghitung metrik regresi, residual, dan klasifikasi lengkap (termasuk TP/TN/FP/FN)."""
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    residual = y_cont - y_score  # Definisi Pertemuan 11 Slide 5: Residual = Aktual - Prediksi
    nonzero = np.abs(y_cont) > 1e-8
    mape = float(np.mean(np.abs(residual[nonzero] / y_cont[nonzero])) * 100.0) if np.any(nonzero) else float("nan")
    pearson_r = float(np.corrcoef(y_cont, y_score)[0, 1]) if np.std(y_score) > 0 else 0.0
    score_stable = np.round(y_score, 10)  # Hindari tie-breaking palsu akibat noise float ~1e-14
    spearman_rho = float(stats.spearmanr(y_cont, score_stable).statistic) if np.std(score_stable) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, score_stable / 100.0)) if len(np.unique(y_true)) == 2 else float("nan")

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": roc_auc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "MAE": float(mean_absolute_error(y_cont, y_score)),
        "RMSE": float(root_mean_squared_error(y_cont, y_score)),
        "MAPE": mape,
        "Pearson_r": pearson_r,
        "Spearman_rho": spearman_rho,
        "MeanResidual": float(np.mean(residual)),
        "MedianResidual": float(np.median(residual)),
        "StdResidual": float(np.std(residual)),
    }


def build_rule_table(rule_counts_exp3: np.ndarray | None = None) -> pd.DataFrame:
    """Menyusun tabel 27 aturan IF-THEN (Exp 1/2 seragam, Exp 3 pakar, frekuensi aktif)."""
    rows = []
    rule_no = 0
    for i, pq_lbl in enumerate(INPUT_LABELS):
        for j, sq_lbl in enumerate(INPUT_LABELS):
            for k, inc_lbl in enumerate(INPUT_LABELS):
                rule_no += 1
                row = {
                    "No": f"R{rule_no}",
                    "ProductQuality": pq_lbl,
                    "ServiceQuality": sq_lbl,
                    "Income": inc_lbl,
                    "Skor_Seragam": i + j + k,
                    "Konsekuen_Exp1_Exp2": OUTPUT_LABELS[RULE_MATRIX_UNIFORM[i, j, k]],
                    "Skor_Pakar_221": 2 * i + 2 * j + k,
                    "Konsekuen_Exp3_Pakar": OUTPUT_LABELS[RULE_MATRIX_EXPERT[i, j, k]],
                }
                if rule_counts_exp3 is not None:
                    row["Frekuensi_Aktif_Test"] = int(rule_counts_exp3[i, j, k])
                    row["Status_Pruning"] = "Pertahankan" if rule_counts_exp3[i, j, k] > 0 else "Kandidat Pangkas"
                rows.append(row)
    return pd.DataFrame(rows)


# Uji invarian matematis berbasis assert
def run_self_checks() -> None:
    """Verifikasi invarian matematis seluruh 3 kurva MF, 27 aturan, monotonisitas, dan proteksi clip."""
    # 1. Cek bebas dead zone pada seluruh semesta input & output untuk 4 paket MF
    mf_configs = [
        ("Exp1_uniform4", MF_EXP1),
        ("Exp3A_trimf", MF_TRIMF),
        ("Exp3B_trapmf+trimf", MF_TRAPMF),
        ("Exp3C_gaussmf", MF_GAUSSMF),
    ]
    for cfg_name, mf_set in mf_configs:
        for var_name, key in [("PQ", "pq"), ("SQ", "sq"), ("Income", "inc"), ("Satisfaction", "sat")]:
            stacked = np.vstack(list(mf_set[key].values()))
            assert stacked.max(axis=0).min() > 0.0, f"Dead zone terdeteksi pada {cfg_name}:{var_name}"

    # 2. Cek distribusi eksak 27 aturan: Uniform = 4/6/13/4, Pakar = 2/5/8/12
    assert RULE_MATRIX_UNIFORM.shape == (3, 3, 3)
    assert RULE_MATRIX_EXPERT.shape == (3, 3, 3)
    uni_counts = [int((RULE_MATRIX_UNIFORM == c).sum()) for c in range(4)]
    exp_counts = [int((RULE_MATRIX_EXPERT == c).sum()) for c in range(4)]
    assert uni_counts == [4, 6, 13, 4], f"Distribusi aturan seragam salah: {uni_counts}"
    assert exp_counts == [2, 5, 8, 12], f"Distribusi aturan pakar salah: {exp_counts}"

    # 3. Cek monotonisitas (terburuk < terbaik) & invarian SOM <= MOM <= LOM pada semua 3 kurva MF
    for cfg_name, mf_set in [("trimf", MF_TRIMF), ("trapmf+trimf", MF_TRAPMF), ("gaussmf", MF_GAUSSMF)]:
        low_agg, _ = mamdani_inference_single(1.0, 1.0, 35000.0, mf_set, RULE_MATRIX_EXPERT)
        mid_agg, _ = mamdani_inference_single(5.5, 5.5, 75000.0, mf_set, RULE_MATRIX_EXPERT)
        high_agg, _ = mamdani_inference_single(10.0, 10.0, 115000.0, mf_set, RULE_MATRIX_EXPERT)
        low_res = compare_defuzzification(low_agg)
        mid_res = compare_defuzzification(mid_agg)
        high_res = compare_defuzzification(high_agg)
        for res in (low_res, mid_res, high_res):
            assert res["SOM"] <= res["MOM"] + 1e-9 <= res["LOM"] + 2e-9, f"Invarian SOM<=MOM<=LOM gagal ({cfg_name})"
            for val in res.values():
                assert 0.0 <= val <= 100.0, f"Output di luar [0,100] ({cfg_name}): {val}"
        for m in DEFUZZ_METHODS:
            assert low_res[m] < high_res[m], f"Monotonisitas gagal pada {cfg_name}:{m}"

    # 3b. Cek invarian SOM <= MOM <= LOM menyeluruh pada grid 3D (19x19x19 = 6.859 titik) Exp 3A
    g_pq = np.linspace(1.0, 10.0, 19)
    g_sq = np.linspace(1.0, 10.0, 19)
    g_inc = np.arange(30000.0, 120001.0, 5000.0)
    mesh = np.array(np.meshgrid(g_pq, g_sq, g_inc, indexing="ij")).reshape(3, -1).T
    grid_df = pd.DataFrame(mesh, columns=["ProductQuality", "ServiceQuality", "Income"])
    grid_preds, _, _ = mamdani_batch_predict(
        grid_df, MF_TRIMF, RULE_MATRIX_EXPERT, ("Centroid", "SOM", "MOM", "LOM"), benchmark_repeats=0
    )
    assert np.all(grid_preds["SOM"] <= grid_preds["MOM"] + 1e-9)
    assert np.all(grid_preds["MOM"] <= grid_preds["LOM"] + 1e-9)
    z_grid = grid_preds["Centroid"].reshape(len(g_pq), len(g_sq), len(g_inc))
    min_dpq = float(np.diff(z_grid, axis=0).min())
    min_dsq = float(np.diff(z_grid, axis=1).min())
    min_dinc = float(np.diff(z_grid, axis=2).min())
    assert min(min_dpq, min_dsq, min_dinc) > -2.0, "Riak non-monoton lokal melebihi batas wajar"

    # 4. Cek paritas vektorisasi NumPy vs skfuzzy.defuzz (<1e-11) & proteksi nilai ekstrem np.clip
    probe = pd.DataFrame({
        "ProductQuality": [1.0, 4.0, 5.5, 7.5, 10.0, 99.0, -5.0],
        "ServiceQuality": [1.0, 6.0, 5.5, 8.0, 10.0, -5.0, 50.0],
        "Income": [35000.0, 58000.0, 75000.0, 95000.0, 115000.0, 500000.0, -9999.0],
    })

    for cfg_name, mf_set, rmat in [
        ("Exp1_uniform4", MF_EXP1, RULE_MATRIX_UNIFORM),
        ("Exp3A_trimf", MF_TRIMF, RULE_MATRIX_EXPERT),
        ("Exp3B_trapmf+trimf", MF_TRAPMF, RULE_MATRIX_EXPERT),
        ("Exp3C_gaussmf", MF_GAUSSMF, RULE_MATRIX_EXPERT),
    ]:
        vec_preds, _, _ = mamdani_batch_predict(probe, mf_set, rmat, benchmark_repeats=0)
        for row_i in range(len(probe)):
            agg_i, _ = mamdani_inference_single(
                probe["ProductQuality"].iloc[row_i],
                probe["ServiceQuality"].iloc[row_i],
                probe["Income"].iloc[row_i],
                mf_set,
                rmat,
            )
            ref_i = compare_defuzzification(agg_i)
            for m_name in DEFUZZ_METHODS:
                assert abs(vec_preds[m_name][row_i] - ref_i[m_name]) < 1e-11, (
                    f"Paritas vektorisasi vs skfuzzy gagal pada {cfg_name}:{m_name}"
                )

    # 5. Cek proteksi np.clip & validasi argumen build_mf_set
    for bad_args in [("invalid_mf", "ikm4"), ("trimf", "invalid_scheme"), ("gaussmf", "uniform4")]:
        try:
            build_mf_set(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"build_mf_set seharusnya menolak argumen tidak valid: {bad_args}")


def verify_artifacts(output_dir: Path) -> None:
    """Memastikan seluruh artefak CSV & PNG tercipta lengkap, non-kosong, dan tanpa berkas sisa."""
    actual_csvs = sorted(p.name for p in output_dir.glob("*.csv"))
    actual_pngs = sorted(p.name for p in output_dir.glob("*.png"))
    assert actual_csvs == sorted(EXPECTED_CSVS), (
        f"Ketidakcocokan artefak CSV: actual={actual_csvs} vs expected={sorted(EXPECTED_CSVS)}"
    )
    assert actual_pngs == sorted(EXPECTED_PNGS), (
        f"Ketidakcocokan artefak PNG: actual={actual_pngs} vs expected={sorted(EXPECTED_PNGS)}"
    )
    for fname in EXPECTED_CSVS + EXPECTED_PNGS:
        fpath = output_dir / fname
        assert fpath.stat().st_size > 0, f"Berkas kosong: {fpath}"


# Pipeline eksperimen lengkap dan pembuatan grafik 300 dpi
def run_pipeline(dataset_path: Path, output_dir: Path, show_plots: bool = False) -> None:
    if not show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di: {dataset_path}. "
            "Pastikan file customer_feedback_satisfaction.csv tersedia."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    # Bersihkan artefak lama agar tidak ada sisa file usang
    for old_file in list(output_dir.glob("*.csv")) + list(output_dir.glob("*.png")):
        old_file.unlink()

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
    })
    methods = list(DEFUZZ_METHODS.keys())

    # Fase 2: audit dataset, target leakage, DGP, dan stratified split 80:20
    raw_df = pd.read_csv(dataset_path)
    print(f"[Fase 2] Ukuran dataset mentah: {raw_df.shape} | Missing values: {int(raw_df.isna().sum().sum())}")

    # 1. Audit target leakage: ANOVA 1-arah 4 fitur kategorikal
    anova_rows = []
    grand_mean = raw_df["SatisfactionScore"].mean()
    ss_total = float(np.sum((raw_df["SatisfactionScore"] - grand_mean) ** 2))
    for col in ["Gender", "Country", "FeedbackScore", "LoyaltyLevel"]:
        groups = [g["SatisfactionScore"].to_numpy() for _, g in raw_df.groupby(col)]
        f_stat, p_val = stats.f_oneway(*groups)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        eta2 = ss_between / ss_total
        anova_rows.append({
            "Fitur_Kategorikal": col,
            "Jumlah_Kategori": int(raw_df[col].nunique()),
            "F_Statistic": float(f_stat),
            "p_value": float(p_val),
            "Eta_Squared": float(eta2),
            "Signifikan_p005": "Ya" if p_val < 0.05 else "Tidak (Bebas Leakage)",
        })
    anova_df = pd.DataFrame(anova_rows)
    anova_df.to_csv(output_dir / "tabel_01_audit_kategorikal_anova.csv", index=False)
    print("\n[Audit Target Leakage] ANOVA 1-Arah Fitur Kategorikal vs SatisfactionScore:")
    print(anova_df.round(5).to_string(index=False))

    # Preprocessing & Stratified split 80:20 sebelum estimasi OLS, DGP, dan korelasi fitur
    keep_cols = [
        "CustomerID", "Country", "ProductQuality", "ServiceQuality",
        "Income", "Age", "PurchaseFrequency", "SatisfactionScore",
    ]
    df = raw_df[keep_cols].copy()
    for c in ["ProductQuality", "ServiceQuality", "Income", "Age", "PurchaseFrequency", "SatisfactionScore"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    df["Actual"] = (df["SatisfactionScore"] >= ACTUAL_SATISFACTION_THRESHOLD).astype(int)

    cens_pct = float((df["SatisfactionScore"] == 100.0).mean() * 100.0)
    print(f"\nProporsi Ceiling Effect (y == 100.0): {cens_pct:.2f}% | Kelas Puas (>=80): {df['Actual'].mean()*100:.2f}%")

    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["Actual"])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    assert len(train_df) == 30755 and len(test_df) == 7689
    print(f"Stratified Split 80:20 -> Train: {len(train_df)} | Test: {len(test_df)}")

    # 2. Korelasi fitur numerik + OLS 2-5 fitur + DGP non-sensor <100 (khusus train_df agar bebas leakage)
    num_features = ["ProductQuality", "ServiceQuality", "Income", "Age", "PurchaseFrequency"]
    sub_noncens = train_df[train_df["SatisfactionScore"] < 100.0]
    lr_dgp = LinearRegression().fit(sub_noncens[num_features], sub_noncens["SatisfactionScore"])
    y_nc = sub_noncens["SatisfactionScore"].to_numpy()
    lr_dgp_3 = LinearRegression().fit(sub_noncens[["ProductQuality", "ServiceQuality", "Income"]], y_nc)

    dgp_map = {}
    for col, coef in zip(num_features, lr_dgp.coef_):
        rng_eff = float(coef * (sub_noncens[col].max() - sub_noncens[col].min()))
        std_beta = float(coef * sub_noncens[col].std() / sub_noncens["SatisfactionScore"].std())
        dgp_map[col] = (float(coef), rng_eff, std_beta)

    ols_rows = []
    for col in num_features:
        r_val, _ = stats.pearsonr(train_df[col], train_df["SatisfactionScore"])
        rho_val, _ = stats.spearmanr(train_df[col], train_df["SatisfactionScore"])
        coef, rng_eff, std_beta = dgp_map[col]
        ols_rows.append({
            "Bagian": "Korelasi_dan_DGP_y<100",
            "Item": col,
            "Jumlah_Aturan_3n": np.nan,
            "Pearson_r": float(r_val),
            "Spearman_rho": float(rho_val),
            "DGP_Coef_y<100": coef,
            "DGP_RangeEffect": rng_eff,
            "DGP_StdBeta": std_beta,
            "OLS_R2_Unclipped": np.nan,
            "OLS_MAE_Unclipped": np.nan,
            "OLS_R2_Clipped": np.nan,
            "OLS_MAE_Clipped": np.nan,
            "OLS_R2_NonCensored": np.nan,
        })

    ols_sets = [
        ("2-Fitur (PQ, SQ)", ["ProductQuality", "ServiceQuality"]),
        ("3-Fitur (PQ, SQ, Income)", ["ProductQuality", "ServiceQuality", "Income"]),
        ("4-Fitur (PQ, SQ, Income, Age)", ["ProductQuality", "ServiceQuality", "Income", "Age"]),
        ("5-Fitur (Semua Numerik)", num_features),
    ]
    y_train_all = train_df["SatisfactionScore"].to_numpy()
    y_test_all = test_df["SatisfactionScore"].to_numpy()
    for label, cols in ols_sets:
        lr_tr = LinearRegression().fit(train_df[cols], y_train_all)
        pred_u = lr_tr.predict(train_df[cols])
        pred_c = np.clip(pred_u, 0.0, 100.0)
        lr_nc = LinearRegression().fit(sub_noncens[cols], y_nc)
        pred_nc = lr_nc.predict(sub_noncens[cols])
        if len(cols) == 3:
            pred_te_3 = np.clip(lr_tr.predict(test_df[cols]), 0.0, 100.0)
            print(f"[Baseline OLS 3-Fitur pada Test Set] R2_clip={r2_score(y_test_all, pred_te_3):.4f}, MAE_clip={mean_absolute_error(y_test_all, pred_te_3):.3f}")
        ols_rows.append({
            "Bagian": "OLS_Curse_of_Dimensionality",
            "Item": label,
            "Jumlah_Aturan_3n": int(3 ** len(cols)),
            "Pearson_r": np.nan,
            "Spearman_rho": np.nan,
            "DGP_Coef_y<100": np.nan,
            "DGP_RangeEffect": np.nan,
            "DGP_StdBeta": np.nan,
            "OLS_R2_Unclipped": float(r2_score(y_train_all, pred_u)),
            "OLS_MAE_Unclipped": float(mean_absolute_error(y_train_all, pred_u)),
            "OLS_R2_Clipped": float(r2_score(y_train_all, pred_c)),
            "OLS_MAE_Clipped": float(mean_absolute_error(y_train_all, pred_c)),
            "OLS_R2_NonCensored": float(r2_score(y_nc, pred_nc)),
        })
    ols_df = pd.DataFrame(ols_rows)
    ols_df.to_csv(output_dir / "tabel_02_korelasi_ols_dgp.csv", index=False)

    # Grafik 01: Distribusi Target (Ceiling Effect) + Kelas Biner + Korelasi Fitur Numerik (Train Set)
    corr_series = train_df[num_features].apply(lambda s: s.corr(train_df["SatisfactionScore"])).sort_values(ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    sns.histplot(df["SatisfactionScore"], bins=30, kde=True, color="#1D4ED8", ax=axes[0])
    axes[0].axvline(ACTUAL_SATISFACTION_THRESHOLD, color="#DC2626", linestyle="--", linewidth=2, label="Ambang Puas = 80")
    axes[0].annotate(
        f"Ceiling Effect\n{f'{cens_pct:.2f}'.replace('.', ',')}% pada 100",
        xy=(98.5, 13800), xytext=(22, 11400),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.4),
        fontsize=9, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FCA5A5", alpha=0.9),
    )
    axes[0].set_title("Distribusi Skor Kepuasan Aktual")
    axes[0].set_xlabel("SatisfactionScore (0-100)")
    axes[0].set_ylabel("Frekuensi")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    counts_cls = df["Actual"].value_counts().sort_index()
    bars = axes[1].bar(["Kurang/Tidak Puas (<80)", "Puas (>=80)"], counts_cls.values, color=["#DC2626", "#059669"], width=0.55)
    for b, v in zip(bars, counts_cls.values):
        pct_str = f"{v/len(df)*100:.1f}".replace(".", ",")
        n_str = f"{v:,}".replace(",", ".")
        axes[1].text(b.get_x() + b.get_width() / 2, v + 450, f"{n_str}\n({pct_str}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Distribusi Kelas Target Biner")
    axes[1].set_ylabel("Jumlah Pelanggan")
    axes[1].set_ylim(0, counts_cls.max() * 1.18)
    axes[1].grid(axis="y", alpha=0.25)

    bar_colors = ["#94A3B8" if f in ("Age", "PurchaseFrequency") else "#1D4ED8" for f in corr_series.index]
    hbars = axes[2].barh(corr_series.index, corr_series.values, color=bar_colors)
    for b, v in zip(hbars, corr_series.values):
        axes[2].text(v + 0.015, b.get_y() + b.get_height() / 2, f"r = {v:.4f}".replace(".", ","), va="center", fontsize=9)
    axes[2].set_title("Korelasi Pearson vs SatisfactionScore (Data Latih)")
    axes[2].set_xlabel("Koefisien Korelasi Pearson (r)")
    axes[2].set_xlim(0, 0.72)
    axes[2].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "01_distribusi_target_dan_korelasi.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Fase 3: visualisasi kurva MF
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
    mf_specs = [
        (axes[0, 0], U_PQ, MF_TRIMF["pq"], "MF Kualitas Produk (ProductQuality - trimf)", "Skor Kualitas Produk (1-10)"),
        (axes[0, 1], U_SQ, MF_TRIMF["sq"], "MF Kualitas Layanan (ServiceQuality - trimf)", "Skor Kualitas Layanan (1-10)"),
        (axes[1, 0], U_INC, MF_TRIMF["inc"], "MF Pendapatan Pelanggan (Income - trimf)", "Pendapatan Tahunan (USD)"),
        (axes[1, 1], U_SAT, MF_TRIMF["sat"], "MF Output Tingkat Kepuasan (IKM-4 PermenPAN-RB)", "Skor Kepuasan (0-100)"),
    ]
    for ax, universe, mf_dict, title, xlabel in mf_specs:
        for lbl, curve in mf_dict.items():
            ax.plot(universe, curve, linewidth=2.2, label=lbl)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Derajat Keanggotaan (μ)")
        ax.set_ylim(-0.05, 1.08)
        ax.legend(loc="best")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "02_mf_exp3a_trimf.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Grafik 03: Perbandingan 3 Kurva MF (trimf vs trapmf+trimf vs gaussmf)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
    curve_defs = [
        ("Exp 3A: Triangular (trimf)", MF_TRIMF),
        ("Exp 3B: Trapezoidal+Triangular", MF_TRAPMF),
        ("Exp 3C: Gaussian (gaussmf)", MF_GAUSSMF),
    ]
    for col_idx, (cname, mset) in enumerate(curve_defs):
        for lbl, curve in mset["pq"].items():
            axes[0, col_idx].plot(U_PQ, curve, linewidth=2.0, label=lbl)
        axes[0, col_idx].set_title(f"{cname}\nInput ProductQuality (1-10)")
        axes[0, col_idx].set_xlabel("Skor Kualitas Produk")
        axes[0, col_idx].set_ylabel("μ")
        axes[0, col_idx].set_ylim(-0.05, 1.08)
        axes[0, col_idx].legend(fontsize=8)
        axes[0, col_idx].grid(alpha=0.25)

        for lbl, curve in mset["sat"].items():
            axes[1, col_idx].plot(U_SAT, curve, linewidth=2.0, label=lbl)
        axes[1, col_idx].set_title(f"Output SatisfactionScore IKM-4 (0-100)")
        axes[1, col_idx].set_xlabel("Skor Kepuasan")
        axes[1, col_idx].set_ylabel("μ")
        axes[1, col_idx].set_ylim(-0.05, 1.08)
        axes[1, col_idx].legend(fontsize=8)
        axes[1, col_idx].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "03_mf_perbandingan_3_kurva.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Fase 4: uji satu kasus transisi pada 5 metode defuzzifikasi Mamdani
    sample_pq, sample_sq, sample_inc = 4.0, 6.0, 58000.0
    sample_agg, active_log = mamdani_inference_single(sample_pq, sample_sq, sample_inc, MF_TRIMF, RULE_MATRIX_EXPERT)
    sample_5 = compare_defuzzification(sample_agg)

    case_rows = [{"Metode": k, "Skor_Crisp": v, "Keputusan_thr80": "Puas" if v >= PRED_THRESHOLD else "Kurang/Tidak Puas"} for k, v in sample_5.items()]
    pd.DataFrame(case_rows).to_csv(output_dir / "tabel_14_uji_satu_kasus_transisi.csv", index=False)

    print(f"\n[Fase 4] Uji 1 Kasus Transisi (PQ={sample_pq}, SQ={sample_sq}, Income={sample_inc:,.0f}) | Aturan aktif: {len(active_log)}")
    for r in case_rows:
        print(f"  {r['Metode']:18s}: {r['Skor_Crisp']:6.2f} ({r['Keputusan_thr80']})")

    plt.figure(figsize=(11.5, 5.6))
    plt.fill_between(U_SAT, 0, sample_agg, color="#93C5FD", alpha=0.35)
    plt.plot(U_SAT, sample_agg, color="#111827", linewidth=2.4, label="Kurva Agregasi Mamdani (Exp 3A)")
    vcolors = ["#DC2626", "#2563EB", "#16A34A", "#EA580C", "#7C3AED"]
    for (m_name, val), col in zip(sample_5.items(), vcolors):
        plt.axvline(val, color=col, linestyle="--", linewidth=2.0, label=f"{m_name}: {val:.2f}")
    plt.axvline(PRED_THRESHOLD, color="#6B7280", linestyle=":", linewidth=1.6, label=f"Ambang Keputusan: {PRED_THRESHOLD:.0f}")
    plt.title(f"Kurva Agregasi & 5 Metode Defuzzifikasi (PQ={sample_pq:.0f}, SQ={sample_sq:.0f}, Income={f'{sample_inc:,.0f}'.replace(',', '.')} USD)")
    plt.xlabel("Skor Tingkat Kepuasan Pelanggan (0-100)")
    plt.ylabel("Derajat Keanggotaan (μ)")
    plt.ylim(-0.02, 1.05)
    plt.legend(loc="upper left", ncol=2, fontsize=9)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "04_uji_satu_kasus_5_metode.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Fase 5: progresi 3 eksperimen ceteris paribus dan komparasi 3 MF x 5 defuzzifikasi
    y_cont = test_df["SatisfactionScore"].to_numpy()
    y_true = test_df["Actual"].to_numpy()

    exp1_preds, exp1_lat, _ = mamdani_batch_predict(test_df, MF_EXP1, RULE_MATRIX_UNIFORM, ("Centroid",))
    exp2_preds, exp2_lat, _ = mamdani_batch_predict(test_df, MF_TRIMF, RULE_MATRIX_UNIFORM, ("Centroid",))
    exp3a_preds, exp3a_lat, rule_counts_exp3a = mamdani_batch_predict(test_df, MF_TRIMF, RULE_MATRIX_EXPERT, tuple(methods))
    exp3b_preds, exp3b_lat, _ = mamdani_batch_predict(test_df, MF_TRAPMF, RULE_MATRIX_EXPERT, tuple(methods))
    exp3c_preds, exp3c_lat, _ = mamdani_batch_predict(test_df, MF_GAUSSMF, RULE_MATRIX_EXPERT, tuple(methods))

    # Tabel 03: 27 Rule Base + Audit Rule Pruning
    rule_df = build_rule_table(rule_counts_exp3a)
    rule_df.to_csv(output_dir / "tabel_03_27_rule_base.csv", index=False)
    active_rule_n = int((rule_counts_exp3a > 0).sum())
    assert active_rule_n == 27, f"Audit rule pruning mendeteksi aturan mati: {active_rule_n}/27"
    print(f"\n[Audit Rule Pruning] Aturan aktif pada data uji: {active_rule_n}/27 "
          f"(min={int(rule_counts_exp3a.min())}, max={int(rule_counts_exp3a.max())} sampel/aturan)")

    # Tabel 04: Progresi 3 Eksperimen Terkontrol Ceteris Paribus (thr=80, Centroid)
    prog_specs = [
        ("Exp 1: Model Dasar (4-MF Seragam + Rule Seragam 4/6/13/4)", exp1_preds["Centroid"], exp1_lat["Centroid"]),
        ("Exp 2: Perbaikan MF (IKM-4 + Rule Seragam 4/6/13/4)", exp2_preds["Centroid"], exp2_lat["Centroid"]),
        ("Exp 3A: Perbaikan Rule Base (IKM-4 + Rule Pakar 2/5/8/12)", exp3a_preds["Centroid"], exp3a_lat["Centroid"]),
    ]
    prog_rows = []
    for desc, sc, lat_ms in prog_specs:
        row = {"Skenario": desc, "Threshold": PRED_THRESHOLD, "Total_ms": lat_ms, "ms_per_sampel": lat_ms / len(test_df)}
        row.update(compute_full_metrics(y_cont, y_true, sc, PRED_THRESHOLD))
        prog_rows.append(row)
    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(output_dir / "tabel_04_progresi_3_eksperimen.csv", index=False)
    print("\n[Fase 5] PROGRESI 3 EKSPERIMEN TERKONTROL CETERIS PARIBUS (Centroid, thr=80):")
    print(prog_df[["Skenario", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "MAE", "RMSE"]].round(4).to_string(index=False))

    # Grafik 05: Progresi 3 Eksperimen
    short_labels = ["Exp 1\n(Dasar)", "Exp 2\n(+MF IKM-4)", "Exp 3A\n(+Rule 2:2:1)"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1))
    # Penempatan label non-tumpang-tindih dengan latar putih tipis agar keterbacaan terjaga
    offsets = {
        "ROC-AUC": [(0, 10), (0, 10), (0, 11)],
        "F1-Score": [(0, 10), (0, 11), (-32, 0)],
        "Recall": [(0, -16), (0, -16), (30, -2)],
        "Accuracy": [(0, 10), (-30, -2), (0, -17)],
    }
    for metric, col, mk in [("Accuracy", "#1D4ED8", "o"), ("Recall", "#059669", "s"), ("F1-Score", "#DC2626", "^"), ("ROC-AUC", "#7C3AED", "D")]:
        axes[0].plot(short_labels, prog_df[metric], marker=mk, linewidth=2.3, markersize=7, color=col, label=metric)
        for xi, yi in enumerate(prog_df[metric]):
            dx, dy = offsets[metric][xi]
            axes[0].annotate(
                f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(dx, dy),
                ha="center", va="center", fontsize=8.5, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            )
    axes[0].set_title("Progresi Metrik Klasifikasi (thr = 80, Centroid)")
    axes[0].set_ylabel("Nilai Metrik")
    axes[0].set_ylim(0.05, 1.07)
    axes[0].set_xlim(-0.24, 2.36)
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(alpha=0.25)

    x_pos = np.arange(3)
    w = 0.34
    b1 = axes[1].bar(x_pos - w / 2, prog_df["MAE"], width=w, color="#2563EB", label="MAE")
    b2 = axes[1].bar(x_pos + w / 2, prog_df["RMSE"], width=w, color="#EA580C", label="RMSE")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_labels)
    axes[1].set_title("Penurunan Error Regresi (MAE & RMSE)")
    axes[1].set_ylabel("Error (Skala 0-100)")
    axes[1].set_ylim(0, prog_df["RMSE"].max() * 1.16)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "05_progresi_3_eksperimen.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Tabel 05: Komparasi 3 Kurva MF x 5 Metode Defuzzifikasi
    mf_matrix_rows = []
    for mf_name, p_dict, l_dict in [
        ("Exp3A_trimf", exp3a_preds, exp3a_lat),
        ("Exp3B_trapmf+trimf", exp3b_preds, exp3b_lat),
        ("Exp3C_gaussmf", exp3c_preds, exp3c_lat),
    ]:
        for m in methods:
            row = {"Kurva_MF": mf_name, "Metode": m, "Total_ms": l_dict[m], "ms_per_sampel": l_dict[m] / len(test_df)}
            row.update(compute_full_metrics(y_cont, y_true, p_dict[m], PRED_THRESHOLD))
            mf_matrix_rows.append(row)
    mf_matrix_df = pd.DataFrame(mf_matrix_rows)
    mf_matrix_df.to_csv(output_dir / "tabel_05_komparasi_3mf_x_5defuzz.csv", index=False)

    exp3a_eval = mf_matrix_df[mf_matrix_df["Kurva_MF"] == "Exp3A_trimf"].set_index("Metode")
    print("\n[Fase 5] EVALUASI EXP 3A (trimf + IKM-4 + Rule 2:2:1, thr=80):")
    print(exp3a_eval[["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "MAE", "RMSE", "MAPE"]].round(4).to_string())

    # Grafik 06 & 07: Bar chart per metode & per kategori metrik (Exp 3A, legend di atas bar agar bebas overlap)
    cls_cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC"]
    ax = exp3a_eval[cls_cols].plot(kind="bar", figsize=(13, 6.0), ylim=(0, 1.15), rot=0, colormap="tab10")
    ax.set_title("Perbandingan Kinerja 5 Metode Defuzzifikasi Mamdani (Exp 3A trimf, thr = 80)")
    ax.set_ylabel("Nilai Metrik Evaluasi")
    ax.set_xlabel("Metode Defuzzifikasi")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=6, frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "06_metrik_per_metode.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    ax = exp3a_eval[cls_cols].T.plot(kind="bar", figsize=(13, 6.0), ylim=(0, 1.17), rot=0, colormap="Set2")
    ax.set_title("Perbandingan 5 Metode Defuzzifikasi Dikelompokkan per Metrik (Exp 3A trimf, thr = 80)")
    ax.set_ylabel("Nilai Metrik Evaluasi")
    ax.set_xlabel("Metrik Evaluasi")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Metode Defuzzifikasi", loc="upper center", ncol=5, frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "07_metrik_per_kategori.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Grafik 08: Confusion Matrix 5 Metode (Exp 3A)
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2))
    for ax, m in zip(axes, methods):
        cm = confusion_matrix(y_true, (exp3a_preds[m] >= PRED_THRESHOLD).astype(int), labels=[0, 1])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["<80", ">=80"], yticklabels=["<80", ">=80"],
        )
        ax.set_title(f"{m}\n(F1={exp3a_eval.loc[m, 'F1-Score']:.4f})")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    plt.suptitle("Confusion Matrix 5 Metode Defuzzifikasi Mamdani (Exp 3A trimf, thr = 80)", y=1.04)
    plt.tight_layout()
    plt.savefig(output_dir / "08_confusion_matrix_5_metode.png", dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()

    # Fase 5B: efisiensi & latensi komputasi antar-5 metode defuzzifikasi Mamdani (median 5x run)
    eff_rows = []
    for m in methods:
        row = {
            "Metode": m,
            "Total_ms": exp3a_lat[m],
            "ms_per_sampel": exp3a_lat[m] / len(test_df),
            "Rasio_Kecepatan_vs_Centroid": exp3a_lat["Centroid"] / exp3a_lat[m],
        }
        row.update(compute_full_metrics(y_cont, y_true, exp3a_preds[m], PRED_THRESHOLD))
        eff_rows.append(row)
    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(output_dir / "tabel_06_efisiensi_latensi_5_defuzzifikasi.csv", index=False)
    print("\n[Fase 5B] EFISIENSI & LATENSI 5 METODE DEFUZZIFIKASI MAMDANI (Vectorized NumPy, Median 5x Run):")
    print(eff_df[["Metode", "Accuracy", "F1-Score", "ROC-AUC", "MAE", "RMSE", "Total_ms", "Rasio_Kecepatan_vs_Centroid"]].round(4).to_string(index=False))

    # Grafik 14: Perbandingan Error Regresi & Latensi Komputasi 5 Metode Defuzzifikasi Mamdani
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x_f = np.arange(len(eff_df))
    w_f = 0.35
    b_mae = axes[0].bar(x_f - w_f / 2, eff_df["MAE"], width=w_f, color="#2563EB", label="MAE")
    b_rmse = axes[0].bar(x_f + w_f / 2, eff_df["RMSE"], width=w_f, color="#F59E0B", label="RMSE")
    for b in list(b_mae) + list(b_rmse):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x_f)
    axes[0].set_xticklabels(eff_df["Metode"])
    axes[0].set_title("Perbandingan Error Regresi 5 Metode Defuzzifikasi Mamdani")
    axes[0].set_ylabel("Error (Skala 0-100)")
    axes[0].set_ylim(0, eff_df["RMSE"].max() * 1.18)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    lat_bars = axes[1].bar(eff_df["Metode"], eff_df["Total_ms"], color=["#1D4ED8", "#0EA5E9", "#16A34A", "#DC2626", "#7C3AED"])
    for b, v, spd in zip(lat_bars, eff_df["Total_ms"], eff_df["Rasio_Kecepatan_vs_Centroid"]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + eff_df["Total_ms"].max() * 0.02,
                     f"{v:.2f} ms\n({spd:.2f}x)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_title(f"Latensi Komputasi 5 Metode Defuzzifikasi (Median 5x, {len(test_df):,} Uji)")
    axes[1].set_ylabel("Waktu Eksekusi (milidetik)")
    axes[1].set_ylim(0, eff_df["Total_ms"].max() * 1.24)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "14_efisiensi_latensi_5_defuzzifikasi.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Fase 6: analisis ceiling effect, residual, surface 3D, sensitivitas, dan top-5 gagal
    result_df = test_df[
        ["CustomerID", "Country", "ProductQuality", "ServiceQuality", "Income", "Age", "PurchaseFrequency", "SatisfactionScore", "Actual"]
    ].copy()
    result_df["Exp1_Centroid"] = exp1_preds["Centroid"]
    result_df["Exp2_Centroid"] = exp2_preds["Centroid"]
    for m in methods:
        result_df[m] = exp3a_preds[m]
        result_df[f"{m}_Pred"] = (exp3a_preds[m] >= PRED_THRESHOLD).astype(int)
    result_df.to_csv(output_dir / "hasil_prediksi_data_uji.csv", index=False)

    # Grafik 09: Boxplot distribusi skor per kelas aktual
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.8), sharey=True)
    for ax, m in zip(axes, methods):
        sns.boxplot(data=result_df, x="Actual", y=m, hue="Actual", palette=["#FCA5A5", "#86EFAC"], legend=False, ax=ax)
        ax.axhline(PRED_THRESHOLD, color="#374151", linestyle="--", linewidth=1.2)
        ax.set_title(m)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["0 (<80)", "1 (>=80)"])
        ax.set_xlabel("Kelas Aktual")
        ax.set_ylabel("Skor Defuzzifikasi")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle("Distribusi Skor 5 Metode Defuzzifikasi Berdasarkan Kelas Aktual (Exp 3A)", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "09_boxplot_distribusi_skor.png", dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()

    # Grafik 10: Scatter Plot Aktual vs Prediksi (y=x) & Histogram Residual (Centroid vs LOM)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    for row_idx, (m_name, col_hex) in enumerate([("Centroid", "#1D4ED8"), ("LOM", "#7C3AED")]):
        pred_s = result_df[m_name].to_numpy()
        res_s = y_cont - pred_s
        axes[row_idx, 0].scatter(y_cont, pred_s, alpha=0.22, s=12, color=col_hex)
        axes[row_idx, 0].plot([0, 100], [0, 100], "r--", linewidth=1.8, label="Garis Ideal (y = x)")
        axes[row_idx, 0].axvline(100.0, color="#6B7280", linestyle=":", linewidth=1.2, label="Batas Ceiling = 100")
        axes[row_idx, 0].set_title(f"Aktual vs Prediksi: Mamdani-{m_name} (Exp 3A)")
        axes[row_idx, 0].set_xlabel("SatisfactionScore Aktual")
        axes[row_idx, 0].set_ylabel(f"Prediksi {m_name}")
        axes[row_idx, 0].set_xlim(0, 104)
        axes[row_idx, 0].set_ylim(0, 104)
        axes[row_idx, 0].legend(loc="upper left")
        axes[row_idx, 0].grid(alpha=0.25)

        axes[row_idx, 1].hist(res_s, bins=35, color=col_hex, alpha=0.75, edgecolor="white")
        axes[row_idx, 1].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.8, label="Residual = 0")
        axes[row_idx, 1].axvline(np.mean(res_s), color="#111827", linestyle="-", linewidth=1.8, label=f"Mean = {np.mean(res_s):+.2f}")
        axes[row_idx, 1].set_title(f"Distribusi Residual (Aktual - Prediksi): Mamdani-{m_name}")
        axes[row_idx, 1].set_xlabel("Residual (Positif = Underestimate, Negatif = Overestimate)")
        axes[row_idx, 1].set_ylabel("Frekuensi")
        axes[row_idx, 1].legend()
        axes[row_idx, 1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "10_scatter_aktual_vs_prediksi_dan_residual.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Grafik 11: 3D Control Surface (ProductQuality x ServiceQuality -> Satisfaction, Income=$75.000)
    grid_pq = np.linspace(1.0, 10.0, 31)
    grid_sq = np.linspace(1.0, 10.0, 31)
    mesh_pq, mesh_sq = np.meshgrid(grid_pq, grid_sq)
    surf_df = pd.DataFrame({
        "ProductQuality": mesh_pq.ravel(),
        "ServiceQuality": mesh_sq.ravel(),
        "Income": np.full(mesh_pq.size, 75000.0),
    })
    surf_pred, _, _ = mamdani_batch_predict(surf_df, MF_TRIMF, RULE_MATRIX_EXPERT, ("Centroid",), benchmark_repeats=0)
    mesh_z = surf_pred["Centroid"].reshape(mesh_pq.shape)

    fig = plt.figure(figsize=(10.5, 7.2))
    ax3d = fig.add_subplot(111, projection="3d")
    surf = ax3d.plot_surface(mesh_pq, mesh_sq, mesh_z, cmap="viridis", edgecolor="none", alpha=0.92)
    ax3d.set_title("Permukaan Keputusan 3D Mamdani-Centroid (Income = 75.000 USD)", pad=14)
    ax3d.set_xlabel("Kualitas Produk (1-10)", labelpad=8)
    ax3d.set_ylabel("Kualitas Layanan (1-10)", labelpad=8)
    ax3d.set_zlabel("Skor Kepuasan (0-100)", labelpad=8)
    ax3d.set_zlim(0, 100)
    ax3d.view_init(elev=26, azim=-132)
    fig.colorbar(surf, shrink=0.58, aspect=14, pad=0.1, label="Skor Kepuasan")
    plt.tight_layout()
    plt.savefig(output_dir / "11_3d_control_surface.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Tabel 07: Analisis Terstratifikasi Ceiling Effect + Diagnostik MOM == LOM
    mask_non = y_cont < 100.0
    mask_cen = y_cont == 100.0
    mom_eq_lom_thr80 = int(np.sum((exp3a_preds["MOM"] >= 80.0) != (exp3a_preds["LOM"] >= 80.0)))
    assert mom_eq_lom_thr80 == 0, f"Diharapkan 0 selisih biner MOM vs LOM di thr=80, ditemukan {mom_eq_lom_thr80}"

    ceil_rows = []
    for sub_name, mask in [
        ("Seluruh Data Uji", np.ones(len(y_cont), dtype=bool)),
        ("Non-Sensor (y < 100.0)", mask_non),
        ("Tersensor Ceiling (y == 100.0)", mask_cen),
    ]:
        for m in methods:
            yc_s = y_cont[mask]
            yp_s = exp3a_preds[m][mask]
            res_s = yc_s - yp_s
            nz_s = np.abs(yc_s) > 1e-8
            mape_s = float(np.mean(np.abs(res_s[nz_s] / yc_s[nz_s])) * 100.0) if np.any(nz_s) else float("nan")
            ceil_rows.append({
                "Subpopulasi": sub_name,
                "N_Sampel": int(mask.sum()),
                "Metode": m,
                "MAE": float(mean_absolute_error(yc_s, yp_s)),
                "RMSE": float(root_mean_squared_error(yc_s, yp_s)),
                "MAPE": mape_s,
                "MeanResidual_Bias": float(np.mean(res_s)),
                "MedianResidual": float(np.median(res_s)),
                "Pred_Mean": float(np.mean(yp_s)),
                "MOM_LOM_Diff_thr80": mom_eq_lom_thr80 if m in ("MOM", "LOM") else np.nan,
            })
    ceil_df = pd.DataFrame(ceil_rows)
    ceil_df.to_csv(output_dir / "tabel_07_analisis_ceiling_effect.csv", index=False)
    print("\n[Analisis Ceiling Effect] Non-Sensor (y<100) vs Tersensor (y==100):")
    print(ceil_df[ceil_df["Subpopulasi"] != "Seluruh Data Uji"][["Subpopulasi", "Metode", "MAE", "RMSE", "MeanResidual_Bias"]].round(3).to_string(index=False))

    # Tabel 09 & 10 + Grafik 12: Statistik Skor & Heatmap Korelasi Antar-5 Metode Defuzzifikasi Mamdani
    score_summary = result_df[methods].describe().T
    score_summary.to_csv(output_dir / "tabel_09_statistik_skor_defuzzifikasi.csv", index_label="Metode")

    corr_methods = result_df[methods].corr()
    corr_methods.to_csv(output_dir / "tabel_10_korelasi_antar_metode.csv", index_label="Metode")
    plt.figure(figsize=(7.6, 6.0))
    sns.heatmap(corr_methods, annot=True, fmt=".4f", cmap="YlOrRd", vmin=0.90, vmax=1.00, linewidths=0.4)
    plt.title("Korelasi Pearson Skor Antar-5 Metode Defuzzifikasi Mamdani")
    plt.tight_layout()
    plt.savefig(output_dir / "12_heatmap_korelasi_antar_metode.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    # Tabel 08 + Grafik 13: Sensitivitas Threshold [65, 70, 75, 80, 85]
    thr_rows = []
    for thr in SENSITIVITY_THRESHOLDS:
        diff_mom_lom = int(np.sum((exp3a_preds["MOM"] >= thr) != (exp3a_preds["LOM"] >= thr)))
        for m in methods:
            met = compute_full_metrics(y_cont, y_true, exp3a_preds[m], float(thr))
            thr_rows.append({
                "Metode": m,
                "Threshold": thr,
                "Accuracy": met["Accuracy"],
                "Precision": met["Precision"],
                "Recall": met["Recall"],
                "Specificity": met["Specificity"],
                "F1-Score": met["F1-Score"],
                "MOM_vs_LOM_Diff_Count": diff_mom_lom if m in ("MOM", "LOM") else 0,
            })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(output_dir / "tabel_08_sensitivitas_threshold.csv", index=False)

    line_styles = {
        "Centroid": ("#1D4ED8", "-", "o"),
        "Bisector": ("#EA580C", "-", "s"),
        "MOM": ("#16A34A", "-", "^"),
        "SOM": ("#DC2626", "-", "D"),
        "LOM": ("#7C3AED", "--", "v"),  # Garis putus-putus agar berimpit dengan MOM di thr=80..85 tetap terlihat
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for m in methods:
        sub_m = thr_df[thr_df["Metode"] == m]
        col, ls, mk = line_styles[m]
        axes[0].plot(sub_m["Threshold"], sub_m["F1-Score"], color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6.5, label=m)
        axes[1].plot(sub_m["Threshold"], sub_m["Accuracy"], color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=6.5, label=m)
    axes[0].axvline(80, color="#6B7280", linestyle=":", linewidth=1.6, label="thr = 80 (MOM = LOM)")
    axes[0].set_title("Sensitivitas Threshold terhadap F1-Score")
    axes[0].set_xlabel("Threshold Keputusan (0-100)")
    axes[0].set_ylabel("F1-Score")
    axes[0].set_xticks(SENSITIVITY_THRESHOLDS)
    axes[0].set_ylim(0.75, 0.905)
    axes[0].grid(alpha=0.25)

    axes[1].axvline(80, color="#6B7280", linestyle=":", linewidth=1.6, label="thr = 80 (MOM = LOM)")
    axes[1].set_title("Sensitivitas Threshold terhadap Accuracy")
    axes[1].set_xlabel("Threshold Keputusan (0-100)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(SENSITIVITY_THRESHOLDS)
    axes[1].set_ylim(0.725, 0.86)
    axes[1].grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=6, frameon=True, fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(output_dir / "13_sensitivitas_threshold_f1.png", dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()

    # Tabel 11: Stabilitas Lintas Negara (Country)
    country_rows = []
    for country, grp in result_df.groupby("Country"):
        for m in ("Centroid", "Bisector"):
            met = compute_full_metrics(grp["SatisfactionScore"].to_numpy(), grp["Actual"].to_numpy(), grp[m].to_numpy(), PRED_THRESHOLD)
            country_rows.append({
                "Country": country,
                "Metode": m,
                "N_Sampel": len(grp),
                "Actual_Puas_Pct": float(grp["Actual"].mean() * 100.0),
                "Accuracy": met["Accuracy"],
                "F1-Score": met["F1-Score"],
                "ROC-AUC": met["ROC-AUC"],
                "MAE": met["MAE"],
                "RMSE": met["RMSE"],
            })
    country_df = pd.DataFrame(country_rows)
    country_df.to_csv(output_dir / "tabel_11_stabilitas_lintas_negara.csv", index=False)

    # Tabel 12: Random Forest Surrogate Feature Importance atas prediksi Centroid Exp 3A pada Data Latih (n=30.755)
    train_centroid_preds, _, _ = mamdani_batch_predict(
        train_df, MF_TRIMF, RULE_MATRIX_EXPERT, ("Centroid",), benchmark_repeats=0
    )
    X_rf = train_df[["ProductQuality", "ServiceQuality", "Income"]]
    y_rf = train_centroid_preds["Centroid"]
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_rf, y_rf)
    rf_df = pd.DataFrame({
        "Variabel_Input": ["ProductQuality", "ServiceQuality", "Income"],
        "RF_Importance_Centroid": rf.feature_importances_,
        "Bobot_Pakar_Teoretis": [2 / 5, 2 / 5, 1 / 5],
        "Rasio_vs_Income": rf.feature_importances_ / rf.feature_importances_[2],
    })
    rf_df.to_csv(output_dir / "tabel_12_rf_feature_importance.csv", index=False)

    # Tabel 13: Top-5 Kasus Gagal (Error Absolut Tertinggi pada Exp 3A Centroid + dekomposisi OLS DGP)
    err_df = result_df.copy()
    err_df["Residual_Centroid"] = err_df["SatisfactionScore"] - err_df["Centroid"]
    err_df["AbsError_Centroid"] = err_df["Residual_Centroid"].abs()
    top5 = err_df.sort_values("AbsError_Centroid", ascending=False).head(5).copy()
    top5["OLS3_DGP"] = np.clip(lr_dgp_3.predict(top5[["ProductQuality", "ServiceQuality", "Income"]]), 0.0, 100.0)
    top5["OLS5_DGP"] = np.clip(lr_dgp.predict(top5[num_features]), 0.0, 100.0)
    top5["Efek_Age_PurchaseFreq"] = top5["OLS5_DGP"] - top5["OLS3_DGP"]
    top5["Noise_Diluar_OLS5"] = top5["SatisfactionScore"] - top5["OLS5_DGP"]
    top5["Tipe_Error"] = np.where(top5["Residual_Centroid"] > 0, "Underestimate", "Overestimate")
    top5_cols = [
        "CustomerID", "Country", "ProductQuality", "ServiceQuality", "Income", "Age", "PurchaseFrequency",
        "SatisfactionScore", "Centroid", "Bisector", "MOM", "SOM", "LOM",
        "OLS3_DGP", "OLS5_DGP", "Efek_Age_PurchaseFreq", "Noise_Diluar_OLS5",
        "Residual_Centroid", "AbsError_Centroid", "Tipe_Error",
    ]
    top5[top5_cols].to_csv(output_dir / "tabel_13_top5_kasus_gagal.csv", index=False)
    print("\n[Top-5 Kasus Gagal Exp 3A Centroid]:")
    print(top5[["CustomerID", "ProductQuality", "ServiceQuality", "Income", "Age", "PurchaseFrequency", "SatisfactionScore", "Centroid", "OLS5_DGP", "Residual_Centroid", "Tipe_Error"]].round(2).to_string(index=False))

    # Verifikasi akhir seluruh artefak
    verify_artifacts(output_dir)
    print(f"\n[Selesai] Terverifikasi {len(EXPECTED_PNGS)} grafik PNG (300 dpi) & {len(EXPECTED_CSVS)} tabel CSV di: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analisis Tingkat Kepuasan Pelanggan menggunakan Fuzzy Mamdani (3 Kurva MF & 5 Metode Defuzzifikasi)."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path file CSV dataset.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Folder penyimpanan grafik & tabel.")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela grafik interaktif.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_self_checks()
    print("[Self-Check] Seluruh uji bebas dead zone (4 paket MF), aturan (4/6/13/4 & 2/5/8/12), monotonisitas, SOM<=MOM<=LOM, paritas vektorisasi vs skfuzzy (<1e-11), validasi MF, dan np.clip LOLOS.\n")
    run_pipeline(args.dataset, args.output_dir, show_plots=args.show)
