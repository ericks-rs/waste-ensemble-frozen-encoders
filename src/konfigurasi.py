# -*- coding: utf-8 -*-
"""Pengaturan bersama untuk seluruh tahap.

Jalankan berurutan:
    python 01_siapkan_data.py
    python 02_latih_probe.py
    python 03_analisis.py
"""
import os

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(AKAR, "data")
CITRA = os.path.join(DATA, "trashnet")
FOLDS = os.path.join(DATA, "folds.csv")
FITUR = os.path.join(DATA, "fitur")
LAPORAN = os.path.join(AKAR, "reports", "validasi_internal")
PROBS = os.path.join(LAPORAN, "probs")

KELAS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DATASET = os.environ.get("WCE_DATASET", "trashnet").lower()
if DATASET == "realwaste":
    DATA = os.path.join(DATA, "realwaste")
    CITRA = os.path.join(DATA, "images")
    FOLDS = os.path.join(DATA, "folds.csv")
    FITUR = os.path.join(DATA, "fitur")
    LAPORAN = os.path.join(AKAR, "reports", "realwaste")
    PROBS = os.path.join(LAPORAN, "probs")
    KELAS = ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
             "Paper", "Plastic", "Textile Trash", "Vegetation"]
elif DATASET != "trashnet":
    raise ValueError(f"Dataset tidak dikenal: {DATASET}")
SEED = 42
N_FOLD = 5

# Enam model pra-latih, dua wakil per paradigma, kapasitas setara 54-88 juta parameter
# supaya perbedaan yang diukur bukan berasal dari perbedaan ukuran model.
MODEL = {
    "convnext": ("convnext_base.fb_in22k_ft_in1k", "CNN"),
    "effnetv2": ("tf_efficientnetv2_m.in21k_ft_in1k", "CNN"),
    "siglip2": ("vit_base_patch16_siglip_224.v2_webli", "image-text"),
    "clip": ("vit_base_patch16_clip_224.openai", "image-text"),
    "dinov2": ("vit_base_patch14_dinov2.lvd142m", "self-sup"),
    "dinov3": ("vit_base_patch16_dinov3.lvd1689m", "self-sup"),
}
RESOLUSI = 224

# Ambang deteksi duplikat. Ketat dan menuntut kedua fungsi hash sepakat, karena aturan longgar menghasilkan false-positif
# Output, run 01_siapkan_data.py untuk perbandingan.
AMBANG_HASH = 3
