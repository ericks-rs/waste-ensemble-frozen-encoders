# -*- coding: utf-8 -*-
"""Ekstrak fitur backbone frozen, lalu latih linear head 5-fold untuk tiap model.

Backbone tidak dilatih. Pertanyaan laporan ini adalah apa yang sudah diketahui
representasi pra-latih tiap paradigma, dan bila backbone ikut dilatih maka setiap
arsitektur memerlukan resep berbeda, sehingga selisih kesalahan mencerminkan
perbedaan resep dan bukan perbedaan paradigma. Head klasifikasi identik untuk
seluruh model, dan pembagian fold dibaca apa adanya dari file fold yang sama.

    python 02_latih_probe.py              seluruh model
    python 02_latih_probe.py convnext     satu model saja
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from konfigurasi import CITRA, FITUR, FOLDS, KELAS, LAPORAN, MODEL, PROBS, RESOLUSI, SEED

BATCH, WORKERS = 48, 4
EPOCH, LR, WD, BATCH_HEAD, SABAR = 60, 1e-3, 1e-4, 128, 8
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DatasetCitra(Dataset):
    def __init__(self, relpaths, transform):
        self.relpaths, self.transform = relpaths, transform

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with open(os.path.join(CITRA, self.relpaths[i]), "rb") as f:
            return self.transform(Image.open(f).convert("RGB"))


def fitur(kunci, relpaths):
    """Fitur ter-pool dari backbone beku. Dihitung sekali lalu disimpan."""
    simpan = os.path.join(FITUR, f"{kunci}.npy")
    if os.path.exists(simpan):
        return np.load(simpan)
    import timm
    nama = MODEL[kunci][0]
    try:
        # sebagian ViT resolusi bawaannya bukan 224, position embedding diinterpolasi
        model = timm.create_model(nama, pretrained=True, num_classes=0,
                                  img_size=RESOLUSI).to(DEV).eval()
    except TypeError:
        model = timm.create_model(nama, pretrained=True, num_classes=0).to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = timm.data.resolve_model_data_config(model)
    transform = T.Compose([T.Resize((RESOLUSI, RESOLUSI)), T.ToTensor(),
                           T.Normalize(cfg["mean"], cfg["std"])])
    loader = DataLoader(DatasetCitra(relpaths, transform), batch_size=BATCH,
                        shuffle=False, num_workers=WORKERS, pin_memory=True)
    keluar = []
    with torch.no_grad():
        for i, xb in enumerate(loader):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                keluar.append(model(xb.to(DEV, non_blocking=True)).float().cpu().numpy())
            if i % 20 == 0:
                print(f"  ekstrak {kunci}: {i}/{len(loader)}", flush=True)
    X = np.concatenate(keluar)
    os.makedirs(FITUR, exist_ok=True)
    np.save(simpan, X)
    del model
    torch.cuda.empty_cache()
    return X


def standardisasi(fitur_latih, fitur_evaluasi):
    rerata = fitur_latih.mean(axis=0)
    skala = fitur_latih.std(axis=0) + 1e-6
    return tuple(torch.as_tensor((x - rerata) / skala, dtype=torch.float32, device=DEV)
                 for x in (fitur_latih, fitur_evaluasi))


def latih_head(xt, yt, jumlah_epoch, validasi=None):
    torch.manual_seed(SEED)
    head = nn.Sequential(nn.LayerNorm(xt.shape[1]),
                         nn.Linear(xt.shape[1], len(KELAS))).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCH)
    rugi = nn.CrossEntropyLoss()
    yt = torch.as_tensor(yt, dtype=torch.long, device=DEV)
    skor_terbaik, epoch_terbaik = -1.0, 0
    for ep in range(1, jumlah_epoch + 1):
        head.train()
        for b in torch.randperm(len(yt), device=DEV).split(BATCH_HEAD):
            opt.zero_grad()
            rugi(head(xt[b]), yt[b]).backward()
            opt.step()
        sch.step()
        if validasi is not None:
            xv, yv = validasi
            head.eval()
            with torch.no_grad():
                pred = head(xv).argmax(1).cpu().numpy()
            skor = f1_score(yv, pred, average="macro")
            if skor > skor_terbaik:
                skor_terbaik, epoch_terbaik = skor, ep
            elif ep - epoch_terbaik >= SABAR:
                break
    return head.eval(), epoch_terbaik


def probe(X, y, fold):
    """Pilih epoch pada fold internal, lalu latih ulang pada empat fold luar."""
    folds = np.unique(fold)
    oof = np.full((len(y), len(KELAS)), np.nan, np.float32)
    catatan = []
    for i, luar in enumerate(folds):
        internal = folds[(i + 1) % len(folds)]
        latih_luar, uji = fold != luar, fold == luar
        validasi = fold == internal
        latih_dalam = latih_luar & ~validasi
        xt, xv = standardisasi(X[latih_dalam], X[validasi])
        _, epoch = latih_head(xt, y[latih_dalam], EPOCH, (xv, y[validasi]))

        xt, xu = standardisasi(X[latih_luar], X[uji])
        head, _ = latih_head(xt, y[latih_luar], epoch)
        with torch.no_grad():
            oof[uji] = head(xu).softmax(1).cpu().numpy()
        catatan.append({"fold_luar": luar, "fold_internal": internal, "epoch": epoch,
                        "n_latih_internal": latih_dalam.sum(), "n_validasi": validasi.sum(),
                        "n_latih_ulang": latih_luar.sum(), "n_uji": uji.sum()})
    if not np.isfinite(oof).all() or not np.allclose(oof.sum(1), 1):
        raise ValueError("Probabilitas OOF tidak lengkap atau tidak valid.")
    return oof, catatan


def main():
    df = pd.read_csv(FOLDS)
    y, fold = df["label"].values, df["fold"].values
    pilih = sys.argv[1:] or list(MODEL)
    os.makedirs(PROBS, exist_ok=True)
    hasil = []
    for kunci in pilih:
        X = fitur(kunci, df["relpath"].tolist())
        oof, catatan = probe(X, y, fold)
        pred = oof.argmax(1)
        np.save(os.path.join(PROBS, f"oof_{kunci}.npy"), oof)
        pd.DataFrame(catatan).to_csv(os.path.join(LAPORAN, f"epoch_{kunci}.csv"), index=False)
        hasil.append({"model": kunci, "backbone": MODEL[kunci][0],
                      "paradigma": MODEL[kunci][1], "dim": X.shape[1],
                      "akurasi": accuracy_score(y, pred),
                      "macro_f1": f1_score(y, pred, average="macro"),
                      "salah": int((pred != y).sum())})
        print(f"[{kunci}] dim {X.shape[1]} | akurasi {hasil[-1]['akurasi']:.4f} "
              f"| macro-F1 {hasil[-1]['macro_f1']:.4f} | {hasil[-1]['salah']} salah", flush=True)

    r = pd.DataFrame(hasil)
    berkas = os.path.join(LAPORAN, "hasil_probe.csv")
    if os.path.exists(berkas) and len(pilih) < len(MODEL):
        lama = pd.read_csv(berkas)
        r = pd.concat([lama[~lama["model"].isin(r["model"])], r])
    r.sort_values("salah").to_csv(berkas, index=False)
    print()
    print(r.sort_values("salah").to_string(index=False))


if __name__ == "__main__":
    main()
