"""
model.py — Faz 4, Adım 4.2b: Kanal B. Isolation Forest'ı yalnız NORMAL pencerelerle eğitir ve
alarm eşiğini test'e bakmadan, train'in kendi içinden (klip katlı) seçer.

Girdi : windows.py çıktısı (outputs/<veriseti>/train/windows/*.csv), hepsi normal davranış.
Çıktı : outputs/<veriseti>/train/models/iforest.joblib  → model + eşik + öznitelik listesi
        outputs/<veriseti>/train/models/iforest_oof.csv  → her train penceresinin "görülmemiş" skoru

1) Skor
   Isolation Forest her pencereyi rastgele ağaçlarda yalnız bırakmaya çalışır; az kesikte yalnız
   kalan pencere anormaldir. scikit-learn'ün score_samples'ı makaledeki (Liu vd., 2008) skorun
   EKSİSİNİ verir (yüksek = normal). İşareti çeviriyoruz → anomaly_score = makaledeki s(x):
       ~0,5 ve altı : sıradan        1'e yaklaştıkça : kolay yalnız kalıyor, anormal

2) Eşik: neden "klip katlı"?
   Bir model EĞİTİLDİĞİ pencereleri "tanıyabilir" ve onlara olduğundan düşük skor verebilir.
   Eşiği bu iyimser skorlardan seçersek alçak çıkar → test'te normal yayalar da alarm alır.
   Eşik, modelin GÖRMEDİĞİ normal pencerelerden seçilmeli. Ped2 train'de 16 klip var:
       klipler 4 gruba bölünür → her grup, öbür 3 grupla eğitilmiş bir modelle skorlanır
       → 16 klibin her penceresi "görülmemiş" bir skor alır (out-of-fold, OOF)
       → eşik = bu skorların %99'luk değeri → "normal pencerelerin %1'i alarm alır" sözü
   Son model yine 16 klibin HEPSİYLE eğitilir (daha çok veri = daha iyi model); OOF yalnız eşik için.
   Ölçüm (Ped2): IF'te iki yol neredeyse aynı eşiği verdi (OOF 0,696 · kendi skorları 0,697), çünkü
   her ağaç yalnız 256 örnek görüyor ve tek tek pencereleri ezberlemiyor. Yöntemi yine de koruyoruz:
   4.2c'deki ikinci model (OC-SVM / LOF) eğitim noktalarına çok daha yakın durur, orada farkın büyümesi beklenir;
   iki model aynı eşik yöntemiyle kıyaslanmalı.
   Bölme KLİP düzeyinde: pencereler yarı yarıya örtüştüğü için pencere düzeyinde bölseydik komşu
   pencereler iki tarafa düşerdi; model "görmediği" pencerenin ikizini görmüş olurdu (sızıntı).

3) Neden contamination kullanılmıyor?
   IsolationForest(contamination=...) "verinin şu kadarı anormal" varsayar ve eşiği ona göre koyar.
   Bizim train verimizde anomali YOK; eşiği kendimiz, ölçerek seçiyoruz. predict() de kullanılmıyor.

Kullanım (proje kökünden):
    python src/model.py outputs/UCSDped2/train/windows/*.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

from paths import sibling_dir   # 4.1: çıktı girdinin kardeş klasörüne (train/models/)
from windows import FEATURES    # modele giren 5 sütun TEK yerde tanımlı (windows.py)

# Klip grubu sayısı: 16 klip → 4 grup × 4 klip. Her modeli 12 klip (~%75) eğitir; daha az grup
# modeli zayıflatır, daha çok grup (ör. 16, her klip ayrı) aynı sonuca daha uzun sürede varır.
N_FOLDS = 4
# Eşik yüzdeliği: normal pencerelerin %1'i alarm alır. Hız kuralının sınırıyla (Avenue train %99)
# aynı mantık → iki kanalın "ne kadar sık öter" sözü kıyaslanabilir.
THRESHOLD_PCT = 99
# n_estimators=100, max_samples=256: makalenin önerdiği ve scikit-learn'ün varsayılanı. Makale
# skorun ~100 ağaçta oturduğunu gösteriyor. Her ağaç verinin rastgele 256 örneğini görür: küçük
# örneklem, kalabalığın içinde anormali "örtmesini" (masking) azaltır ve eğitimi hızlandırır.
# random_state: aynı veriyle her çalıştırmada aynı model (sonuçlar tekrarlanabilsin).
IF_PARAMS = dict(n_estimators=100, max_samples=256, random_state=0)


def load_windows(paths):
    """Pencere CSV'lerini tek tabloda birleştirir (clip sütunu her satırda zaten var)."""
    tables = [pd.read_csv(p) for p in paths]
    return pd.concat([t for t in tables if len(t)], ignore_index=True)


def make_model():
    """Yeni, eğitilmemiş model. Fonksiyon olarak: klip katlı döngü her turda TEMİZ bir model
    ister; 4.2c'de ikinci model de aynı arayüzle (make_model / anomaly_score) eklenecek."""
    return IsolationForest(**IF_PARAMS)


def anomaly_score(model, X):
    """Yüksek = anormal. score_samples ters işaretli (yüksek = normal) → eksiyle çeviriyoruz."""
    return -model.score_samples(X)


def out_of_fold_scores(df):
    """Her train penceresine, onun KLİBİNİ görmemiş bir modelin skoru (OOF)."""
    X = df[FEATURES].to_numpy(float)
    oof = np.full(len(df), np.nan)
    # GroupKFold: aynı gruptaki (= aynı klip) satırlar hep aynı tarafa düşer → klip düzeyinde bölme.
    for fit_idx, held_idx in GroupKFold(n_splits=N_FOLDS).split(X, groups=df["clip"]):
        model = make_model().fit(X[fit_idx])
        oof[held_idx] = anomaly_score(model, X[held_idx])
    return oof


def train(df):
    """OOF skorlarından eşik, sonra bütün train ile son model. (model, eşik, oof) döndürür."""
    oof = out_of_fold_scores(df)
    threshold = float(np.percentile(oof, THRESHOLD_PCT))
    model = make_model().fit(df[FEATURES].to_numpy(float))
    return model, threshold, oof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normal pencerelerle Isolation Forest eğitir, eşik seçer.")
    parser.add_argument("windows", nargs="+", help="train pencere CSV'leri (yalnız normal)")
    parser.add_argument("--out-dir", default=None,
                        help="model klasörü (verilmezse girdinin yanındaki models/)")
    args = parser.parse_args()

    df = load_windows(args.windows)
    n_clips = df["clip"].nunique()
    if n_clips < N_FOLDS:
        raise SystemExit(f"{n_clips} klip var; klip katlı eşik için en az {N_FOLDS} klip gerekir.")

    model, threshold, oof = train(df)

    # Karşılaştırma: eşiği OOF yerine modelin KENDİ eğitim skorlarından seçseydik ne olurdu?
    in_sample = anomaly_score(model, df[FEATURES].to_numpy(float))
    naive = float(np.percentile(in_sample, THRESHOLD_PCT))

    out_dir = Path(args.out_dir) if args.out_dir else sibling_dir(args.windows[0], "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    # joblib: scikit-learn modellerini diske yazmanın önerilen yolu. Modelin yanında, onu doğru
    # kullanmak için gereken her şeyi de saklıyoruz: hangi sütunlar, hangi sırayla, hangi eşik.
    joblib.dump({"model": model, "features": FEATURES, "threshold": threshold,
                 "threshold_pct": THRESHOLD_PCT, "params": IF_PARAMS, "n_folds": N_FOLDS,
                 "train_clips": sorted(df["clip"].unique()), "n_windows": len(df)},
                out_dir / "iforest.joblib")
    # OOF skorları ayrıca: 4.3'te "hangi öznitelik saptı" açıklaması ve rapordaki dağılım için.
    df.assign(score_oof=oof).to_csv(out_dir / "iforest_oof.csv", index=False, float_format="%.4f")

    # --- Özet ---
    print(f"Eğitim: {len(df)} pencere, {n_clips} klip, {N_FOLDS} klip grubu")
    print(f"OOF skor: medyan {np.median(oof):.3f}, %{THRESHOLD_PCT} = {threshold:.3f}  ← EŞİK")
    print(f"(Karşılaştırma: kendi eğitim skorlarından seçilseydi eşik {naive:.3f} olurdu)")
    # Eşiği aşan train pencerelerinin kliplere dağılımı: %1'in tek bir klipte toplanması o klipte
    # normal sayılmayacak bir şey (ör. dedektör hatası) olduğunu düşündürür → gözle bakmaya değer.
    over = df.loc[oof > threshold, "clip"].value_counts()
    per_clip = ", ".join(f"{clip.rsplit('_', 1)[-1]}: {n}" for clip, n in over.items())
    print(f"Eşiği aşan train penceresi: {int((oof > threshold).sum())} ({per_clip})")
    print(f"Yazıldı: {out_dir / 'iforest.joblib'}, {out_dir / 'iforest_oof.csv'}")
