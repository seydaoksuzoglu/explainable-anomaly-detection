"""
windows.py — Faz 4, Adım 4.2a: kare kare öznitelikleri 1 saniyelik İZ PENCERELERİNE toplar.

Neden pencere? features.py'de bir satır = bir izin BİR karesi. Modele bunu doğrudan vermiyoruz:
  - Davranış zaman ister: bisikletli tek karede değil, sürekli hızlı olmasıyla belli olur;
    tek karelik hız sıçraması gürültüdür.
  - Ardışık kareler neredeyse aynıdır: kare kare beslersek model aynı bilgiyi 10-25 kez görür.
Bu yüzden her izi 1 sn'lik, 0,5 sn kayan pencerelere bölüyoruz; her pencere TEK satır olur.
Isolation Forest'ın (4.2b) gördüğü veri seti bu tablodur.

    iz 7:  kare 1 ──────────────────────────── kare 60       (Ped2, 10 fps → 6 sn)
           [pencere 1: kare 1-10]
                [pencere 2: kare 6-15]          ← 5 kare (0,5 sn) kayarak, üst üste biner
                     [pencere 3: kare 11-20] ...

Bir pencerenin öznitelikleri (modele GİREN sütunlar, FEATURES):
    speed_mean   ortalama hız (boy/sn)               → sürekli hızlı: bisiklet, araba
    speed_max    en yüksek hız                       → kısa koşu
    speed_std    hızın standart sapması              → durup kalkma, düzensiz tempo
    accel_max    en büyük |ivme| (boy/sn²)           → ani hızlanma / fren
    turn_mean    ortalama |yön değişimi| (°/sn)      → zikzak, ani dönüş
Bilerek GİRMEYENLER: konum ve yön (ilk model hareketin BİÇİMİNE baksın; Faz 7'de ayrı deney),
sınıf (train'de hep "person" → sabit sütundan model bir şey öğrenemez), kutu boyu h_s
(kameraya uzaklığa bağlı, sahneye özgü).

Kimlik sütunları (META) modele girmez; 4.3'te "bu skor kimin, hangi anı, hangi kareler" diye
geri dönmek için taşınır.

Atılanlar:
  - track_static izler: dedektörün "insan" sandığı direk/tabela (features.py'de işaretli;
    kurallarda da atılıyor). Duran GERÇEK insan atılmaz: yürüyerek gelmiştir, işaretli değildir.
  - 1 sn'den kısa izler: tek pencere bile dolduramaz (ayrıca saymıyoruz, kendiliğinden düşer).
  - %80'den az dolu pencereler: iz o arada koptuysa yarım pencere yanlış ortalama verir.

Kullanım (proje kökünden; çıktı girdinin kardeş klasörüne: .../<bölüm>/windows/):
    python src/windows.py outputs/UCSDped2/train/features/*.csv
    python src/windows.py outputs/UCSDped2/test/features/*.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paths import sibling_dir   # 4.1: çıktı girdinin kardeş klasörüne

# Pencere ölçüleri SANİYE cinsinden (fps'ten bağımsız); kareye çevirme klip başına yapılır.
# 1 sn: insan adımı ~0,5 sn → bir pencere ~2 adım görür; Avenue'da ortalama iz ömrü 3,3 sn
# olduğu için daha uzun pencere kısa izlerin çoğunu tamamen kaybettirirdi.
WINDOW_S = 1.0
# 0,5 sn adım: pencereler yarı yarıya örtüşür → hiçbir an iki pencerenin "arasında" kalmaz.
STEP_S = 0.5
# Pencerenin beklenen kare sayısının en az bu oranı gerçek satır olmalı.
MIN_COVERAGE = 0.8

FEATURES = ["speed_mean", "speed_max", "speed_std", "accel_max", "turn_mean"]
META = ["clip", "track_id", "track_class", "frame_start", "frame_end", "t_start", "t_end", "n_rows"]


def clip_fps(df):
    """Klibin fps'i, tablonun kendisinden: trajectory.py time_s = (frame − 1) / fps yazıyor,
    yani fps = (frame − 1) / time_s. İlk kare (time_s = 0) bölmeye giremez → dışarıda.
    Medyan: tek bir yuvarlama farkı sonucu oynatmasın (time_s 3 ondalıkla yazılı)."""
    later = df[df["time_s"] > 0]
    return float(np.median((later["frame"] - 1) / later["time_s"]))


def _window_row(w):
    """Bir pencerenin (satır alt kümesi) özet öznitelikleri."""
    speed = w["speed_h"].to_numpy(float)
    # İvme ve yön değişimi İŞARETLİ (features.py): sağa/sola, hızlanma/yavaşlama bizim için
    # aynı derecede ilginç. İşaretli ortalama zikzakta +40 ile −40'ı birbirine sıfırlardı → mutlak.
    accel = np.abs(w["accel_h"].to_numpy(float))
    turn = np.abs(w["heading_change"].to_numpy(float))
    # Duran karede yön değişimi NaN (features.py: hız < 0,1 boy/sn → yön tanımsız).
    # Ortalama yalnız hareketli karelerden; pencerenin TAMAMI duruyorsa 0: duran biri dönmüyor.
    turn = turn[~np.isnan(turn)]
    return {
        "speed_mean": speed.mean(),
        "speed_max": speed.max(),
        "speed_std": speed.std(),          # ddof=0: pencerenin kendi yayılımı (örneklem değil)
        "accel_max": np.nanmax(accel) if np.isfinite(accel).any() else 0.0,
        "turn_mean": turn.mean() if len(turn) else 0.0,
    }


def window_table(feats, clip):
    """Bir klibin öznitelik tablosundan pencere tablosu (bir satır = bir izin bir penceresi).

    Pencereler KARE numarasıyla kuruluyor, saniyeyle değil: kare tam sayı → "bu kare pencerede
    mi?" sorusu ondalık yuvarlama hatasına düşmez. Saniye → kare çevirisi burada, klip başına.
    """
    if feats.empty:
        return pd.DataFrame(columns=META + FEATURES)
    fps = clip_fps(feats)
    length = round(WINDOW_S * fps)          # 10 fps → 10 kare, 25 fps → 25, 30 fps → 30
    step = max(1, round(STEP_S * fps))      # 10 fps → 5 kare, 25 fps → 12 (0,48 sn), 30 → 15
    min_rows = MIN_COVERAGE * length

    rows = []
    moving = feats[~feats["track_static"].astype(bool)]     # durağan nesneler dışarıda
    for track_id, g in moving.groupby("track_id"):
        g = g.sort_values("frame")
        frames = g["frame"].to_numpy()
        # Pencere başlangıçları: izin ilk karesinden itibaren step'er step'er, pencerenin SONU
        # izin son karesini aşmayacak kadar. 1 sn'den kısa izde range boş → hiç pencere yok.
        for f0 in range(frames[0], frames[-1] - length + 2, step):
            # searchsorted: sıralı dizide [f0, f0 + length) aralığının satır sınırları.
            # Maske kurmaktan hızlı; aynı sonuç.
            a, b = np.searchsorted(frames, [f0, f0 + length])
            if b - a < min_rows:            # iz bu arada koptu (> 1 sn boşluk) → yarım pencere
                continue
            w = g.iloc[a:b]
            rows.append({"clip": clip, "track_id": track_id,
                         "track_class": w["track_class"].iloc[0],     # iz düzeyinde tek sınıf
                         "frame_start": int(w["frame"].iloc[0]), "frame_end": int(w["frame"].iloc[-1]),
                         "t_start": w["time_s"].iloc[0], "t_end": w["time_s"].iloc[-1],
                         "n_rows": b - a, **_window_row(w)})
    return pd.DataFrame(rows, columns=META + FEATURES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Öznitelik CSV'lerinden 1 sn'lik iz pencereleri üretir.")
    parser.add_argument("features", nargs="+", help="bir veya birden çok öznitelik CSV'si")
    parser.add_argument("--out-dir", default=None,
                        help="pencere CSV'lerinin klasörü (verilmezse girdinin yanındaki windows/)")
    args = parser.parse_args()

    total = 0
    for path in args.features:
        feats = pd.read_csv(path)
        clip = Path(path).stem                       # UCSDped2_Train001 (olay tablosundaki clip ile aynı)
        win = window_table(feats, clip)
        out_dir = Path(args.out_dir) if args.out_dir else sibling_dir(path, "windows")
        out_dir.mkdir(parents=True, exist_ok=True)
        win.to_csv(out_dir / Path(path).name, index=False, float_format="%.3f")
        n_static = feats.loc[feats["track_static"].astype(bool), "track_id"].nunique()
        print(f"{clip}: {feats['track_id'].nunique()} iz ({n_static} durağan) → "
              f"{win['track_id'].nunique()} izden {len(win)} pencere")
        total += len(win)
    print(f"TOPLAM: {total} pencere")
