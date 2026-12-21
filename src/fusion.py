"""
fusion.py — Faz 5: iki kanalı (kurallar + model) tek, açıklanabilir alarm listesinde birleştirir.
Bu sürüm Adım 5.1: model kanalının alarm PENCERELERİNİ OLAYLARA çevirir.
(5.2: kural olaylarıyla eşleştirme + seviye, 5.3: operatör dilinde gerekçe → aynı dosyaya eklenecek.)

Girdi : outputs/<veriseti>/test/scores/<model>/<klip>.csv        (score.py: bir satır = bir pencere)
Çıktı : outputs/<veriseti>/test/model_events/<model>/<klip>.csv  (bir satır = bir OLAY)

1) Neden pencere değil olay?
   score.py her izi 0,5 sn'de bir skorluyor. 5 sn boyunca hızlı giden bir bisikletli ~9 pencerede
   alarm alır; operatör için bu 9 uyarı değil TEK olaydır. Kural kanalı da olay yazıyor (rules.py),
   yani iki kanalı eşleştirmek için (5.2) modelin de aynı birimle konuşması gerekiyor.

2) Hangi pencereler birleşir?
   Aynı izin alarm pencereleri zamanda örtüşüyor ya da birbirine DEĞİYORSA aynı olay. Ped2 (10 fps):
       pencere A: kare  1–10  alarm
       pencere B: kare  6–15  alarm      → A ile örtüşüyor: aynı olay
       pencere C: kare 11–20  normal     (skor bir an eşiğin altına indi)
       pencere D: kare 16–25  alarm      → B 15'te bitti, D 16'da başlıyor, değiyor: aynı olay
       pencere H: kare 36–45  alarm      → arada boşluk var: YENİ olay
   Yani aradaki tek pencerelik düşüş olayı bölmez, daha uzun bir normal dönem böler.
   Tek pencerelik olaylar burada ATILMAZ, n_windows sütununda işaretli kalır: tablo modelin söylediği
   her şeyi saklar, hangisinin operatöre gösterileceğine 5.2 (seviye) karar verir.

3) Sütunlar: rules.py'nin olay tablosuyla AYNI adlar ve anlamlar, 5.2'de alt alta konabilsin.
   Farklı yorumlananlar:
     event        "olagandisi" (tek tür; ne olduğunu reason söyler)
     zone         "-"  (modelin bölgesi yok; hız kuralı da böyle yazıyor)
     frame_alarm  İLK alarm penceresinin SONU. Model o pencerenin tamamını görmeden skor veremez,
                  yani canlı çalışsaydı uyarı en erken o karede çıkardı.
     peak         olaydaki en yüksek model skoru (kurallarda: en yüksek hız / en büyük sapma)
     closed       True: iz devam ederken davranış bitti; False: olay sürerken iz bitti
   Modele özel ekler: score_pct, top_feature, top_dir, top_pct, n_windows.
   Gerekçe, olayın EN YÜKSEK skorlu penceresinden alınır: olayın en belirgin anı orası.

Kullanım (proje kökünden):
    python src/fusion.py outputs/UCSDped2/test/scores/lof/*.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paths import sibling_dir
from rules import COLUMNS as RULE_COLUMNS  # olay tablosunun ortak sütunları TEK yerde (rules.py)

MODEL_EXTRA = ["score_pct", "top_feature", "top_dir", "top_pct", "n_windows"]
EVENT_COLUMNS = RULE_COLUMNS + MODEL_EXTRA


def group_windows(alarms):
    """Bir izin alarm pencerelerini (başlangıca göre SIRALI) olaylara böler: her satıra olay numarası.

    Pencerelerin hepsi aynı uzunlukta olduğu için sıradaki pencereyi bir öncekiyle kıyaslamak yeter:
       sonraki başlangıç ≤ önceki bitiş + 1  → örtüşüyor ya da değiyor → aynı olay
        değilse                                → yeni olay başlıyor
    cumsum: True'ları (1) toplaya toplaya gider, her "yeni olay" işaretinde numara bir artar.
        yeni?  [F, F, T, F, T]  →  olay no [0, 0, 1, 1, 2] 
    """
    previous_end = alarms["frame_end"].shift(1)              # ilk satırda NaN (öncesi yok)
    starts_new = alarms["frame_start"] > previous_end + 1   # NaN ile kıyas -> False -> olay 0
    return starts_new.cumsum()


def model_events(scores):
    """Bir klibin skor tablosundan (score.py) model olayları. Alarm yoksa boş ama sütunlu tablo."""
    events = []
    if len(scores):
        for track_id, track in scores.groupby("track_id"):
            alarms = track[track["alarm"].astype(bool)].sort_values("frame_start")
            if alarms.empty:
                continue
            track_end = track["frame_end"].max()                # izin son penceresinin bittiği kare
            for _, g in alarms.groupby(group_windows(alarms)):
                first, last = g.iloc[0], g.iloc[-1]
                top = g.loc[g["score"].idxmax()]                # olayın en belirgin penceresi
                events.append({
                    "zone": "-", "zone_type": "-",
                    "track_id": track_id, "class": first["track_class"], "event": "olagandisi",
                    "t_start": first["t_start"], "t_alarm": first["t_end"], "t_end": last["t_end"],
                    "dwell_s": last["t_end"] - first["t_start"],
                    "frame_start": first["frame_start"], "frame_alarm": first["frame_end"],
                    "frame_end": last["frame_end"],
                    "peak": top["score"], "max_depth_h": np.nan,
                    "closed": bool(track_end > last["frame_end"]),
                    "reason": top["reason"],
                    "score_pct": top["score_pct"], "top_feature": top["top_feature"],
                    "top_dir": top["top_dir"], "top_pct": top["top_pct"],
                    "n_windows": len(g),
                })
    table = pd.DataFrame(events, columns=EVENT_COLUMNS)
    return table.sort_values(["frame_start", "track_id"], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model alarm pencerelerini olaylara çevirir (5.1).")
    parser.add_argument("scores", nargs="+", help="skor CSV'leri (score.py çıktısı)")
    parser.add_argument("--out-dir", default=None,
                        help="çıktı klasörü (verilmezse .../<bölüm>/model_events/<model>/)")
    args = parser.parse_args()

    n_windows = n_events = 0
    for path in args.scores:
        path = Path(path)
        scores = pd.read_csv(path)
        events = model_events(scores)
        # Skorlar bir kat daha derinde (scores/<model>/X.csv). sibling_dir'e dosyayı değil KLASÖRÜNÜ
        # verince (scores/lof) yine bölüm klasörüne çıkılır: .../test/model_events; model adı eklenir.
        out_dir = Path(args.out_dir) if args.out_dir else \
            sibling_dir(path.parent, "model_events") / path.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        events.to_csv(out_dir / path.name, index=False, float_format="%.3f")

        n_alarm = int(events["n_windows"].sum())
        n_windows += n_alarm
        n_events += len(events)
        print(f"{path.stem}: {n_alarm} alarm penceresi → {len(events)} olay")
        for e in events.to_dict("records"):
            print(f"    ID {e['track_id']} ({e['class']}) {e['t_start']:.1f}–{e['t_end']:.1f} sn,"
                  f" skor {e['peak']:.2f}: {e['reason']}")
    print(f"TOPLAM: {n_windows} alarm penceresi → {n_events} olay")
    print(f"Yazıldı: {out_dir}/")

