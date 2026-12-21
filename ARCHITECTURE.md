# ARCHITECTURE

## Genel akış
```
Video
  → YOLO (tespit, detection.py)
  → takipçi: OC-SORT varsayılan (takip, kalıcı ID, tracking.py)
  → yörünge CSV'si (trajectory.py)
  → öznitelik çıkarma (yörüngeden)
        ├── Kanal A: kurallar (zones.py bölgeleri + rules.py durum makinesi; giriş, hız, yön, oyalanma)
        └── Kanal B: 1 sn iz pencereleri (windows.py) → tek-sınıf model, yalnız normalle
                     eğitilir (model.py: IF / LOF) → test skoru + gerekçe (score.py)
  → geç füzyon (ağırlıklı)
  → açıklanabilir alarm
  → olay günlüğü (SQLite) + arayüz (PySide6)
```

## Modüller (dosyalar)
| Dosya | Görev |
|---|---|
| `detection.py` | YOLO ile nesne tespiti |
| `tracking.py` | tespitlerden kimlik atama; takipçi swappable (OC-SORT varsayılan, ByteTrack), bekleme süresi saniye cinsinden |
| `paths.py` | çıktı yolu kuralı tek yerde: `outputs/<veriseti>/<bölüm: train\|test>/<aşama>/<veriseti>_<klip>.<uzantı>` |
| `trajectory.py` | takip sonucunu klip başına yörünge CSV'sine yazar (`outputs/<veriseti>/<bölüm>/trajectories/`) |
| `visualize.py` | kutu + ID + ayak noktası + iz çizili video; --zones bölgeler, --events onaylı alarmlar (kırmızı + gerekçe şeridi) |
| `zones.py` | bölge (poligon) tanımı: sahne JSON'u, ayak noktası içeride mi, sınıra uzaklık; tıklama aracı (köşeler + izinli yön okları) |
| `features.py` | yörüngeden öznitelik: hız, ivme, yön, yön değişimi, bölgeye mesafe, kalış süresi |
| `rules.py` | Kanal A: ortak süreklilik durum makinesi (Persistence) + kurallar: yasak bölgeye giriş, hız, yön ihlali, oyalanma; gerekçe cümlesi; eşik kalibrasyonu (--calibrate); klip başına ve tek tabloda olaylar |
| `windows.py` | Kanal B'nin veri seti: her izi 1 sn'lik (0,5 sn kayan) pencerelere böler, pencere başına 5 öznitelik (hız ort./maks/std, maks ivme, ort. dönüş) |
| `model.py` | Kanal B: tek-sınıf model (Isolation Forest / LOF) yalnız normal train pencereleriyle; eşik klip katlı OOF skorlarının %99'u; stretch: LSTM-AE |
| `score.py` | Kanal B: test pencerelerine skor + alarm + en çok sapan öznitelik (train yüzdeliği, iki yönlü) ve gerekçe; `--pct` ile çalışma noktası |
| `fusion.py` | model alarm pencerelerini olaylara çevir; kural ve model olaylarını eşleştirip seviye ver (kırmızı/turuncu/sarı) + gerekçe üret |
| `db.py` | SQLAlchemy ORM, olay günlüğü (SQLite) |
| `ui.py` | PySide6 arayüz; video işleme QThread'de |
| `evaluate.py` | Ped2 test + gt ile metrikler, kanal karşılaştırması |

## Veri biçimleri
- **Yörünge (CSV):** `frame, time_s, track_id, class, conf, x_foot, y_foot, x1, y1, x2, y2`
  (koordinatlar orijinal kare pikseli; time_s = (frame − 1) / fps)
- **Öznitelik:** `track_id, frame, speed, accel, heading, heading_change, dist_to_zone, dwell`
- **Kural olayı (Kanal A, `rules.py`):** `clip, zone, zone_type, track_id, class, event, t_start, t_alarm, t_end,
  dwell_s, frame_start, frame_alarm, frame_end, peak, max_depth_h, closed, reason`
  (event ∈ giris, bolgede_goruldu, hiz, yon_ihlali, oyalanma)
- **Pencere (Kanal B, `windows.py`):** `clip, track_id, track_class, frame_start, frame_end, t_start, t_end, n_rows,
  speed_mean, speed_max, speed_std, accel_max, turn_mean`
- **Model skoru (Kanal B, `score.py`):** pencere sütunları + `score, score_pct, alarm, pct_<öznitelik> (×5),
  top_feature, top_dir, top_pct, reason` → `outputs/<veriseti>/test/scores/<model>/`
- **Model olayı (Kanal B, `fusion.py`):** kural olayı sütunları (`clip` hariç; event = olagandisi) + `score_pct, top_feature,
  top_dir, top_pct, n_windows` → `outputs/<veriseti>/test/model_events/<model>/`
- **Olay (DB, Faz 6):** `timestamp, track_id, class, event_type, score, reason, zone_id`

## Anahtar tasarım ilkeleri (detay → DECISIONS.md)
- Sabit kamera → piksel = bölge; kamera hareketi telafisi yok.
- Nesne konumu = **ayak noktası** (bbox alt-ortası), yer düzlemi için doğru.
- Hibrit: kural (açıklanabilir, net olaylar) + öğrenilmiş model (kuralla yakalanmayan sapma).
- Açıklanabilirlik **yapıca**: hangi kanal/öznitelik tetikledi → gerekçe cümlesi.
- Eğitim **sadece normalle** (unsupervised); anomali **yalnızca testte** görülür.
