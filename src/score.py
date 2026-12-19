"""
score.py - Faz 4, Adım 4.3: eğitilmiş modelle test pencerelerini skorlar, alarm verir ve her pencere
için "hangi öznitelik normalden en çok saptı" bilgisini yazar.

Girdi: outputs/<veriseti>/test/windows/*.csv             (windows.py)
       outputs/<veriseti>/train/models/<model>.joblib     (model.py: model + eşik)
       outputs/<veriseti>/train/models/<model>_oof.csv   (model.py: train pencereleri + OOF skorları)
Çıktı: outputs/<veriseti>/test/scores/<model>/<klip>.csv (bir satır = bir pencere)

Eklenen sütunlar (pencere tablosunun META + FEATURES sütunlarına ek):
    score        modelin anomali skoru (model.anomaly_score: yüksek = anormal)
    score_pct    bu skor, train'deki normal pencerelerin OOF skorları arasında hangi yüzdelikte
    alarm        score > eşik
    pct_<öz.>    her özniteliğin train yüzdeliği (5 sütun)
    top_feature  normalden en uzak öznitelik, top_dir: "yüksek" / "düşük", top_pct: onun yüzdeliği
    reason       kısa gerekçe (yalnız alarm satırlarında), ör. "ortalama hız yüksek (yüzdelik 99,8)"

1) Yüzdelik: bir değer normalin neresinde?
   Train'deki normal pencereler sıraya dizilir; değerden küçük olanların oranı yüzdeliktir.
       yüzdelik 50   : tam ortada, sıradan
       yüzdelik 99,8 : normal pencerelerin neredeyse hepsinden büyük
       yüzdelik 0,9  : neredeyse hepsinden küçük
   Eşitlik: değere EŞİT train değerleri yarı yarıya sayılır (orta sıra). Bu önemli, çünkü bazı
   sütunlarda çok sayıda aynı değer var (ör. tamamen duran pencerede dönüş = 0). Eşitleri hep
   "küçük" saysaydık 0 değeri yapay olarak yüksek, hep "büyük" saysaydık yapay olarak düşük çıkardı.

2) Neden iki yönlü?
   Sapma = |yüzdelik − 50|, yani ortadan uzaklık. Normalden çok YÜKSEK de olabilir, çok DÜŞÜK de.
   Ped2 Test001'deki bisikletlinin en ayırt edici iki özelliği: ortalama hızı yüzdelik 99,8 (yüksek),
   hız dalgalanması yüzdelik 0,9 (düşük: yaya adım attıkça hızı oynar, bisiklet dümdüz gider).

3) Bu açıklama NE DEĞİL?
   Modelin iç gerekçesi değil. IF/LOF skoru beş özniteliğe birlikte bakarak verir; biz alarmdan
   SONRA "bu pencerenin hangi değeri normalden en uzak?" diye soruyoruz. Çoğu zaman ikisi örtüşür
   (bisikletlide hız), ama bir pencere tek tek sıradan değerlerin ALIŞILMADIK BİRLEŞİMİYLE de
   alarm alabilir; o zaman top_pct ılımlı çıkar (ör. 85). Raporda bu sınır açıkça yazılacak.
   Karşılığında yöntem basit, modelden bağımsız (IF ve LOF'ta aynı) ve operatörün anlayacağı dilde.

4) Eşik
   Varsayılan: modelle birlikte kaydedilen eşik (model.py, train OOF skorlarının %99'u).
   --pct 99.9 verilirse eşik aynı OOF skorlarından yeniden hesaplanır (test'e bakılmaz).
   score_pct sütunu sayesinde başka bir eşik sonradan tabloya bakarak da uygulanabilir
   (Faz 7 değerlendirmesi, Faz 6 arayüzündeki hassasiyet ayarı).

Kullanım (proje kökünden):
    python src/score.py outputs/UCSDped2/test/windows/*.csv --model lof
    python src/score.py outputs/Avenue/test/windows/*.csv --model iforest --pct 99.9

"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model import MODEL_NAMES, anomaly_score # skor tanımı tek yerde (model.py)
from paths import sibling_dir
from windows import FEATURES, META

# Gerekçe cümlesindeki adlar. Faz 5 bunları operatör diline ("hız sınırının ~2 katı") çevirecek;
# burada amaç tabloyu okuyan kişinin sütun adını çözmek zorunda kalmaması.
FEATURE_NAMES = {
    "speed_mean": "ortalama hız",
    "speed_max": "en yüksek hız",
    "speed_std": "hız dalgalanması",
    "accel_max": "ivme",                 # hızlanma ya da yavaşlama; "düşük" = çok düzgün, sabit tempolu hareket
    "turn_mean": "dönüş",
}

def percentile_rank(reference, values):
    """values'taki her değerin, reference dağılımındaki yüzdeliği (0-100), eşitler yarı sayılır.

    reference SIRALI olmalı. searchsorted sıralı dizide bir değerin nereye gireceğini bulur:
        side="left" -> değerden KESİN küçük olanların sayısı
        side="right" -> değerden küçük YA DA EŞİT olanların sayısı
    İkisinin ortalaması = küçükler + eşitlerin yarısı (orta sıra). Döngü yok, binlerce değer tek seferde
    """
    below = np.searchsorted(reference, values, side="left")
    below_or_equal = np.searchsorted(reference, values, side="right")
    return 100.0 * (below + below_or_equal) / 2 / len(reference)


def explain(df, train):
    """Her pencere için 5 özniteliğin train yüzdeliği + en çok sapan öznitelik.

    df, train: FEATURES sütunlarını içeren tablolar (test pencereleri, train pencereleri).
    Döndürür: pct_<öznitelik> sütunları ve top_feature / top_dir / top_pct (df ile aynı satır sırası).
    """
    out = pd.DataFrame(index=df.index)
    for f in FEATURES:
        out[f"pct_{f}"] = percentile_rank(np.sort(train[f].to_numpy(float)), df[f].to_numpy(float))
    pct = out[[f"pct_{f}" for f in FEATURES]].to_numpy()
    # Ortadan (50) uzaklık; argmax her satırda en uzak sütunun sırasını verir. Eşitlikte ilk sütun
    # (FEATURES sırası) kazanır: ortalama hız önce gelir, operatör için en anlaşılır olanı da o.
    top = np.abs(pct - 50).argmax(axis=1)
    top_pct = pct[np.arange(len(pct)), top]
    out["top_feature"] = np.array(FEATURES)[top]
    out["top_dir"] = np.where(top_pct > 50, "yüksek", "düşük")
    out["top_pct"] = top_pct
    return out


def reason_text(feature, direction, pct):
    """Ör. "ortalama hız yüksek (yüzdelik 99,8)". Ondalık virgülle: rapor ve arayüz Türkçe."""
    return f"{FEATURE_NAMES[feature]} {direction} (yüzdelik {pct:.1f})".replace(".",",")


def score_table(windows, bundle, train, threshold):
    """Bir klibin pencere tablosuna skor, alarm ve açıklama sütunlarını ekler."""
    if windows.empty:
        return windows.reindex(columns=list(windows.columns) + ["score", "score_pct", "alarm"])
    # Sütun SIRASI modelin eğitildiği sırayla aynı olmalı; joblib'de saklanan listeyi kullanıyoruz.
    X = windows[bundle["features"]].to_numpy(float)
    out = windows.copy()
    out["score"] = anomaly_score(bundle["model"], X)
    out["score_pct"] = percentile_rank(np.sort(train["score_oof"].to_numpy(float)), out["score"])
    out["alarm"] = out["score"] > threshold
    out = out.join(explain(windows, train))
    # Gerekçe yalnız alarm satırında: normal bir pencereye "neden" yazmak operatörü yanıltır
    # (her pencerenin bir "en uç" özniteliği vardır, ama alarm yoksa anlamı yoktur).
    out["reason"] = ""
    alarm_rows = out["alarm"]
    out.loc[alarm_rows, "reason"] = [reason_text(f, d, p) for f, d, p in out.loc[alarm_rows, ["top_feature", "top_dir", "top_pct"]].to_numpy()]
    return out


def default_model_dir(windows_path):
    """Test penceresinden aynı veri setinin train modellerine:
        outputs/Avenue/test/windows/Avenue_01.csv
        .parents[2] = outputs/Avenue -> outputs/Avenue/train/models
    Model HER ZAMAN train'den gelir: test dosyası verilse bile test'le eğitilmiş bir model aranmaz.
    """
    return Path(windows_path).parents[2] / "train" / "models"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test pencerelerini skorlar, alarm ve gerekçe yazar.")
    parser.add_argument("windows", nargs="+", help="test pencere CSV'leri (windows.py çıktısı)")
    parser.add_argument("--model", default="iforest", choices=MODEL_NAMES)
    parser.add_argument("--model-dir", default=None,
                        help="model klasörü (verilmezse outputs/<veriseti>/train/models)")
    parser.add_argument("--pct", type=float, default=None,
                        help="eşiği train OOF skorlarının bu yüzdeliğinden yeniden seç (ör. 99.9)")
    parser.add_argument("--out-dir", default=None,
                        help="çıktı klasörü (verilmezse girdinin yanındaki scores/<model>/)")
    args = parser.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else default_model_dir(args.windows[0])
    bundle = joblib.load(model_dir / f"{args.model}.joblib")
    train = pd.read_csv(model_dir / f"{args.model}_oof.csv")
    if bundle["features"] != FEATURES:      # windows.py değişip model eski kaldıysa sessizce yanlış skorlamasın
        raise SystemExit(f"Model {bundle['features']} ile eğitilmiş, windows.py {FEATURES} üretiyor: modeli yeniden eğitin.")

    if args.pct is None:
        threshold, pct_used = bundle["threshold"], bundle["threshold_pct"]
    else:
        threshold, pct_used = float(np.percentile(train["score_oof"], args.pct)), args.pct
    print(f"Model: {model_dir / (args.model + '.joblib')}  eşik {threshold:.3f} (train OOF %{pct_used})")

    all_alarms = []
    n_total = 0
    for path in args.windows:
        windows = pd.read_csv(path)
        scored = score_table(windows, bundle, train, threshold)
        out_dir = Path(args.out_dir) if args.out_dir else sibling_dir(path, "scores") / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        scored.to_csv(out_dir / Path(path).name, index=False, float_format="%.3f")

        n_total += len(scored)
        alarms = scored[scored["alarm"]] if len(scored) else scored
        all_alarms.append(alarms)
        # Klip özeti: en yüksek skorlu alarm ve gerekçesi → gözle kontrol için hangi iz/kareye bakılacak
        line = f"{Path(path).stem}: {len(scored)} pencere, {len(alarms)} alarm ({alarms['track_id'].nunique() if len(alarms) else 0} iz)"
        if len(alarms):
            worst = alarms.loc[alarms["score"].idxmax()]
            line += (f" | en yüksek: ID {worst['track_id']} kare {worst['frame_start']}–{worst['frame_end']}"
                     f" skor {worst['score']:.2f}, {worst['reason']}")
        print(line)

    alarms = pd.concat(all_alarms, ignore_index=True)
    print(f"TOPLAM: {n_total} pencere, {len(alarms)} alarm (%{100 * len(alarms) / max(n_total, 1):.1f})")
    if len(alarms):
        # Alarmların gerekçe dağılımı: hangi öznitelik kaç alarmın "en uç" değeri?
        counts = (alarms["top_feature"].map(FEATURE_NAMES) + " " + alarms["top_dir"]).value_counts()
        print("Gerekçe dağılımı: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    print(f"Yazıldı: {sibling_dir(args.windows[0], 'scores') / args.model if not args.out_dir else args.out_dir}/")


