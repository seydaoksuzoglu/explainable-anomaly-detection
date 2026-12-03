"""
paths.py - Faz 4, Adım 4.1: çıktı klasör düzeni. Çıktının nereye yazılacağı tek yerde.

Sorun: Eskiden her aşama düz bir klasöre yazılıyordu (outputs/trajectories/, outputs/features/ ...) ve dosya adı "<veri_seti>_<klip>" idi. Avenue'nun eğitim ve test videoları
aynı adları taşıyor (training_videos/01.avi ve testing_videos/01.avi) -> ikisi de Avenue_01.csv oluyor, sonra yazılan öncekinin üstüne yazılıyordu. Faz 4'te Isolation Forest
train özniteliklerinden öğrenip test özniteliklerini puanlayacağı için ikisinin ayrı durması gerek.

Düzen:
    outputs/<veriseti>/<bölüm>/<aşama>/<veriseti>_<klip>.<uzantı>
    ör. outputs/Avenue/train/features/Avenue_01.csv
        outputs/Avenue/test/features/Avenue_01.csv
    aşama: trajectories · features · windows · events · videos

İki kural yetiyor
    1) Zincirin BAŞI (trajectory.py, visualize.py) veri kaynağının yolundan konumu çıkarır:
         data/Avenue/training_videos/01.avi → veriseti "Avenue", bölüm "train"
    2) Sonraki aşamalar (features.py, rules.py) kaynağı bilmez, yalnız bir önceki aşamanın CSV'sini görür. Onlar çıktıyı girdinin KARDEŞ klasörüne yazar:
         outputs/Avenue/train/trajectories/Avenue_01.csv → outputs/Avenue/train/features/
     Böylece train'den gelen dosya train'de, test'ten gelen test'te kalır; hiçbir betiğe
     "bu hangi bölüm?" diye ayrıca söylemek gerekmez.

İşin hepsi Path nesnesinin üç özelliğine dayanıyor. Önce onu açıklayalım. parent, parents, name, stem
Örn. yol: data/Avenue/training_videos/01.avi
Bir yolu klasör klasör yukarı çıkılan bir merdiven gibi düşün.

İfade         | Sonuç                       | Anlamı
p.name        | 01.avi                      | En sondaki parça (dosya adı)
p.stem        | 01                          | Aynı parça, uzantısız
p.parent      | data/Avenue/training_videos | Bir üst klasör
p.parent[0]   | data/Avenue/training_videos | parent ile aynı şey
p.parents[1]  | data/Avenue                 | iki üst klasör
p.parents[2]  | data                        | Üç üst klasör

parents[k] --> bir yol döndürür, sonuna .name eklersen o yolun son parçasını alırsın:
    - p.parent.name --> training_videos (bölüm klasörü)
    - p.parents[1].name  --> Avenue (veri seti adı)
"""

from pathlib import Path

OUTPUT_ROOT = Path("outputs")


def clip_name(source):
    """Kaynaktan çakışmayan klip adı: iki üst klasörün adı + klibin adı.
        data/UCSDped2/Test/Test001             -> UCSDped2_Test001
        data/Avenue/testing_videos/01.avi      -> Avenue_01
        data/MOT17/train/MOT17-09-FRCNN        -> MOT17_MOT17-09-FRCNN
    (.stem = uzantısız ad: "01.avi" → "01"; klasörde adın kendisi.)
    Eskiden trajectory.py'deki default_csv_name içindeydi; video adı da aynı kuralı kullansın diye
    buraya taşındı.
    """
    source = Path(source)  # metin gelse bile Path'e çevir.
    return f"{source.parents[1].name}_{source.stem}"


def split_of(source):
    """Kaynağın bölümü, veri setinin kendi klasör adından: "train", "test" ya da None.

    Veri setleri bölümü farklı adlandırıyor: UCSD "Train"/"Test", Avenue "training_videos"/
    "testing_videos", MOT17 "train". Hepsinde klasör adı "train" ya da "test" kelimesini içeriyor;
    büyük/küçük harf farkını lower() ile siliyoruz. Hiçbiri değilse (ör. arayüzden yüklenen
    kamera.mp4) bölüm yoktur → None.
    Not: MOT17'nin "train"i veri setinin kendi adı; biz onu takip ölçümünde kullanıyoruz, ama
    klasörde veri setinin adlandırmasını koruyoruz ki yol veriye bakınca tahmin edilebilsin."""
    folder = Path(source).parent.name.lower()  # training_videos (UCSD'de "Train" --> "train")
    if "train" in folder:
        return "train"
    if "test" in folder:
        return "test"
    return None


def output_dir(source, stage, root=OUTPUT_ROOT):
    """Zincirin başı için: kaynaktan aşama klasörünü bulur.
        output_dir("data/Avenue/training_videos/01.avi", "trajectories")
            → outputs/Avenue/train/trajectories
    Bölümü belli olmayan kaynak (veri seti dışı bir video) outputs/diger/<aşama>/ altına gider;
    veri setlerinin klasörlerine karışmasın."""
    split = split_of(source)
    if split is None:
        return Path(root) / "diger" / stage
    return Path(root) / Path(source).parents[1].name / split / stage


def sibling_dir(csv_path, stage):
    """Sonraki aşamalar için: girdinin kardeş klasörü.
        sibling_dir("outputs/Avenue/train/trajectories/Avenue_01.csv", "features")
            → outputs/Avenue/train/features
    .parent        = outputs/Avenue/train/trajectories   (dosyanın klasörü)
    .parent.parent = outputs/Avenue/train                (bölüm klasörü)
    Girdi --out-dir ile başka bir yere yazılmışsa (ör. demo: outputs/demo/traj/) yine onun
    kardeşine yazar (outputs/demo/features/); düzen dışı denemeler de kendi içinde toplu kalır."""
    return Path(csv_path).parent.parent / stage
    # csv_path       = outputs/Avenue/train/trajectories/Avenue_01.csv
    # .parent        = outputs/Avenue/train/trajectories
    # .parent.parent = outputs/Avenue/train
    # / "features"   = outputs/Avenue/train/features
