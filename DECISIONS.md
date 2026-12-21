# DECISIONS (karar günlüğü)

Her karar: **ne seçtik + neden + alternatif.** Savunmada "neden X?" sorularının cevabı burada.

## Sabit kamera varsayımı
Seçim: sabit güvenlik kamerası. Neden: piksel koordinatı = gerçek bölge, kamera hareketi
telafisi gerekmez, proje temiz kalır. Alternatif (İHA/hareketli kamera) = gelecek vizyonu.

## Konum = ayak noktası
Seçim: bbox alt-orta noktası. Neden: yerdeki bir bölgeyle nesnenin gerçek konumu en iyi
ayakla temsil edilir; merkez noktası yanıltır.

## Algı: YOLO + ByteTrack
Seçim: YOLO (hazır) + ByteTrack (gömülü, hafif, düşük-güvenli tespitleri de eşleştirir).
Neden: hızlı kurulum, gerçek-zamanlıya uygun; takip zorunlu (kimlik → yörünge → davranış).
Takipçi modüler: occlusion/ID-switch sorun olursa BoT-SORT (ReID) ya da karşılaştırma.
(2026-10-26 güncelleme: varsayılan takipçi OC-SORT oldu → "Tespit ve takip katmanları ayrıldı".)

## Karar katmanı: hibrit (kural + öğrenilmiş)
Seçim: kural kanalı + öğrenilmiş tek-sınıf kanalı, geç füzyon. Neden: saf kural kırılgan
(önceki projede görüldü), saf model kör alarm verir; ikisi birbirini dengeler ve
sistem açıklanabilir kalır.

## Öğrenilmiş model: önce Isolation Forest
Seçim: Isolation Forest (çekirdek), LSTM autoencoder (stretch). Neden: IF hafif, az veriyle
çalışır, açıklanabilir; "basit yeterli mi, derin ne kazandırır" karşılaştırması rapora değer
katar. Girdi = yörünge öznitelikleri (piksel değil) → hafif.

## Füzyon: geç karar füzyonu (IMADS-esintili)
Seçim: iki kanalın kararını ağırlıklı birleştir. Neden: kanal katkısı doğrudan açıklama olur
("İhlal %85 = kural 0.6 [oyalanma] + model 0.4 [anormal yörünge]").

## Veri kaydı: SQLite + SQLAlchemy ORM
Seçim: SQLite, SQLAlchemy ORM arkasında. Neden: yerel tek-kullanıcı için doğru (sunucusuz,
gömülü); ORM ile depolama soyut, gerekirse tek config ile PostgreSQL'e geçer. "SQLite basit"
itirazına karşı: bilinçli seçim + swappable mimari.

## Arayüz: PySide6
Seçim: native masaüstü (PySide6/Qt). Neden: akıcı video + etkileşimli bölge çizimi Qt'nin
güçlü yanı; yerel gözetim yazılımları zaten native masaüstüdür.

## Veri seti: UCSD Ped2 (önce)
Seçim: Ped2 (küçük, hızlı), sonra ShanghaiTech. Neden: Train = sadece normal (unsupervised'a
uygun), Test = anomali + hazır gt (etiketleme yok). Yaya sahnesi: odak insan, araç = anomali.

## Çalışma biçimi: offline-öncelik
Seçim: kayıtlı video üzerinde işle (değerlendirme için şart; canlı akış puanlanamaz).
Real-time = opsiyonel demo (sadece girdi kaynağını değiştir).

## Ortam: Python 3.11 + venv
Seçim: Python 3.11, proje içi .venv. Neden: torch/PySide6/ultralytics için olgun wheel desteği;
3.14 çok yeni (wheel eksikliği riski). venv ile proje paketleri sistemden izole.

## PyTorch ayrı kurulum (CUDA 12.8)
Seçim: torch requirements.txt dışında, pytorch.org cu128 index'inden önce kurulur. Neden:
Windows'ta pip varsayılanı CPU sürümü; RTX 5050 (Blackwell) CUDA ≥12.8 ister.

## Bağımlılıklar: minimum, faz faz
Seçim: yalnız ROADMAP'teki çekirdek paketler (+ ByteTrack için lap). pandas/matplotlib
ihtiyaç doğduğu fazda eklenecek. Neden: kapsam disiplini, gereksiz bağımlılık yok.

## Çoklu veri seti (hoca geri bildirimi, 2026-10-20)
Seçim: Ped2 ana geliştirme seti olarak kalır; Ped1, CUHK Avenue, ShanghaiTech (anomali) ve
MOT17-sabit kamera (takip) eklenir. Stretch'ten çekirdeğe alındı. Neden: tek veri seti
genellemeyi göstermez. Roller: Avenue → hızlı hareket + ters yön (Ped2'nin ölçemediği kural);
MOT17 → takip etiketli, takibi IDF1/MOTA ile sayısal ölçer; ShanghaiTech → çok sahne;
Ped1 → ucuz ek test. Sonuç: fps ve çözünürlük veri setine göre değişir → hız saniyede,
görselleştirme ölçeği ve fps kaynaktan okunur (sabit kodlanmaz).

## Görsel video: kaynağın gerçek fps'i
Seçim: çıktı video kaynağın fps'iyle yazılır; `--fps` yalnız sunum için hızlandırma.
Neden: sabit 10 fps, 30 fps'lik videoyu 3x ağır çekim yapıyordu (hoca: "oynatma yavaş").
Hızlandırılmış video gerçek hız gibi sunulmaz; çıktıda "x hızlandırılmış" yazar.

## Geliştirme ortamı: WSL2 Ubuntu 24.04 + Python 3.12 (2026-10-22)
Seçim: proje WSL2 içinde ayrı bir Ubuntu 24.04 dağıtımında, Linux diskinde (~/projects).
Neden: Windows Smart App Control imzasız DLL'leri (torch, SQLAlchemy) engelliyor, istisna listesi
yok ve bu bilgisayarda şu an kapatılması uygun değil. Ayrı dağıtım: ROS 2 kurulu 22.04 ortamından
izolasyon. Python 3.12: 24.04 varsayılanı, tüm paketler destekliyor (önceki 3.11 kararının yerine).
Veri /mnt/c yerine Linux diskinde: Windows diskinden okuma çok yavaş.

## Tespit ve takip katmanları ayrıldı (2026-10-26)
Seçim: `Detector.detect()` (N,6) dizi döndürür [x1,y1,x2,y2,güven,sınıf_no], conf=0.1; takipçi
ultralytics'ten doğrudan kurulur (`model.track()` yerine). Varsayılan OC-SORT, bekleme süresi
saniye cinsinden (3 sn → `track_buffer = sn × fps`).
Neden: hoca önerisi; her takipçi aynı tespitlerle çalışır → karşılaştırma adil. Sabit 30 kare
Avenue'da (25 fps) yalnız 1.2 sn ediyordu. OC-SORT Avenue 01+06+15'te ByteTrack'e göre ~%25 daha
az ID, %97 kapsama (geçici; MOT17 IDF1 ile kesinleşecek). Regresyon testi eski ölçümlerle birebir
aynı (ByteTrack 1.2 sn: 649 ID / 29623; OC-SORT 3 sn: 489 ID / 28799).

## Yörünge kaydı: CSV, takip bir kez yapılır (2026-10-26)
Seçim: her klip için `outputs/trajectories/<veriseti>_<klip>.csv`; sütunlar frame, time_s,
track_id, class, conf, ayak noktası (x_foot, y_foot), kutu (x1..y2).
Neden: takip yavaş (YOLO her karede), öznitelik/kural denemeleri hızlı olmalı → takip bir kez,
sonraki fazlar CSV'yi okur. time_s: farklı fps'li veri setlerinde hızı saniyede ölçmek için.
Kutu: hızı kişinin kameraya uzaklığına göre normalleştirmek ve sabit sahte kutuları ayıklamak için.
Dosya adında veri seti var (Test001 hem Ped1'de hem Ped2'de). CSV: ek paket yok, gözle kontrol edilir.

## Takipçi karşılaştırması çekirdeğe alındı, ShanghaiTech ertelendi (2026-10-27)
Seçim: takipçi karşılaştırması stretch'ten çekirdeğe (Faz 7, MOT17'de IDF1/MOTA/HOTA).
ShanghaiTech indirmesi ertelendi (vakit kalırsa).
Neden: hoca ByteTrack'i sorguladı ve katman ayrımını istedi; karşılaştırma fiilen yapıldı ama
yalnız vekil ölçütlerle (Avenue'da takip etiketi yok). Seçimi sayısal kanıta bağlamak için
kimlik etiketli MOT17 şart. ShanghaiTech çok büyük; Ped1/Ped2/Avenue genelleme için şimdilik yeterli.

## MOT17: resmî zip, yalnız sabit kamera dizileri, kaynak = dizi klasörü (2026-10-27)
Seçim: motchallenge.net'ten MOT17.zip; train'den yalnız 02, 04, 09 (sabit kamera), FRCNN kopyası.
Kaynak olarak dizi klasörü verilir (`data/MOT17/train/MOT17-02-FRCNN`): kareler img1/'den,
fps seqinfo.ini'den okunur.
Neden: test etiketleri gizli (yalnız sunucuda), etiketli olan train; model eğitmediğimiz için
train'de ölçmek adil. Üç kopyanın (DPM/FRCNN/SDP) görüntü ve gt'si aynı, tespiti kendimiz yapıyoruz.
Roboflow sürümü tespit veri seti (ID yok, kareler karışık) → takip ölçümüne uygun değil.
Dizi klasörü: img1 verilse fps okunamaz (10 sanılır, MOT17 30) ve tüm diziler "img1" adını alırdı.

## Görsel çizim ölçüleri kare boyuyla orantılı (2026-10-27)
Seçim: çizgi kalınlığı, yazı boyu, nokta yarıçapı k = max(1, çıktı yüksekliği / 480) ile çarpılır.
Neden: ölçüler 480 px (Ped2) için sabitti; 1080 px MOT17'de kutular/ID'ler okunmuyordu.
max(1, ...): küçük karelerde (Ped, Avenue) çıktı birebir aynı kalır (Ped2'de 180/180 kare aynı).

## Avenue etiketleri: resmî piksel maskeleri → kare etiketi (2026-10-27)
Seçim: CUHK'nın resmî ground_truth_demo.zip'i (testing_label_mask/N_label.mat, volLabel: kare
başına 360x640 maske). Kare "anormal" = maskede en az bir anomali pikseli var. volLabel'ın i.
elemanı = videonun i. karesi (1'den sayım, frame_no ile aynı).
Neden: resmî kaynak; maskeden türetme literatürde yaygın. Bazı çalışmaların kullandığı hazır kare
etiket dosyalarıyla sayılar biraz farklı olabilir → raporda belirtilecek.
Not: 08 ve 18 tamamen, 17 neredeyse tamamen anormal → video başına AUROC tanımsız olur;
Faz 7'de tüm kareler birleştirilerek (micro) hesaplanacak.

## Öznitelikler: pandas, önce yumuşat sonra türev, hız iki birimde (2026-10-27)
Seçim: pandas (yeni bağımlılık); konum ve kutu yüksekliği 0.5 sn'lik, zamanda ortalanmış
pencereyle yumuşatılır; türev np.gradient(x, time_s) ile (eşit olmayan aralıklar → kapanma
boşlukları doğru); hız speed_px (piksel/sn) ve speed_h (boy/sn = kutu yüksekliğine bölünmüş);
yön 0–360° (0 sağ, 90 ekranda yukarı), hız < 0.1 boy/sn ise NaN; 10 kareden kısa izler atlanır.
Neden: türev titremeyi büyütür; pencere saniyede tanımlı → fps'ten bağımsız. Boy/sn perspektifi
giderir: yaya medyanı Ped2 7.6 px/sn vs MOT17-09 81 px/sn (10 kat), ama 0.25 vs 0.29 boy/sn.
Ped2 Test001'de bisiklet 1.01 boy/sn, yaya 0.25 → 4 kat ayrışıyor. Eşikler veriden seçilecek
(beklenen "yürüme ~0.8 boy/sn" ölçülen değerlerle tutmadı). Bölgeye mesafe Faz 3'e taşındı.

## İvme, yön değişimi, izin tek sınıfı (2026-10-27)
Seçim: ivme = yumuşatılmış hızın türevi, işaretli (+ hızlanma), accel_px ve accel_h; yön değişimi
= np.unwrap'lı açının türevi (°/sn, + saat yönünün tersi), duran kişide NaN; track_class = izin
en sık sınıfı (kare bazlı class da kalır).
Neden: ikinci türev titremeyi iki kez büyütür → hız da bir kez daha yumuşatılır. unwrap olmadan
359°→1° geçişi −358° sanılır (yapay daire testinde ölçülen 45.0 °/sn = gerçek). Sınıf iz içinde
değişebiliyor (Ped2 ID 153). Bilinen sınırlılıklar: (1) yön değişimi yavaşta gürültülü: |medyan|
0.1–0.15 boy/sn'de 46 °/sn, 0.5+ boy/sn'de 18 °/sn → kurallar onu yalnız yeterli hızda kullanmalı;
(2) Ped2 Test001'de bisiklet izi (139) 67–180 arası sağlam ama sürücü 4 kısa yaya izine bölünmüş
(153, 223, 268, 335) → araç anomalisini taşıyan iz aracın kendi izi; sürücünün izine güvenilmez.

## Kısa boşluklar hesaptan önce ara değerle doldurulur (2026-10-27)
Seçim: bir iz içindeki ≤ 1 sn'lik boşluklar (eksik kareler) doğrusal ara değerle doldurulup
öznitelikler öyle hesaplanır; doldurulan satırlar tabloya yazılmaz. > 1 sn boşluklara dokunulmaz.
Neden: zamanda ortalanmış pencere boşluk kenarında tek taraflı kalıyor → yumuşatılmış konum
duruyor/fırlıyor → sahte hız düşüşü ve sıçraması (Ped2 Test001 ID 139: gerçek ~22 px/sn iken
kare 72'de 6.3, 146'da 41 → düzeltmeyle 25.0 ve 33.0). MOT17-09'da > 1 boy/sn yaya satırı 109 → 91,
|yön değişimi| %99 1003 → 668 °/sn. Boşluksuz izlerde sonuç birebir aynı. Uzun boşlukta düz çizgi
tahmin olur. Kalan uç etkisi (iz uçları, uzun boşluk kenarı ~0.25 sn) ve dedektör kutu
zıplamaları Faz 3'te süreklilik şartıyla süzülecek.

## Bölgeler: sahne başına JSON, configs/'ta; ilk sahne Ped1 (2026-10-27)
Seçim: bölgeler `configs/zones/<veriseti>.json` (frame_size + ad/tür/köşe listesi); veri seti
başına bir dosya; çizim için OpenCV tıklama aracı (Faz 6 arayüzüne kadar); içeride testi ayak
noktasıyla, shapely.contains_xy (toplu). Kendini kesen poligon reddedilir.
Neden: bir veri setinin bütün klipleri aynı sabit kameradan → bölge bir kez çizilir; data/
gitignore'da, bölge ise deneyin parçası → git'te. Ped1: maskeli 10 klipte anomaliler yolda
giden bisiklet/kaykay/araç/tekerlekli sandalye; çimene giren yaya görülmedi (maskesiz 26 klip
bilinmiyor) → çimen bölgesi çizilip 36 klipte girişlerle etiketler karşılaştırılacak.
Bulgu: Ped2 Test001'de çimendeki iki sabit nesne (ID 21, 36) "person" tespit edilmiş; hiç
hareket etmiyorlar. Giriş kuralı (dışarı→içeri geçiş) bunları yakalamaz (hep içerideler) ama
oyalanma kuralı yakalar → kurallardan önce durağan iz filtresi gerekli.

## Bölge sütunları ve durağan iz işareti (2026-10-27)
Seçim: her bölge için in_<ad> (ham) ve dist_<ad> (sınıra uzaklık / kutu yüksekliği; içeride
eksi). İz düzeyinde track_extent_h (yumuşatılmış yörüngenin kapladığı kutunun köşegeni / medyan
boy) ve track_static = extent < 0,5 boy VE medyan hız < 0,1 boy/sn. features.py --zones ile.
Neden: mesafe boy cinsinden → perspektiften bağımsız (hızdaki gibi). Durağan işaretinde yalnız
yer değiştirme yetmedi: kadraj kenarında 2-3 sn görünen yürüyenler de < 0,5 boy (Ped2 ID 3, 10,
12) → hız şartı eklendi. İşaret "sahte tespit" DEĞİL, "görüldüğü sürece yer değiştirmedi"
demek: Ped2'de direkler/sahte kaykay (21, 36, 108), MOT17-09'da çoğu gerçek ama hareketsiz insan
(vitrin arkası, bekleyen çocuk) + bir reklam afişi. → Kurallarda kesin filtre olarak
KULLANILMAYACAK; bilgi ve gerekçe için tutulur.
Bulgu (önceki notu düzeltir): Ped1'de çimene yürüme anomalisi VAR (maskesiz kliplerde):
Test011 ID 78, Test031 ID 83/101, Test009 ID 14, Test013 ID 21 → hepsi etiketli anomali
karelerinde. Çimene "giren" 31 izin çoğu sınırda titreşen (en derin ≤ 0,07 boy, 11'e kadar
içeri/dışarı geçiş) → 3.3'te debounce şart. Bazı izler bölgenin içinde başlıyor (Test009 ID 14,
Ped2 direkleri) → durum makinesinin başlangıç durumu bilinçli ele alınmalı.

## Avenue ve MOT17-09 bölgeleri; Avenue anomalileri bölge değil davranış (2026-10-27)
Seçim: configs/zones/Avenue.json (sol alttaki çimen) ve MOT17-09.json (Vodafone kapı eşiği),
kullanıcı tarafından tıklama aracıyla çizildi (WSL güncellemesi sonrası pencere açıldı).
Bulgu: Avenue'nun 21 klibinde çimene derin giren yok (en derin 0,16 boy); bölgeye değen 32 izin
çoğu sınır teması ya da çimende oturan kişi. Oturan kişi kadraj kenarında yarım göründüğü için
klip 1'de ~7 ayrı ID alıyor (iz parçalanması). Etiketle örtüşen gerçek örnekler: klip 1 k962
(kameranın dibinden geçen kişi), klip 7 k482 (koşan kişi, ID 322). → Avenue anomalileri davranış
(koşma, fırlatma, ters yön): bölge kuralı mekanizmayı gösterir, anomaliyi hız/yön öznitelikleri
ve Faz 4 modeli yakalamalı. MOT17-09 kapı şeridi çok ince (yalnız 2 iz basıyor) → daha derin çizilmeli.

## MOT17'de gerçek takip ölçümü: OC-SORT'un üstünlüğü küçük, darboğaz tespit (2026-10-27)
Ölçüm: MOT17-02/04/09 (sabit kamera), py-motmetrics, IoU ≥ 0,5, dikkat dağıtıcı GT (2,7,8,12)
ile eşleşen tahminler atıldı (MOT kuralına yakın; resmî TrackEval değil → yaklaşık).
  ByteTrack (30 kare): IDF1 0,520 · MOTA 0,458 · ID değişimi 306 · recall 0,576 · precision 0,835
  ByteTrack (3 sn)   : IDF1 0,523 · MOTA 0,458 · ID değişimi 309
  OC-SORT (3 sn)     : IDF1 0,538 · MOTA 0,463 · ID değişimi 347 · recall 0,551 · precision 0,869
Sonuç: Avenue'daki "%25 daha az ID" vekil ölçütü iyileşmeyi abartıyordu. Gerçek kazanç IDF1'de
+1,8 puan; ID değişimi ise ARTTI (306 → 347), parçalanma 598 → 986. OC-SORT daha az ama daha
kesin kutu veriyor (recall ↓, precision ↑) → "daha az ID"nin bir kısmı daha az kutudan.
Asıl darboğaz tespit: recall ~%55-58 (COCO'da eğitilmiş YOLO11s kalabalıkta/kapanmada kişileri
kaçırıyor). Görünüş (ReID) kullanılmadığı için önünden biri geçen kişinin kimliği korunamıyor
(kullanıcının Avenue gözlemi). OC-SORT varsayılan kalabilir ama seçimin gerekçesi zayıf.
Geliştirme yönleri: daha güçlü/yaya verisinde ince ayarlı dedektör, gerçek ReID modelli takipçi
(BoT-SORT / Deep OC-SORT + OSNet), çevrimdışı iz birleştirme.

## MOT17'de 9 takipçi yapılandırması: hepsi IDF1 0,52–0,54; BoT-SORT (ReID'siz) en dengeli (2026-10-27)
Ölçüm: model.track ile aynı tespitler (YOLO11s, imgsz 1280, conf 0,1), bekleme 90 kare (3 sn),
GMC kapalı (sabit kamera), ReID'li olanlar "model: auto" (dedektör öznitelikleri). mot_eval.py.
  IDF1 / MOTA / ID değ. / recall:
  ByteTrack .523/.456/310/.576 · FastTrack .527/.447/342/.589 · TrackTrack .523/.395/79/.421
  TrackTrack+ReID .530/.398/67/.425 · BoT-SORT .537/.465/297/.584 · OC-SORT .538/.461/348/.550
  Deep OC-SORT .541/.458/313/.531 · BoT-SORT+ReID .542/.455/389/.592 · Deep OC-SORT+ReID .544/.458/329/.531
Sonuç: takipçiler arasında fark en fazla ~2 IDF1 puanı (3 dizi; yaklaşık ölçüm → fark küçük).
BoT-SORT (ReID'siz) en dengeli: en yüksek MOTA, makul recall'lu takipçiler içinde en az ID
değişimi ve parçalanma; IDF1'de OC-SORT ile eşit. TrackTrack'in az ID değişimi yanıltıcı (recall
%42, kişilerin %75'ini çoğunlukla kaçırıyor; Avenue'daki "%79 kapsama" bulgusuyla tutarlı).
"auto" ReID (dedektör öznitelikleri) en fazla +0,5 puan; BoT-SORT'ta ID değişimini artırıyor →
zayıf görünüş özniteliği. Asıl darboğaz: tespit recall'u (≤ %59) ve gerçek ReID modelinin yokluğu.
Avenue'daki vekil ölçüt grafiği raporda yalnız "vekil ölçüt" olarak, MOT17 sonucunun yanında kalır.
Karar bekliyor: varsayılan takipçi OC-SORT → BoT-SORT (ReID'siz)? (tracking.py'de SUPPORTED'a eklenmeli)
Karar (2026-11-06, kullanıcı): seçilen takipçi BoT-SORT (ReID'siz), çünkü ölçümlerde en dengeli. Kod henüz
değişmedi: tracking.py varsayılanı OC-SORT, botsort SUPPORTED'a eklenmeli. Resmî ölçüm (HOTA dahil) İP8'de.

## Hoca toplantısı (2026-10-27): tespit ve takip iyileştirilecek
Gösterilenler: bölge çizimi + bölge videoları (Ped1, Avenue, MOT17-09), MOT17'de 9 takipçinin
IDF1/MOTA karşılaştırması. Hoca geri bildirimi: YOLO'nun bırakılması gerekebilir; takibin
kaybolduğu videolar alçak açılı, tesis güvenliğinde kamera genelde daha üstten bakar. Öğrenci:
tespit ve takibi iyileştirmek istiyor. Hocanın önerdiği yöntemler: CenterTrack, FairMOT,
"TransformerMOT" (hangisi olduğu netleşecek: TransTrack / TrackFormer / MOTR / TransMOT).
Değerlendirme ve plan aşağıdaki kayıtlarda.

## Tespit/takip iyileştirme ertelendi; önce Faz 3 bitecek (2026-10-27)
Seçim: hocanın önerileri (CenterTrack, FairMOT, transformer tabanlı MOT, YOLO'nun bırakılması) ve
gerçek ReID şimdi denenmeyecek; ROADMAP'te "Ertelenen iş" bölümünde duruyor. Önce kural kanalı
(Faz 3) tamamlanacak, sonra öncelik yeniden değerlendirilecek.
Neden: kural kanalı projenin özgün katkısının bir yarısı ve yarım kaldı; takip iyileştirmesinin
kurulum riski yüksek (eski kodlar, DCNv2 / RTX 50 serisi) ve veri sızıntısı riski var (hazır
modeller MOT17 train'de eğitilmiş). Ölçümler gösterdi ki darboğaz önce dedektörde (recall ~%55),
sonra ReID'de; takipçi seçimi en fazla ~2 IDF1 puanı fark ettiriyor → sıralama: dedektör,
ReID, birleşik yöntemler.
Sahne: tesis güvenliği kameraları yüksekten bakar (hoca). Bizde de yüksek açılı MOT17-04'te IDF1
0,585, alçak açılı MOT17-02'de 0,391 (OC-SORT) → takip değerlendirmesi yüksek açılı sahnelere
(MOT17-04, Ped1/Ped2; aday MOT20) ağırlık verecek; alçak açılı sahneler zor durum testi olarak kalır.

## Durum makinesi + debounce (histerezis), içeride başlayan iz ayrı olay (2026-10-27)
Seçim: her (iz, bölge) için DIŞARIDA/İÇERİDE durumu; olay yalnız durum değişince. Giriş onayı:
ayak noktası ≥ 0,15 boy içeride, kesintisiz 0,5 sn. Çıkış onayı: dışarıda (dist > 0) kesintisiz
1 sn. Aradaki şerit durumu değiştirmez (histerezis). Olay türleri: "giris" (dışarıda görülmüş iz)
ve "bolgede_goruldu" (iz bölgenin içinde başladı; kullanıcı kararı); durağan izler ikinciyi
üretmez. Giriş zamanı = içeride kalmanın başladığı an; alarm zamanı = onay anı. Her olaya
gerekçe cümlesi. ZoneState sınıfı geleceğe bakmaz → Faz 6'da canlı videoda da kullanılabilir.
Neden: sınır titremesi ≤ ~0,07 boy (Test027 ID 2: 6 sahte "giriş"), gerçek girişler 0,24-0,95
boy; süreler saniyede → fps'ten bağımsız; çıkış girişten uzun → içeride anlık kayıp olayı bölmez.
Sonuç (Ped1, 36 klip, çimen): kare bazlı 441 alarm → 7 olay (%98 azalma; raporun İP7 ölçütü).
7 olayın 5'i gözle doğrulanmış çimen girişi (Test009 bolgede_goruldu, 011, 013, 031×2), hepsi
etiketli anomali karelerinde. 2'si kurala göre gerçek ama etikette yok: Test014 ID 16 çimen ucundan
kestirme, Test018 ID 191 çimen kenarında ayak basıyor (0,27 boy). Derinlik eşiği 0,3'e çıkarılırsa
bunlar elenir → bölge sahibinin "kenara basmak ihlal mi?" tercihine bağlı bir AYAR. Test027
titremesi 0 olay; Ped2 direkleri 0 olay. Sentetik testler: titreme, 0,3 sn dalış → olay yok;
içeride 0,5 sn çıkış → tek olay.

## Videoda onaylı alarm: olaylar rules.py'den okunur, kırmızı + gerekçe şeridi (2026-10-27)
Seçim: visualize.py --events <olay CSV>; alarm anından olay sonuna kadar kişi kalın kırmızı kutu
ve kırmızı zeminli "GIRIS"/"BOLGEDE" etiketiyle; alt şeritte kısa gerekçe (ASCII). Turuncu ham
"bölgede" kararı olarak kalır. Olay dosyasındaki ID videoda görülmezse uyarı.
Neden: karar tek yerde (rules.py) → video yalnız gösterir, kural değişince tutarlı kalır; durağan
işareti gibi iz düzeyi bilgiler kare kare videoda bilinemez. Araçlar da kırmızı → alarm dolgulu
etiketle ayrılır. Test: Test011 k125 turuncu (aday) → k135 kırmızı "78 GIRIS"; Test027 titreme
turuncu kalır, alarm yok; seçeneksiz video eskisiyle birebir aynı (Ped2 180/180).

## Hız ve yön kuralları; ortak süreklilik mekanizması; eşik eğitim verisinden (2026-10-27)
Seçim: Persistence sınıfı (koşul kesintisiz on_s sürünce olay, karşı koşul off_s sürünce biter;
on/off ayrı → histerezis); 3.3'teki ZoneState bunun özel hali (Ped1 olayları birebir aynı kaldı).
Hız: speed_h ≥ speed_limit_h, 1 sn. Eşik YALNIZ eğitim (normal) videolarından: rules.py
--calibrate → hareketli yayaların %99 yüzdeliği; Avenue train = 0,87 boy/sn (%50 0,24; %99,9 1,26).
Yön: direction türü bölge + izinli yönler (araçta OK çizerek; ±60° tolerans), kişi ≥ 0,2 boy/sn ve
bölgede, sapma 1 sn sürmeli. İz uçlarının ilk/son 0,25 sn'si hız/yönde atlanır. Yön bölgeleri giriş
olayı üretmez. save_scene sahne ayarlarını (speed_limit_h) korur.
Neden: tek mekanizma = tek açıklama; eşiği testten seçmek veri sızıntısı olurdu; kullanıcı yönü
açıyla değil okla düşünür (kullanıcı önerisi).
Avenue test (21 klip, geçici yön bölgesi tüm yürüme alanı, izinli 0°/180°):
  süreklilik 1,0 sn: hız 13 olay, %69'u anomali karesinde, 27 anomali izinin 7'si (koşanlar);
                     yön 2 olay, 0 doğru.
  0,7 sn: hız 19 (%63, 8 iz), yön 8 (%25, 1 iz) · 0,5 sn: hız 40 (%50, 9 iz), yön 25 (%16, 1 iz)
  → 1,0 sn kalıyor (alarm yorgunluğu projenin tezi; kısaltmak sahte alarmı 3 katına çıkarıyor).
  Çimen bölgesi: kare bazlı 1571 alarm → 0 olay (derin giriş yok, doğru).
Yön kuralı Avenue'da zayıf, mekanizma doğru (sentetik: sağa/sola/45° serbest, aşağı yakalanır,
yavaş ve 0,8 sn'lik hareket elenir). Nedenler: (1) izler parçalı — kameraya yürüyen anomali izleri
1-1,5 sn, uçlar atılınca 1 sn'ye ulaşmıyor; (2) Avenue'da istasyona giren/çıkan normal yayalar da
dikey yürüyor (126 normal iz) → "dikey = ihlal" sahnenin gerçek kuralı değil; yön etiketli
anomaliler belirli kişilere özgü. → Yön kuralı senaryo testiyle (ör. tek yönlü koridor) doğrulanmalı;
ilerlemesi takip iyileştirmesine bağlı (Ertelenen iş). Hız sahte alarmlarından biri: kadraj
kenarında yarım görünen oturan kişi (kutu küçük → boy/sn şişiyor).
Not: trajectory.py adlandırması Avenue train/test'i çakıştırıyor (ikisi de Avenue_01.csv) →
eğitim çıktıları ayrı klasöre yazılmalı (ya da ad düzeltilmeli).

## Yön kuralının anlamı: "geçişte ters yön"; veri setlerinde gerçek tek yönlü geçiş yok (2026-10-27)
Kullanım: direction bölgesi bir GEÇİŞ noktası (kapı, turnike, merdiven, tek yönlü koridor) olarak
çizilir, izinli yön tek okla verilir (ör. yalnız içeri); okun tersine geçen = "ters yönden geçiş".
Yasak bölge (çimen) bundan ayrı: oraya hangi yönden girilirse girilsin alarm.
Bulgu: MOT17-09 kapısında 17 sn'de yalnız 2 kişi, ikisi de çok yavaş (0,11-0,13 boy/sn < 0,2) →
olay yok (doğru). Avenue eğitim (normal) videolarında istasyona giriş (971 satır) ve çıkış (1253)
AYNI yerlerden (sol merdiven, turnikeler) → Avenue'da tek yönlü geçiş kuralı yok; konursa normal
çıkanlara alarm verir. → Yön kuralı veri seti etiketleriyle değil, bölge sahibinin tanımladığı
SENARYO ile gösterilir/ölçülür (ör. "merdiven yalnız çıkış"; ya da kendi çekilecek senaryo videosu).
rules.py: eski öznitelik dosyasında (3.2 öncesi) açık hata mesajı verir.

## Avenue yön senaryosu ve alarm şeridinin tutulması (2026-10-28)
Kullanıcı Avenue'da sol merdivenin önüne yön bölgesi çizdi (akis, tek ok 342° = "merdiven yalnız
çıkış"). 21 klipte 34 YON olayı: merdivene doğru (~180°, sola) yürüyenler — senaryoya göre doğru.
Bu bir SENARYO kuralı (veri seti etiketi değil). Videoda alarm şeridi onaydan sonra en az 2 sn
gösterilir: birçok olay iz koparken/kadrajdan çıkarken onaylanıyor (ör. Avenue 03 ID 265 hız
alarmı izin son karesinde) ve aksi halde tek karede görünüp kayboluyordu.

## Yön kuralında süre yerine katedilen yol (2026-10-28)
Seçim: yön ihlali, yasak yönde kesintisiz en az 0,2 boy İLERLEME ile onaylanır (Persistence'a
"miktar" eklendi: varsayılan süre, yön kuralında hız × Δt). Hız kuralı (1 sn) ve bölge girişi
(0,5 sn) süre bazlı kalır.
Neden (kullanıcı): "iniş yasaksa ne kadar sürede indiği önemli değil" — süre şartı hızlı geçeni
kaçırır (koşarak inen < 1 sn). Yol şartı titremeyi yine süzer (yerinde titreyen kutu yol biriktirmez).
Ölçüm (Avenue, kullanıcının merdiven bölgesi, ok 127° = yalnız çıkış; 21 klip):
  süre 1,0 sn: iniş 31/75 · süre 0,5: 43/75 · süre 0,3: 47/75 ama çıkana 1 sahte
  yol 0,5 boy: 25/75 (merdivende medyan 0,3 boy/sn → 0,5 boy ≈ 1,7 sn, daha katı) · yol 0,3: 36/75
  yol 0,2 boy: 43/75, çıkana 0 · yol 0,15: 45/75, çıkana 0 → 0,2 seçildi.
Klip 15 kaçırılanları (19 inişten 10): 7'si bölgede < 1 sn görünüyor (kadraj kenarı / iz kopması),
2'si kesintili ihlal, 1'i çok yavaş → kalan kayıp büyük ölçüde takip kalitesi (Ertelenen iş).
Ped1 bölge olayları ve Avenue hız olayları değişmedi (regresyon).

## Oyalanma kuralı (3.4b) (2026-10-28)
Seçim: loiter türü bölgede giriş alarmı YOK; 3.3'ün giriş/çıkış olayının süresi bölgenin
max_dwell_s sınırını (varsayılan 10 sn, bölge başına, araçta --max-dwell) aşarsa "oyalanma".
Alarm anı = giriş + sınır (ilk gözlem). İz bölgenin içinde başladıysa süre "en az" kabul edilir,
gerekçede "gerçek süre daha uzun olabilir" yazar. Durağan iz içeride başlıyorsa yine atlanır.
Neden: oyalanma girmek değil fazla kalmaktır; sınır yere göre değişir (ATM önü ≠ bekleme salonu);
debounce'lu giriş/çıkış sayesinde sınırda titreyen kişide süre sıfırlanmaz (sentetik test).
Sentetik: 15 sn → alarm 12 sn (giriş 2 + 10); 6 sn → yok; 0,3 sn dışarı titreme → tek olay 15 sn;
baştan içeride 12 sn → alarm 10 sn. Avenue test bölgesi (turnike önü, 10 sn): 7 olay, hepsi
turnike önünde bekleyen kişiler. Sınırlılık: iz koparsa (ID değişirse) kalış süresi bölünür →
oyalanma iz parçalanmasından en çok etkilenen kural (Avenue ort. iz ömrü 1,9 sn). Ped1 / Avenue
hız ve yön olayları değişmedi (regresyon).

## Faz 3 kapanışı: bütün kural olayları tek tabloda (3.5) (2026-10-28)
Seçim: rules.py klip başına olay dosyasına ek olarak <out-dir>/<sahne>_tum_olaylar.csv yazar
(clip sütunu + aynı şema) ve kural × bölge özeti basar (olay, klip sayısı, ortalama süre).
Neden: Kanal A'nın tek çıktısı; Faz 5 füzyonu ve Faz 6 olay günlüğü (SQLite) tek tablo okur.
Avenue (kullanıcının bölgeleri): 65 olay / 16 klip — hız 13, yön 44 (merdiven), oyalanma 8
(turnike önü), çimen girişi 0 (kare bazlı 1571 → 0). Ped1: 7 olay (6 giriş + 1 bolgede_goruldu).
Çıktı klasör düzeni Faz 4'ün ilk adımına taşındı (train/test öznitelikleri ayrı okunacak).

## Algı ayarı: YOLO11s + OC-SORT kalıyor, BoT-SORT kararı geri alındı (4.0) (2026-11-24)
Seçim: dedektör YOLO11s, takipçi OC-SORT (kodda zaten varsayılan; kod değişmedi). 2026-11-06'daki
BoT-SORT kararı geri alındı. Neden: MOT17'de ikisi eşitti (IDF1 ,538 / ,537) ama kural düzeyinde
(Avenue test + train, Ped1 test; hız sınırı her ayarda kendi train'inden yeniden kalibre) BoT-SORT
izleri bölüyor: Avenue ID 1902 → 2255, ort. iz ömrü 3,3 → 2,4 sn, turnike önünde > 10 sn iz 16 → 7,
oyalanma olayı 8 → 2. Kurallar uzun kesintisiz ize dayandığı için takipçi sistemin işine göre seçildi.
YOLO11m + OC-SORT: ID 1794, ömür 3,4 sn, Ped1 +1 etiketli giriş, ama oyalanma 8 → 5, merdiven
yakalanan iniş aynı (43) ve ~%40 yavaş (1080p 51 → 30 kare/sn) → kazanç 1-3 olay düzeyinde, tek veri
seti; değmez. YOLO26 aynı boyda 11 ile eşit (MOT17 recall %64,0 / %64,0). Algı darboğaz çıkarsa Faz 7'de
11m'ye bu ölçümlerle dönülür. Betik ve sonuçlar: `_handoff/kural_dedektor/`, `_handoff/dedektor_karsilastirma/`.

## Çıktı klasör düzeni (4.1) (2026-11-24)
Seçim: outputs/<veriseti>/<bölüm: train|test>/<aşama: trajectories|features|events|videos>/<veriseti>_<klip>.
Kural `src/paths.py`'de tek yerde: zincirin başı (trajectory.py, visualize.py) yeri kaynak yolundan
çıkarır (data/<VeriSeti>/<bölüm>/<klip>), sonraki aşamalar (features.py, rules.py) girdinin kardeş
klasörüne yazar; --out-dir verilirse eskisi gibi oraya. Veri seti dışı video → outputs/diger/<aşama>/.
Neden: Avenue train/test videoları aynı adlı (01.avi) → düz klasörde birbirinin üstüne yazıyordu; Faz 4
train ve test özniteliklerini ayrı okuyacak. Dosya adındaki veriseti öneki korunur (dosya klasöründen
ayrılınca da neye ait olduğu belli; olay tablosunun clip sütunu bu adı kullanıyor).
Doğrulama: aynı komutta Ped2 Train001 + Test001 ayrı bölümlere gitti; öznitelikler son commit'teki
features.py ile birebir. Not: outputs/ altındaki eski düz dosyaların bir kısmı 3.2 öncesi (track_static
sütunu yok) → bütün çıktılar yeni düzende yeniden üretilecek.

## Kanal B'nin veri seti: 1 sn'lik iz pencereleri (4.2a) (2026-11-24)
Seçim: `src/windows.py` öznitelik CSV'sini iz pencerelerine toplar → outputs/<veriseti>/<bölüm>/windows/.
Pencere 1 sn, adım 0,5 sn (kare cinsinden klip başına: 10 fps → 10/5, 25 fps → 25/12), en az %80 dolu.
Öznitelikler (5): speed_mean, speed_max, speed_std, accel_max (|ivme|), turn_mean (|yön değişimi|,
yalnız hareketli karelerden; pencere tamamen duruyorsa 0). track_static izler atılır.
Neden: davranış zaman ister, tek kare gürültülü ve ardışık kareler tekrar; 1 sn ≈ 2 adım ve kısa
izleri kaybettirmez (Avenue ort. iz ömrü 3,3 sn); mutlak değer, işaretli ortalamanın zikzakta
sıfırlanmasını önler. Konum/yön modele girmiyor (ilk model hareketin biçimine baksın, kurallar
bağlamı tutuyor; Faz 7'de ek deney), sınıf girmiyor (train'de sabit), h_s girmiyor (sahneye özgü).
Kimlik sütunları (clip, track_id, kareler) yalnız 4.3'te skoru kişiye/kareye bağlamak için.
Hacim: Ped2 train 5465 / test 6126, Avenue train 5201, Ped1 train 12701 pencere.
Eşik (4.2b'de): klip katlı — her klip onu görmemiş modelle skorlanır, eşik bu skorlardan; bölme klip
düzeyinde (örtüşen pencereler sızıntı yapmasın). Rapor taahhüdü: en az iki model karşılaştırılacak.

## Kanal B: Isolation Forest + klip katlı eşik (4.2b) (2026-12-03)
Seçim: `src/model.py` — IsolationForest(n_estimators=100, max_samples=256, random_state=0), girdi
windows.py'nin 5 sütunu; skor = −score_samples (makaledeki s(x), yüksek = anormal). Eşik: 16 train klibi
GroupKFold ile 4 gruba, her grup onu görmemiş modelle skorlanır (OOF), eşik = OOF skorlarının %99'u;
son model 16 klibin hepsiyle. contamination / predict kullanılmıyor. Çıktı: <veriseti>/train/models/
iforest.joblib (model + eşik + öznitelik listesi + eğitim klipleri) ve iforest_oof.csv.
Neden: parametreler makale ve scikit-learn varsayılanı; eşik test'e bakmadan, modelin görmediği normal
pencerelerden ("normal pencerelerin %1'i alarm alır", hız kuralının %99'uyla aynı mantık); bölme klip
düzeyinde (örtüşen pencereler sızıntı yapmasın). Ped2: 5465 pencere, eşik 0,696, OOF medyan 0,406.
Ölçüm: kendi eğitim skorlarından seçilen eşik 0,697 → IF'te klip katlının farkı yok (ağaç başına 256
örnek, ezber yok); yöntem ikinci modelle adil kıyas için korunuyor. Eşiği aşan 55 train penceresinin
başındakiler takip hatasına benziyor (ani hız sıçraması); Train005 ID 78 "skateboard" kutusu 5 px →
boy/sn hızı şişiyor (insan olmayan sınıfta boy normalizasyonu yanıltıcı; Faz 7'de not edilecek).

## İkinci model: LOF (4.2c) (2026-12-03)
Seçim: `model.py --model lof` — StandardScaler + LocalOutlierFactor(n_neighbors=20, novelty=True) tek
Pipeline'da; eşik, OOF ve kaydetme IF ile ortak. Neden LOF: IF'ten farklı yöntem ailesi (yalıtım yerine
yerel yoğunluk), tek sezgisel parametre (One-Class SVM'in nu/gamma'sı test'e bakmadan seçilmesi zor).
Ölçekleme şart (mesafe; dönüş 0–250 hızı ezerdi), Pipeline ile ölçekleyici her turda yalnız o turun
eğitim klipleriyle öğrenir. Ped2: eşik 1,515 (kendi skorlarından seçilseydi 1,399 → klip katlı eşik
burada fark yaratıyor). IF–LOF train skor sıralaması Spearman 0,53, en yüksek %1'lerinin 55'ten 8'i ortak.
Ön ölçüm (Ped2 test, kare skoru = o kareyi kapsayan pencerelerin en yükseği, ayar YOK): kare AUROC
IF 0,799 · LOF 0,943. Asıl değerlendirme 4.3 / Faz 7.

## Hoca geri bildirimi: kapsam ve öncelik (2026-12-08)
Bitirme görüşmesinde (Faz 4 ön sonuçları + Avenue/Ped1 videoları gösterildi) dört karar:
1. Kendi senaryo videosu: çekilecek ("çok güzel olur"). Normal yürüyüş + senaryo (koşma, bisiklet,
   bölgeye giriş, ters yön); "her kamera kendi normaliyle eğitilir" akışının uçtan uca gösterimi.
2. Öğrenilmiş model: IF + LOF yeterli. LSTM autoencoder Faz 8 stretch'te kalıyor.
3. Öncelik sistemi bitirmek (füzyon, açıklama, arayüz). Tespit/takip iyileştirme ertelenmiş kalıyor.
4. ShanghaiTech Campus denenecek (2026-10-27 ertelemesi kalktı): 13 sahne → çeşitlilik + "sahne başına
   model mi, ortak model mi?" ölçümü. İşleme süresi için önce 3–4 sahne.

## Test skoru + açıklama (4.3) (2026-12-18)
Seçim: `score.py` — test pencerelerine skor, alarm ve "en çok sapan öznitelik"; çıktı
`outputs/<veriseti>/test/scores/<model>/`. Açıklama: her özniteliğin train pencerelerindeki yüzdeliği
(eşitler yarı sayılır), sapma = |yüzdelik − 50| → iki yönlü (Ped2 LOF alarmlarının 142/613'ünde en uç
değer "düşük" taraf: ör. ivme / hız dalgalanması düşük = bisikletin düzgün hareketi). Referans
`<model>_oof.csv` (model.py değişmedi). Modelin iç gerekçesi DEĞİL, modelden bağımsız bir sonradan
açıklama; raporda sınır olarak yazılacak. Ardışık pencere şartı burada yok (tüm
alarm pencerelerinin yalnız %6'sı tek başına; DÜZELTME 2026-12-21: bu oran yanlış alarmların oranı
değildi. Olay düzeyinde tek pencerelikler yanlış alarmların çoğu → şart Faz 5'te, seviyede). Eşik: varsayılan model.py'nin %99'u, `--pct` ile train OOF'tan yeniden seçilebilir;
`score_pct` sütunu sayesinde çalışma noktası (%99 / %99,9) Faz 7'de ve arayüzde seçilecek.
Ped2 LOF: 613 alarm (%10 pencere); %99,9 eşiği (1,97) → 508.

## Füzyon: olay düzeyinde üç seviye (Faz 5) (2026-12-21)
Seçim: iki kanal pencere/kare değil OLAY düzeyinde birleşir (aynı klip, aynı iz, örtüşen zaman).
1. Model olayı (5.1, `fusion.py`): bir izin örtüşen ya da değen alarm pencereleri = tek olay; gerekçe en
   yüksek skorlu pencereden. Sütunlar rules.py ile ortak. Ped2 LOF 613 pencere → 98 olay, Avenue 105 → 60.
2. Seviye (5.2): kırmızı = kural + model, turuncu = yalnız kural, sarı = yalnız model. Birleşik skor =
   kural (1/0) + model yüzdeliği / 100. Neden: VEYA modelin yanlış alarmlarını (Ped2 normal karelerin %18'i),
   VE modelin tek başına yakaladıklarını kaybettiriyor; seviye ikisini de saklar.
3. Sarı için en az 2 pencere, kırmızı için şart yok. Tek pencerelik olay tabloda kalır (`n_windows`),
   operatöre gösterilmez. Gerekçe TRAIN'den (hepsi normal, OOF): LOF yanlış olaylarının %80–85'i tek
   pencerelik (Ped2, Ped1, Avenue); IF'te %49–80. Test yalnız etkiyi ölçmek için kullanıldı.
   Ped2 test, LOF, piksel maskesiyle: sarı yanlış 40 → 11, sarı doğru 19 → 14, yakalanan gerçek iz 47 → 45.
   Kırmızı: 39 olayın 37'si doğru. Avenue'daki etkisi henüz ölçülmedi.
4. Gerekçe (5.3): operatör dilindeki cümle fusion.py'de olay sütunlarından kurulur; rules.py değişmez.
