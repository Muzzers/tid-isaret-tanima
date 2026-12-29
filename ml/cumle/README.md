# Yeni model ve cümle modu

"TİD Deneme" uygulamasındaki modelin eğitimi, ölçümü ve telefona çevrilmesi. Model 226 AUTSL kelimesini ve 227. sınıf
olarak "tek bir işaret değil"i tanır; cümle çözücü art arda yapılan işaretleri `ml/kaliplar.json` içindeki kalıplarla eşler.

## Sonuçlar

AUTSL test, eğitimde olmayan 6 kişi (%). Model ve ayarlar testten önce seçildi, bu test kümesine aynı gün ikinci kez bakıldı.

| | main'deki uygulama | yeni |
|---|---|---|
| tek kelime | 89,68 | **92,97** |
| zor koşul (karma) | 79,52 | **84,23** |
| 0,6 eşiğinde bilmediği işareti kelime sanma | 28,8 | **10,6** |
| cümle, normal hız (benzetim) | 87,0 | **94,9** |
| cümle, eller inmeden (benzetim) | 2,5 | **92,1** |

İki model aynı koşulda eğitilmedi: yenisi AUTSL val kümesini ve TİD Sözlüğü videolarını da görür. Cümleler test
kliplerinin birleştirilmesiyle kuruldu, gerçek kesintisiz işaretleme değildir.

Tablodaki cümle sonuçları ilk 25 kalıpla ölçüldü. 30 Aralık'ta günlük cümleler eklendi (69 kalıp, 453 farklı cümle).
Doğrulama kişileriyle kurulan akışlarda eski cümlelerin doğruluğu değişmedi (normal hız %98,0; eller inmeden %94,4'ten
%94,1'e), yeni cümlelerde %95,6 ve %93,1 çıktı. Bu model doğrulama kümesini eğitimde gördüğü için bu sayılar yalnızca eski ve yeni
listeyi karşılaştırmak içindir. Yeni cümlelerin işaret sırası TİD bilen biri tarafından henüz kontrol edilmedi.

**Canlı kullanım henüz iyi değil.** İlk gönüllü testinde (tek kişi, oturarak, 10 işaret) ilk denemelerin yalnızca 1'i
doğruydu. Olası nedenler: masada duran eller, kameraya yakınlık, uzun kayıt, işaretin yapılışı. Hangisinin ne kadar etkilediği
ayrılamadı. Geri sayım ve otomatik bitiş bu yüzden eklendi, etkisi henüz ölçülmedi.

## Eğitim

En kolay yol eğitim zip'idir (Ahmet'ten isteyin; içinde veri, `.bat` dosyaları ve `OKUBENI.md` var). Repodan çalıştırmak için
`data/keypoints`, `data/archive (1)/*_labels.csv`, `data/sozluk_noktalar`, `data/keypoints_sozluk/meta.json` ve
`docs/tid_sozluk_ornekler.csv` gerekir; bunlar lisans nedeniyle repoda yoktur, zip'ten kopyalanabilir.

```bash
python ml/cumle/calistir.py kontrol
python ml/cumle/calistir.py veri
python ml/cumle/calistir.py egit
python ml/cumle/calistir.py test
```

Zip `python ml/paket_hazirla.py` ile kurulur.

## Dosyalar

| Dosya | İş |
|---|---|
| `calistir.py` | bütün adımlar, kullanılan tarif |
| `sozluk_noktalari.py`, `onbellek.py` | sözlük videolarından nokta çıkarma; noktaları eğitim biçimine çevirme |
| `parca_veri.py`, `cozucu_veri.py` | akıştan kesilmiş parçalar ve "tek bir işaret değil" örnekleri |
| `egitim.py` | model ve eğitim |
| `akis.py`, `akis_uret.py`, `dayaniklilik.py` | benzetim akışları |
| `cozucu.py`, `kelime_akis.py`, `esik.py` | cümle ve kelime çözücü, ayarları. Dart karşılığı: `app/lib/cozucu.dart` |
| `son_test.py`, `referans.json` | son test, uygulamadaki modelin sonuçları |
| `tflite_cevir.py`, `dart_ornek.py` | telefona çevirme; Dart ile Python çözücüsünü karşılaştıran örnekler |

## Uygulama

Ayrı kimlikle (`tr.edu.erciyes.tid_app.deneme`) eski uygulamanın yanına kurulur. MediaPipe `.task` dosyaları için
[ml/README.md](../README.md), sonra:

```bash
cd app
flutter test
flutter build apk --release
```

`selftest.bin` repoda yoktur; yalnızca öz-test ekranı için gerekir, `ml/export_selftest.py` ile üretilir.
