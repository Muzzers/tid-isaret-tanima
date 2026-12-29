# TİD cümle modeli: eğitim paketi

Uygulamadaki yeni modeli (el ve gövde noktaları → 226 kelime + "tek bir işaret değil") baştan eğitmek için
gereken her şey burada: veri, kod, komutlar ve bizim eğittiğimiz model. Video indirmeye gerek yok, noktalar hazır.

## Gerekenler

- Windows ve NVIDIA ekran kartı (en az 4 GB bellek; 4 GB'de başka hiçbir şey açık olmamalı)
- 25 GB boş disk, 16 GB RAM, kurulum için internet

## Adımlar

Zip'i kısa bir yola çıkarın (ör. `D:\TID_Paket`), OneDrive'a çıkarmayın. Dosyalara sırayla çift tıklayın:

| Dosya | Ne yapar | Süre (RTX 3050 dizüstü) |
|---|---|---|
| `1_KURULUM.bat` | Python ve PyTorch'u kurar, ekran kartını ve verileri kontrol eder | internete bağlı |
| `2_VERI_HAZIRLA.bat` | Noktaları eğitim biçimine çevirir | yaklaşık 2 dk |
| `3_HIZLI_DENEME.bat` | 1 epoch'luk deneme; amaç hatasız bitmesi | yaklaşık 1 dk |
| `4_EGITIM.bat` | Asıl eğitim: aynı tarif, 3 farklı başlangıç (tohum) | model başına yaklaşık 20 dk |
| `5_TEST.bat` | Modelleri test eder, `SONUC.md` yazar | ilk seferde yaklaşık 3 dk |
| `6_TELEFONA_CEVIR.bat` | `cikti\cumle_s0_int8.tflite` üretir (TensorFlow indirir) | birkaç dk |
| `7_SONUCLARI_PAKETLE.bat` | `SONUCLAR.zip` oluşturur, Ahmet'e bunu gönderin | |

Eğitim sırasında bilgisayar uykuya geçmesin. Yarıda kalırsa aynı dosyayı yeniden açın: biten modeller atlanır,
yarım kalan baştan başlar.

## Sonuçları okurken

- **Yalnızca test sonucuna bakın.** Son tarifte doğrulama kümesi (val) de eğitime giriyor; ekranda görünen %99'luk
  val değerleri başarı ölçüsü değildir.
- Test kümesine bakarak ayar seçmeyin. Yeni ayar deneyecekseniz `--val_dahil` olmadan ve `--sozluk yari` ile
  eğitip val'e göre karar verin (aşağıdaki örnek).
- `SONUC.md` tablosunun ilk satırı uygulamadaki modeldir. Sizin modeliniz birkaç onda bir puan farklı çıkabilir.
- Cümle sonuçları kliplerin birleştirilmesiyle ölçülüyor. **Canlı kullanımda başarı şu an çok daha düşük:** ilk
  telefon denemesinde 10 işaretin ilk denemelerinden 1'i doğru çıktı. Bu sorun henüz çözülmedi.

Ayar denemesi örneği (PowerShell, bu klasörde):

```powershell
.venv\Scripts\python.exe ml\cumle\egitim.py --ad deneme_drop --ek --d 384 --katman 4 --lr 5e-4 --mixup 0.2 --epochs 45 --sozluk yari --red 2 --akis_n 40000 --drop 0.2
```

## Yeni modeli uygulamaya koymak

`cikti\cumle_s0_int8.tflite` dosyasını uygulama kodunda `app/android/app/src/main/assets/sign_model.tflite` üzerine
kopyalayıp uygulamayı yeniden derleyin.

## Hazır model

`checkpoints/son2_s0.pt` ve `cikti/son2_s0_int8.tflite` uygulamadaki modeldir. Eğitim yapmadan test etmek için:

```powershell
.venv\Scripts\python.exe ml\cumle\calistir.py test son2_s0
```

## Veri

| Klasör | İçerik |
|---|---|
| `data/keypoints/train` | AUTSL, 28.132 video, 31 kişi |
| `data/keypoints/val` | AUTSL, 4.418 video, 6 kişi |
| `data/keypoints/test` | AUTSL, 3.741 video, başka 6 kişi; yalnızca son test |
| `data/sozluk_noktalar` | TİD Sözlüğü, 3.400 kelime videosu |

AUTSL yalnızca akademik kullanım içindir. **Bu paketi herkese açık paylaşmayın.**
