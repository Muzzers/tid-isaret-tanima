# TİD Tanıma

Telefon kamerasından Türk İşaret Dili (TİD) kelimelerini tanıyıp yazıya çeviren, internetsiz çalışan Android
uygulaması. Erciyes Üniversitesi Bilgisayar Mühendisliği bitirme projesi.

MediaPipe her karede el ve gövde noktalarını çıkarır, küçük bir 1B-CNN + Transformer modeli bu noktalardan 226
kelimeden birini bulur. Cümle modunda art arda yapılan işaretler hazır kalıplarla kısa Türkçe cümlelere çevrilir.

## Durum (2 Ocak 2027)

| Hedef | Ölçülen | |
|---|---|---|
| AUTSL test doğruluğu ≥ %85 | %92,97 (3.741 video, eğitimde olmayan 6 kişi) | sağlandı |
| Model ≤ 10 MB | 6,06 MB | sağlandı |
| Hız ≥ 15 FPS | Redmi Pad Pro: el yokken 14-23, iki elde 10-11 FPS; Redmi Note 10 Pro: ~9 FPS | kısmen |
| Gönüllü testi ≥ %75 | ilk denemede 10 işaretten 1'i (tek kişi, eski sürüm); son sürümle ölçülmedi | bekliyor |
| Uçak modu | internet izni yok; denenmedi | bekliyor |

Son sürümde eller masada beklerken oluşan kayıp büyük ölçüde giderildi, ama bu yalnızca benzetimle ölçüldü:
[docs/CANLI_BENZETIM.md](docs/CANLI_BENZETIM.md).

## Klasörler

| Yer | İçerik |
|---|---|
| `app/` | Flutter arayüzü ve Kotlin tarafı (kamera, MediaPipe, model) |
| `ml/` | nokta çıkarımı, ilk modeller, analiz betikleri ([açıklama](ml/README.md)) |
| `ml/cumle/` | uygulamadaki modelin eğitimi ve cümle çözücü ([açıklama](ml/cumle/README.md)) |
| `experiments/` | Ekim ve Kasım deney kayıtları |
| `docs/` | [kurulum](docs/KURULUM.md), [veri notları](docs/data.md), [güncel durum](docs/DURUM.md), [canlı kullanım benzetimi](docs/CANLI_BENZETIM.md) |

## Uygulamayı derlemek

MediaPipe `.task` dosyalarını [ml/README.md](ml/README.md)'deki gibi indirip `app/android/app/src/main/assets/` içine
koyun. Kasım'da Flutter 3.44.8 ile derlendi; 3.50 o yapılandırmayı derlemedi.

```bash
cd app
flutter test
flutter build apk --release
```

Veri, APK ve eğitim paketi lisans ve boyut nedeniyle depoda değildir. AUTSL yalnızca akademik kullanım içindir.
