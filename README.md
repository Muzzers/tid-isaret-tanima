# TİD Tanıma

Telefon kamerasından Türk İşaret Dili (TİD) kelimelerini tanıyıp yazıya çeviren, internetsiz çalışan Android
uygulaması. Erciyes Üniversitesi Bilgisayar Mühendisliği bitirme projesi.

MediaPipe her karede el ve gövde noktalarını çıkarır, küçük bir 1B-CNN + Transformer modeli bu noktalardan 226
kelimeden birini bulur. Cümle modunda art arda yapılan işaretler hazır kalıplarla kısa Türkçe cümlelere çevrilir.

## Durum (29 Aralık 2026)

| Hedef | Ölçülen | |
|---|---|---|
| AUTSL test doğruluğu ≥ %85 | %92,97 (3.741 video, eğitimde olmayan 6 kişi) | sağlandı |
| Model ≤ 10 MB | 6,06 MB | sağlandı |
| Hız ≥ 15 FPS | 9-11 FPS | sağlanmadı |
| Gönüllü testi ≥ %75 | ilk denemede 10 işaretten 1'i (tek kişi) | sağlanmadı |
| Uçak modu | denenmedi | bekliyor |

Kayıtlı videodaki sonuç canlı kullanıma henüz yansımıyor; en büyük açık iş bu.

## Klasörler

| Yer | İçerik |
|---|---|
| `app/` | Flutter arayüzü ve Kotlin tarafı (kamera, MediaPipe, model) |
| `ml/` | nokta çıkarımı, ilk modeller, analiz betikleri ([açıklama](ml/README.md)) |
| `ml/cumle/` | uygulamadaki modelin eğitimi ve cümle çözücü ([açıklama](ml/cumle/README.md)) |
| `experiments/` | Ekim ve Kasım deney kayıtları |
| `docs/` | [kurulum](docs/KURULUM.md), [veri notları](docs/data.md), [Ekim devir notu](docs/DURUM.md) |

## Uygulamayı derlemek

MediaPipe `.task` dosyalarını [ml/README.md](ml/README.md)'deki gibi indirip `app/android/app/src/main/assets/` içine
koyun. Kasım'da Flutter 3.44.8 ile derlendi; 3.50 o yapılandırmayı derlemedi.

```bash
cd app
flutter test
flutter build apk --release
```

Veri, APK ve eğitim paketi lisans ve boyut nedeniyle depoda değildir. AUTSL yalnızca akademik kullanım içindir.
