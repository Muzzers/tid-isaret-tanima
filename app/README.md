# Uygulama

Arayüz Flutter'da (`lib/`), kamera, MediaPipe ve model Kotlin'de (`android/app/src/main/kotlin/`). İki taraf iki
kanaldan konuşur: `tid/control` (komutlar) ve `tid/landmarks` (hız özeti, tanıma sonuçları).

| Dosya | İş |
|---|---|
| `lib/tanima_ekrani.dart` | canlı tanıma, kelime ve cümle modu |
| `lib/cozucu.dart` | bir kayıttaki işaretleri ayırma (Python karşılığı `ml/cumle/cozucu.py`) |
| `lib/kalip.dart` | kalıplardan cümle kurma (Python karşılığı `ml/kaliplar.py`) |
| `lib/isaretler_ekrani.dart`, `lib/iskelet.dart` | kelime listesi ve örnek hareket animasyonu |
| `lib/gonullu_testi.dart` | gönüllü testi |
| `LandmarkPipeline.kt` | el ve gövde noktalarının çıkarılması |
| `SignClassifier.kt` | ön işleme ve model; `ml/features.py` ile aynı sonucu vermeli |
| `Durus.kt` | kişi kameraya göre uygun yerde mi ("geri çekilin" uyarısı) |
| `SegmentTracker.kt`, `OtoBitis.kt` | sürekli modda ve gönüllü testinde kaydın başı ve sonu |

Derleme: [../README.md](../README.md).
