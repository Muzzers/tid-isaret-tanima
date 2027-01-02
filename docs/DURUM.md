# Proje durumu (2 Ocak 2027)

Kısa özet: [README](../README.md). Modelin ayrıntıları: [ml/cumle/README.md](../ml/cumle/README.md). Ekim sonundaki ilk
devir notu git geçmişindedir.

## Biten işler

| Alan | Durum |
|---|---|
| Veri | AUTSL: 28.132 eğitim, 4.418 doğrulama, 3.741 test videosu; TİD Sözlüğü videolarından ek örnekler |
| Model | 1B-CNN + Transformer, 227 çıktı (227. = "tek bir işaret değil"), int8 6,06 MB, test %92,97 |
| Uygulama | Tanı (kelime ve cümle modu), Metin, İşaretler (kategoriler, örnek hareketler), ayarlar, gönüllü testi |
| Cümle modu | 69 kalıp, 453 cümle (doğrulanmamış bir kalıp kapalıdır, açık olanlar 361 cümle) |
| Canlı kullanım | bekleme kesme, duruş uyarısı, cihaz dönünce kamera yönü; [benzetim sonuçları](CANLI_BENZETIM.md) |

## Açık işler

1. **Gönüllü testi.** Son sürümle yapılmadı. Kayıtlar `ml/live_analysis.py` ile incelenir; kare hızı da buradan çıkar.
2. **Uçak modu** denemesi ve öz-testin son modelle tablette çalıştırılması.
3. **Kamera yönü düzeltmesi** yüklendi, elle doğrulanmadı.
4. **Son eğitim:** `--canli` artırması ve düzeltilmiş öğrenme hızı planıyla, bütün veriyle (`ml/cumle/calistir.py egit`).
   Sonuç uygulamadaki modeli geçerse değiştirilir; karar yalnızca doğruluğa değil canlı kullanım benzetimine de bakılarak verilir.
5. **Cümle sırası** TİD bilen biri tarafından kontrol edilmedi.

## Bilinen sınırlar

- İki el görünürken hız 15 FPS hedefinin altındadır; yükün çoğu MediaPipe'tadır.
- Cümle modu serbest çeviri yapmaz, yalnızca `ml/kaliplar.json` içindeki kalıpları kurar.
- Uygulamadaki modelin eğitiminde öğrenme hızı planı akış parçalarını saymıyordu (sonradan düzeltildi); model bu haliyle
  ölçülüp seçildiği için sonuçları geçerlidir.
- Yüz ifadesi kullanılmaz.

## Modeli değiştirmek

1. `cikti/<ad>_int8.tflite` dosyasını `app/android/app/src/main/assets/sign_model.tflite` üzerine kopyalayın.
2. `ml/export_selftest.py` ile `selftest.bin` dosyasını yeniden üretin.
3. `python ml/canli_benzetim.py eski=... yeni=...` ile iki modeli karşılaştırın.
4. `flutter test` ve `flutter build apk --release`.
