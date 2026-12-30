# Canlı kullanım benzetimi

AUTSL test kümesinin 3.741 kaydına (eğitimde olmayan 6 kişi) telefonda karşılaşılan zorluklar yapay olarak eklendi.
**Bu bir gönüllü testi değildir:** kayıtlar gerçek, zorluklar yapaydır. Betik: `ml/canli_benzetim.py`.

Sayılar ilk tahminin doğruluğudur (%). Kare hızı satırları dışında her koşul saniyede 10 kareyle ölçüldü. "Kesme",
işaretten önce ve sonra ellerin beklediği karelerin atılmasıdır (`SignClassifier.beklemeyiKes`). Parantez içi %95 güven
aralığıdır; kayıtlar bağımsız sayıldı, yalnızca 6 kişi olduğu için gerçek belirsizlik daha büyüktür.

| Bölüm | Koşul | Uygulama, kesmesiz | Uygulama, kesmeli | `--canli` ile (3 model ort.) | `--canli` olmadan (2 model ort.) |
|---|---|---|---|---|---|
| Kare hızı | 30 FPS (kayıtların kendisi) | 93,0 | **92,6** (91,7-93,4) | 91,9 | 91,5 |
| Kare hızı | 15 FPS | 92,6 | **92,5** (91,6-93,3) | 91,9 | 91,8 |
| Kare hızı | 10 FPS (telefondaki hız) | 92,5 | **92,4** (91,5-93,2) | 91,5 | 91,6 |
| Kare hızı | 6 FPS | 92,0 | **92,0** (91,1-92,8) | 90,8 | 90,8 |
| İşaretten önce ve sonra 1-3 sn bekleme | eller yanda | 81,7 | **91,2** (90,2-92,0) | 90,6 | 89,8 |
| İşaretten önce ve sonra 1-3 sn bekleme | eller kucakta | 78,2 | **91,3** (90,3-92,1) | 90,4 | 89,1 |
| İşaretten önce ve sonra 1-3 sn bekleme | eller masada | 72,8 | **90,4** (89,4-91,3) | 90,1 | 88,5 |
| İşaretten önce ve sonra 1-3 sn bekleme | eller yüksek masada | 63,6 | **89,4** (88,4-90,3) | 90,1 | 86,6 |
| Kameraya yakınlık (el kadrajdan çıkıyor) | göbek hizasının altı görünmüyor | 90,5 | **90,5** (89,5-91,4) | 91,6 | 90,0 |
| Kameraya yakınlık (el kadrajdan çıkıyor) | göğüs altı görünmüyor | 89,8 | **89,8** (88,8-90,7) | 91,0 | 89,4 |
| Kameraya yakınlık (el kadrajdan çıkıyor) | yalnızca omuz çevresi görünüyor | 86,1 | **86,1** (85,0-87,2) | 88,1 | 85,8 |
| Elin bulunamadığı kareler | %10 | 92,2 | **92,1** (91,2-92,9) | 91,1 | 91,2 |
| Elin bulunamadığı kareler | %25 | 91,6 | **91,6** (90,7-92,5) | 90,6 | 90,8 |
| Elin bulunamadığı kareler | %40 | 90,3 | **90,2** (89,2-91,1) | 89,3 | 89,2 |
| Nokta titremesi (omuz genişliğine göre) | %2 | 92,2 | **92,2** (91,3-93,0) | 91,2 | 91,5 |
| Nokta titremesi (omuz genişliğine göre) | %5 | 91,2 | **91,2** (90,2-92,0) | 90,1 | 90,3 |
| Kaydın kesilmesi | ilk %20 eksik | 91,9 | **91,9** (91,0-92,7) | 91,3 | 90,9 |
| Kaydın kesilmesi | son %20 eksik | 92,0 | **92,0** (91,0-92,8) | 91,1 | 91,2 |
| Hepsi birlikte | masada bekleme, %10 kayıp, %2 titreme | 73,1 | **89,7** (88,7-90,7) | 89,4 | 87,0 |

## Cümleler

Test kişilerinin kayıtları birleştirilerek kurulan 658 cümle, doğru bulunan (%):

| | uygulama | `--canli` ile | `--canli` olmadan |
|---|---|---|---|
| normal hız | 95,1 | 93,8 / 93,5 / 93,6 | 92,6 / 93,8 |
| eller inmeden | 92,7 | 91,0 / 91,3 / 91,3 | 90,0 / 91,0 |

## Ne anlama geliyor

- En çok zarar veren durum ellerin görünür biçimde beklemesidir; kesme kuralı kaybın büyük kısmını geri alır.
- `--canli` artırması beklemede ve kadrajdan çıkan elde düz eğitimden iyidir; temiz kayıtta belirgin fark yoktur.
- Uygulamadaki model yerinde kaldı. O model doğrulama kümesini ve TİD Sözlüğü videolarını da gördü; son iki sütun
  yalnızca AUTSL eğitim kümesiyle, 40 epoch eğitildi. Bu yüzden uygulama sütunuyla doğrudan karşılaştırılamazlar.
- Kesme kuralının ayarı doğrulama kümesinde seçildi. Titreme sorunu ise bu benzetimin test kayıtlarının onda birinde
  yapılan ilk denemesinde fark edildi.
