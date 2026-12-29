import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/kalip.dart';

final veri = jsonDecode(File('assets/kaliplar.json').readAsStringSync()) as Map;
final anahtarlar = File(
  'android/app/src/main/assets/signs.csv',
).readAsLinesSync().skip(1).map((l) => l.split(',')[1]).toList();

/// [ad] kelimesine p, digerlerine kalan olasilik esit dagitilir.
Isaret isaret(String ad, [double p = 0.9, String? ikinci, double p2 = 0]) {
  final l = List.filled(226, (1 - p - p2) / 225);
  l[anahtarlar.indexOf(ad)] = p;
  if (ikinci != null) l[anahtarlar.indexOf(ikinci)] = p2;
  return Isaret(l);
}

void main() {
  final motor = KalipMotoru(veri, anahtarlar);
  String? coz(List<Isaret> d) => motor.coz(d).cumle?.metin;

  test('Python ile ayni cumleler (ml/kaliplar.py --liste)', () {
    final tum = KalipMotoru(veri, anahtarlar, supheliler: true).cumleler;
    final dart = {for (final c in tum) '${c.isaretler.map((i) => anahtarlar[i]).join(' ')}=${c.metin}'};
    final py = File('test/cumleler_python.txt').readAsLinesSync().where((l) => l.isNotEmpty).toSet();
    expect(tum.length, 597);
    expect(dart, py);
  });

  test('supheli kaliplar varsayilan olarak kapali', () {
    expect(coz([isaret('anne'), isaret('ev'), isaret('var')]), isNull);
    expect(motor.cumleler.length, lessThan(597));
  });

  test('ilk tahmin yanlisken kalip dogru cumleyi bulur', () {
    expect(coz([isaret('un', 0.5, 'ilac', 0.3), isaret('nerede')]), 'İlaç nerede?');
  });

  test('kalip disi dizi cumleye zorlanmaz', () {
    expect(coz([isaret('fil'), isaret('savas')]), isNull);
    expect(motor.coz([isaret('fil'), isaret('savas')]).oneriler, isEmpty);
  });

  test('yarim cumlede devam istenir, tamamlaninca kurulur', () {
    final c = motor.coz([isaret('ben')]);
    expect(c.cumle, isNull);
    expect(c.devamEdebilir, isTrue);
    expect(coz([isaret('ben'), isaret('hasta')]), 'Hastayım.');
    expect(motor.coz([isaret('ben'), isaret('hasta')]).devamEdebilir, isTrue);
    expect(coz([isaret('ben'), isaret('hasta'), isaret('doktor'), isaret('nerede')]), 'Hastayım, doktor nerede?');
  });

  test('kullanicinin secimi kesindir', () {
    final x = isaret('fil')..secim = anahtarlar.indexOf('telefon');
    expect(coz([x, isaret('nerede')]), 'Telefon nerede?');
    final y = isaret('telefon')..secim = anahtarlar.indexOf('fil');
    expect(coz([y, isaret('nerede')]), isNull);
  });
}
