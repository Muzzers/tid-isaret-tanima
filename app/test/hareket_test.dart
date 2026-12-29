import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/hareket.dart';
import 'package:tid_app/kalip.dart';

void main() {
  final b = ByteData.sublistView(File('assets/reference.bin').readAsBytesSync());
  final kare = b.getInt32(8, Endian.little), boyut = b.getInt32(12, Endian.little);
  List<List<double>> kelime(int s) => [
    for (var k = 0; k < kare; k++)
      [for (var j = 0; j < boyut; j++) b.getInt16(16 + 2 * ((s * kare + k) * boyut + j), Endian.little) / 1000.0],
  ];
  CumleHareketi kur(List<int> s) => CumleHareketi.birlestir([for (final i in s) kelime(i)]);

  test('Python ile ayni hareket (ml/cumle_hareketi.py)', () {
    for (final o in jsonDecode(File('test/hareket_ornek.json').readAsStringSync()) as List) {
      final h = kur((o['isaretler'] as List).cast<int>());
      expect(h.kareler.length, o['kare'], reason: '${o['isaretler']}');
      expect([for (final a in h.araliklar) [a.$1, a.$2]], o['araliklar']);
      for (final (k, beklenen) in (o['degerler'] as Map).entries.map((e) => (int.parse(e.key), e.value as List))) {
        for (final (j, x) in beklenen.indexed) {
          expect(h.kareler[k][j], closeTo((x as num).toDouble(), 1e-3), reason: '${o['isaretler']} kare $k deger $j');
        }
      }
    }
  });

  test('hicbir cumlede bilek karelerden birinde sicramaz', () {
    final anahtarlar = File(
      'android/app/src/main/assets/signs.csv',
    ).readAsLinesSync().skip(1).map((l) => l.split(',')[1]).toList();
    final veri = jsonDecode(File('assets/kaliplar.json').readAsStringSync()) as Map;
    for (final c in KalipMotoru(veri, anahtarlar, supheliler: true).cumleler) {
      final h = kur(c.isaretler);
      expect(h.araliklar.length, c.isaretler.length);
      expect(h.kelime(0), 0);
      expect(h.kelime(h.kareler.length - 1), c.isaretler.length - 1);
      for (var k = 1; k < h.kareler.length; k++) {
        for (final x in [94, 96]) {
          final dx = h.kareler[k][x] - h.kareler[k - 1][x], dy = h.kareler[k][x + 1] - h.kareler[k - 1][x + 1];
          expect(sqrt(dx * dx + dy * dy), lessThan(0.75), reason: '${c.metin} kare $k');
        }
      }
    }
  });
}
