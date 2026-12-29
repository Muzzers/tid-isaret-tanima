import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/cozucu.dart';

import 'kalip_test.dart' show anahtarlar, veri;
import 'package:tid_app/kalip.dart';

void main() {
  final motor = KalipMotoru(veri, anahtarlar);
  final ornekler = (jsonDecode(File('test/cozucu_ornek.json').readAsStringSync()) as List).cast<Map>();

  test('bolme ve cumle Python ile ayni', () {
    expect(ornekler.length, greaterThan(50));
    expect(ornekler.where((o) => o['ek'] == true).length, greaterThan(20));
    for (final o in ornekler) {
      final b = AkisCozucu.bol(
        (o['y'] as List).cast<num>().map((e) => e.toDouble()).toList(),
        (o['t'] as List).cast<num>().map((e) => e.toDouble()).toList(),
        ek: o['ek'] as bool,
      );
      expect(b.dilim, o['dilim']);
      expect(
        [
          for (final p in b.parcalar) [p.i, p.j, p.bas, p.son],
        ],
        [for (final p in o['parca'] as List) (p as List).take(4).toList()],
      );
      for (final (i, p) in b.parcalar.indexed) {
        expect(p.sure, closeTo(((o['parca'] as List)[i] as List)[4] as num, 1e-6));
      }
      final p = [
        for (final m in (o['p'] as List).cast<Map>())
          [for (var i = 0; i < 226; i++) ((m['$i'] ?? 0) as num).toDouble()],
      ];
      final s = AkisCozucu.coz(b, p, motor.cumleler).first;
      expect(s.puan, closeTo(o['puan'] as num, 1e-3));
      expect(s.cumle.isaretler.join(' '), o['cumle']);
      expect(s.yol.length, s.cumle.isaretler.length);
    }
  });

  test('bos ya da cok kisa kayit cokmez', () {
    expect(AkisCozucu.bol([], []).parcalar, isEmpty);
    expect(AkisCozucu.bol(List.filled(20, 9.0), List.generate(20, (i) => i / 10)).parcalar, isEmpty);
    expect(AkisCozucu.coz(const AkisBolumu(0, [], []), const [], motor.cumleler), isEmpty);
  });

  test('ilk asamada parcaya girmeyen uzun hareket ek kesimlerle okunur', () {
    // El 5 sn hic inmiyor (tek parca icin fazla uzun), iner, sonra 1 sn'lik bir isaret daha.
    const kare = 1 / 25;
    final y = <double>[], t = <double>[];
    void ekle(double sn, double h) {
      for (var i = 0; i < sn * 25; i++) {
        y.add(h);
        t.add(t.length * kare);
      }
    }

    ekle(1, 1.5);
    ekle(5, .2);
    ekle(1.5, 1.5);
    ekle(1, .2);
    ekle(1, 1.5);
    List<List<double>> esit(AkisBolumu b) => [for (final _ in b.parcalar) List.filled(226, .5)];
    final b = AkisCozucu.bol(y, t), b2 = AkisCozucu.bol(y, t, ek: true);
    expect(AkisCozucu.atlanan(b, AkisCozucu.serbest(b, esit(b))), greaterThan(4));
    expect(AkisCozucu.atlanan(b2, AkisCozucu.serbest(b2, esit(b2))), lessThan(AkisCozucu.enCokAtlanan));
  });
}
