import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/kalip.dart';
import 'package:tid_app/kategori.dart';

import 'kalip_test.dart' show anahtarlar, veri;

void main() {
  final motor = KalipMotoru(veri, anahtarlar);
  final k = Kategoriler(jsonDecode(File('assets/kategoriler.json').readAsStringSync()) as Map, veri, anahtarlar);
  Set<String> konu(String metin) => k.cumleninki(motor.cumleler.firstWhere((c) => c.metin == metin));

  test('butun kelimelerin kategorisi var', () {
    final hepsi = {for (final x in k.liste) ...x.kelimeler};
    expect([for (var i = 0; i < anahtarlar.length; i++) if (!hepsi.contains(i)) anahtarlar[i]], isEmpty);
  });

  test('cumlenin konusu kelimelerinden cikar', () {
    expect(konu('Hastayım, doktor nerede?'), {'Sağlık ve acil durum'});
    expect(konu('Annem evde yemek pişiriyor.'), {'Aile ve insanlar', 'Ev ve eşya', 'Yiyecek ve içecek'});
    expect(konu('Nasılsın?'), {'Selamlaşma ve nezaket'});
    expect(motor.cumleler.where((c) => k.cumleninki(c).isEmpty), isEmpty);
  });

  test('sunumdaki butun cumleler uygulamada var', () {
    final diziler = {for (final c in motor.cumleler) c.isaretler.join(' ')};
    for (final s in k.sunum) {
      for (final d in s.cumleler) {
        expect(diziler, contains(d.join(' ')), reason: s.baslik);
      }
    }
  });
}
