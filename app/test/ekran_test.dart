import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tid_app/durum.dart';
import 'package:tid_app/hareket.dart';
import 'package:tid_app/iskelet.dart';
import 'package:tid_app/main.dart';

final satirlar = File(
  'android/app/src/main/assets/signs.csv',
).readAsLinesSync().skip(1).map((l) => l.split(',')).toList();
int no(String ad) => satirlar.indexWhere((s) => s[1] == ad);

Map sonuc(Map<String, double> p) {
  final l = Float64List(226)..fillRange(0, 226, 0.0001);
  p.forEach((k, v) => l[no(k)] = v);
  return {'frames': 30, 'ms': 5, 'top': <Map>[], 'probs': l};
}

/// Cumle kaydi: her isaret icin eller 1,2 sn yukarida, arada 1 sn asagida. Modele yalnizca tek isareti
/// kapsayan parca sorulursa o kelime cikar, birden cok isaret kapsayan parcada belirsiz kalir.
List<Map<String, double>> akisIsaretleri = [];
Map akis(List<Map<String, double>> isaretler) {
  akisIsaretleri = isaretler;
  final y = [for (var i = 0; i < 10 + 22 * isaretler.length; i++) i >= 10 && (i - 10) % 22 < 12 ? 0.3 : 1.5];
  return {
    'stream': 1,
    'y': Float64List.fromList(y),
    't': Float64List.fromList([for (var i = 0; i < y.length; i++) i / 10]),
  };
}

List<Float64List> parcaSonucu(List<int> r) => [
  for (var q = 0; q < r.length; q += 2)
    () {
      final ic = [
        for (final (i, m) in akisIsaretleri.indexed)
          if (r[q] < 10 + 22 * i + 12 && r[q + 1] > 10 + 22 * i) m,
      ];
      return sonuc(ic.length == 1 ? ic.first : {})['probs'] as Float64List;
    }(),
];

void main() {
  final b = TestWidgetsFlutterBinding.ensureInitialized();
  Map siradaki = {};
  final cagrilar = <String>[];

  setUp(() {
    final m = b.defaultBinaryMessenger;
    m.setMockMethodCallHandler(
      SystemChannels.platform_views,
      (c) async => switch (c.method) {
        'create' => 0,
        'resize' => {'width': (c.arguments as Map)['width'], 'height': (c.arguments as Map)['height']},
        _ => null,
      },
    );
    m.setMockMethodCallHandler(const MethodChannel('tid/landmarks'), (_) async => null);
    m.setMockMethodCallHandler(kontrol, (c) async {
      cagrilar.add('${c.method}:${c.arguments}');
      return switch (c.method) {
        'ensureCamera' => true,
        'signs' => [for (final s in satirlar) s[3]],
        'signKeys' => [for (final s in satirlar) s[1]],
        'record' => c.arguments == true ? null : siradaki,
        'saveLast' => '/kayit.json',
        'classifyRanges' => parcaSonucu(((c.arguments as Map)['ranges'] as List).cast<int>()),
        _ => null,
      };
    });
    durum.parcalar.clear();
    durum.dizi.clear();
    durum.cumleModu = durum.surekli = false;
  });

  Future<void> ac(WidgetTester t, {double yazi = 1}) async {
    t.view.physicalSize = const Size(360, 720);
    t.view.devicePixelRatio = 1;
    t.platformDispatcher.textScaleFactorTestValue = yazi;
    addTearDown(t.view.reset);
    addTearDown(t.platformDispatcher.clearAllTestValues);
    await t.runAsync(() async {
      await t.pumpWidget(const TidApp());
      await Future.delayed(const Duration(milliseconds: 200));
    });
    await t.pump();
    await t.pump(const Duration(milliseconds: 500));
  }

  Future<void> yap(WidgetTester t, Map r) async {
    siradaki = r;
    await t.tap(find.byIcon(Icons.fiber_manual_record));
    await t.pump();
    await t.tap(find.text('Bitir ve tanı'));
    await t.pump();
    await t.pump(const Duration(milliseconds: 400));
  }

  Future<void> bas(WidgetTester t, Finder f) async {
    await t.ensureVisible(f);
    await t.pump();
    await t.tap(f);
    await t.pump();
    await t.pump(const Duration(milliseconds: 500));
  }

  testWidgets('kelime: emin olunmayan isarette aday secilir, degistirilir, geri alinir', (t) async {
    await ac(t);
    await yap(t, sonuc({'okul': 0.4, 'ev': 0.3, 'doktor': 0.2}));
    expect(durum.metin, '');
    await bas(t, find.text('ev'));
    expect(durum.metin, 'ev');
    await bas(t, find.text('doktor'));
    expect(durum.metin, 'doktor', reason: 'ikinci secim eklenmez, yerine gecer');
    await bas(t, find.text('Geri al'));
    expect(durum.metin, '');
    await yap(t, sonuc({'okul': 0.9}));
    expect(durum.metin, 'okul');
  });

  testWidgets('cumle: tek kayittaki isaretler Turkce cumleye donusur', (t) async {
    await ac(t);
    await t.tap(find.text('Cümle'));
    await t.pump();
    expect(cagrilar.last, 'setSentence:true');
    await yap(
      t,
      akis([
        {'ben': 0.9},
        {'aglamak': 0.5, 'yorgun': 0.3},
      ]),
    );
    expect(find.text('Ağlıyorum.'), findsOneWidget);
    await bas(t, find.widgetWithText(ActionChip, satirlar[no('aglamak')][3]));
    await bas(t, find.text('yorgun').last);
    expect(find.text('Yorgunum.'), findsOneWidget);
    // Siradaki cumle kaydedilince onceki kendiliginden metne gecer.
    await yap(
      t,
      akis([
        {'ben': 0.9},
        {'hasta': 0.8},
        {'doktor': 0.4, 'okul': 0.5},
        {'nerede': 0.9},
      ]),
    );
    expect(find.text('Hastayım, doktor nerede?'), findsOneWidget);
    expect(durum.metin, 'Yorgunum.');
    await bas(t, find.text('Cümleyi metne ekle'));
    expect(durum.metin, 'Yorgunum. Hastayım, doktor nerede?');
    expect(durum.dizi, isEmpty);
  });

  testWidgets('cumle: yarim kalan cumle sonraki kayitla tamamlanir', (t) async {
    await ac(t);
    await t.tap(find.text('Cümle'));
    await t.pump();
    await yap(
      t,
      akis([
        {'ben': 0.9},
      ]),
    );
    expect(find.textContaining('henüz tamamlanmadı'), findsOneWidget);
    await yap(
      t,
      akis([
        {'yorgun': 0.9},
      ]),
    );
    expect(find.text('Yorgunum.'), findsOneWidget);
  });

  testWidgets('cumle: uymayan dizi zorlanmaz, isaret kaldirilabilir', (t) async {
    await ac(t);
    await t.tap(find.text('Cümle'));
    await t.pump();
    await yap(
      t,
      akis([
        {'fil': 0.9},
        {'telefon': 0.9},
        {'nerede': 0.9},
      ]),
    );
    expect(find.textContaining('uymuyor'), findsOneWidget);
    await bas(t, find.widgetWithText(ActionChip, 'fil'));
    await bas(t, find.text('Bu işareti kaldır'));
    expect(find.text('Telefon nerede?'), findsOneWidget);
    await yap(
      t,
      akis([
        {'fil': 0.9},
        {'savas': 0.9},
      ]),
    );
    await bas(t, find.text('Temizle'));
    expect(durum.dizi, isEmpty);
    expect(durum.metin, 'Telefon nerede?');
  });

  testWidgets('cumle: el hic kalkmadiysa uyari', (t) async {
    await ac(t);
    await t.tap(find.text('Cümle'));
    await t.pump();
    await yap(t, akis([]));
    expect(find.textContaining('İşaret bulunamadı'), findsOneWidget);
  });

  testWidgets('hata mesaji gorunur, diziye bir sey eklenmez', (t) async {
    await ac(t);
    await yap(t, {'error': 'El görünmedi.'});
    expect(find.text('El görünmedi.'), findsOneWidget);
    expect(durum.metin, '');
  });

  testWidgets('surekli kelime modu bir bolumdeki isaretleri ayirir', (t) async {
    await ac(t);
    await t.tap(find.text('Sürekli'));
    await t.pump();
    final olay = const StandardMethodCodec().encodeSuccessEnvelope({
      'segment': akis([
        {'okul': 0.9},
        {'uzak': 0.8},
        {'ev': 0.3, 'okul': 0.2},
      ]),
    });
    await t.runAsync(() async {
      await b.defaultBinaryMessenger.handlePlatformMessage('tid/landmarks', olay, (_) {});
      await Future.delayed(const Duration(milliseconds: 50));
    });
    await t.pump();
    expect(durum.metin, 'okul uzak', reason: 'emin olunmayan sonuncu eklenmez');
    await bas(t, find.text('ev'));
    expect(durum.metin, 'okul uzak ev');
  });

  testWidgets('ayarlar surekli modu durdurup geri acar', (t) async {
    await ac(t);
    await t.tap(find.text('Sürekli'));
    await t.pump();
    cagrilar.clear();
    await bas(t, find.byIcon(Icons.settings_outlined));
    expect(find.text('Güven eşiği'), findsOneWidget);
    expect(cagrilar.last, 'setContinuous:false');
    await bas(t, find.byType(BackButton));
    await t.pump(const Duration(milliseconds: 500));
    expect(cagrilar.last, 'setContinuous:true');
  });

  testWidgets('kameraya fazla yakinken uyari cikar, duzelince kaybolur', (t) async {
    await ac(t);
    Future<void> gonder(String durus) async {
      final olay = const StandardMethodCodec().encodeSuccessEnvelope({'fps': 10.0, 'hands': 2, 'durus': durus});
      await b.defaultBinaryMessenger.handlePlatformMessage('tid/landmarks', olay, (_) {});
      await t.pump(const Duration(milliseconds: 100));
      await t.pump();
    }

    await gonder('yakin');
    expect(find.textContaining('geri çekilin'), findsOneWidget);
    await gonder('tamam');
    expect(find.textContaining('geri çekilin'), findsNothing);
  });

  testWidgets('cumle listesi aranir', (t) async {
    await ac(t);
    await bas(t, find.text('İşaretler'));
    await bas(t, find.text('Cümleler'));
    await t.enterText(find.byType(TextField).last, 'doktor');
    await t.pump();
    expect(find.text('Doktor nerede?'), findsOneWidget);
  });

  testWidgets('kelimeler kategoriye gore suzulur', (t) async {
    await ac(t);
    await bas(t, find.text('İşaretler'));
    expect(find.text('abla'), findsOneWidget);
    await bas(t, find.widgetWithText(ChoiceChip, 'Sağlık ve acil durum'));
    expect(find.text('abla'), findsNothing);
    expect(find.text('doktor'), findsOneWidget);
    await bas(t, find.widgetWithText(ChoiceChip, 'Tümü'));
    expect(find.text('abla'), findsOneWidget);
  });

  testWidgets('cumleler kategoriye gore suzulur, sunum konusmalari sirali', (t) async {
    await ac(t);
    await bas(t, find.text('İşaretler'));
    await bas(t, find.text('Cümleler'));
    await bas(t, find.widgetWithText(ChoiceChip, 'Sunum').last);
    expect(find.text('Tanışma'), findsOneWidget);
    expect(find.text('Sen kimsin?'), findsOneWidget);
    await bas(t, find.widgetWithText(ChoiceChip, 'Sağlık ve acil durum').last);
    expect(find.text('Tanışma'), findsNothing);
    expect(find.text('Yardım edin!'), findsOneWidget);
    expect(find.text('Selam!'), findsNothing);
  });

  testWidgets('cumlenin hareketi oynar, yapilan isaret vurgulanir', (t) async {
    await ac(t);
    await bas(t, find.text('İşaretler'));
    await bas(t, find.text('Cümleler'));
    await t.enterText(find.byType(TextField).last, 'doktor nerede');
    await t.pump();
    await bas(t, find.text('Doktor nerede?'));
    expect(find.byType(CumleAnimasyonu), findsOneWidget);
    bool secili(String ad) => t.widget<ChoiceChip>(find.widgetWithText(ChoiceChip, ad)).selected;
    expect(secili('1. doktor'), isTrue);
    await t.pump(const Duration(milliseconds: 2000));
    await t.pump();
    expect(secili('1. doktor'), isFalse);
    expect(secili('2. nerede'), isTrue);
    await bas(t, find.text('2. nerede'));
    expect(find.byType(IskeletAnimasyonu), findsOneWidget);
  });

  testWidgets('buyuk yazi boyutunda tasma yok', (t) async {
    await ac(t, yazi: 1.3);
    await yap(t, sonuc({'yemek_pisirmek': 0.9, 'gecmis_olsun': 0.05}));
    await t.tap(find.text('Cümle'));
    await t.pump();
    await yap(
      t,
      akis([
        {'ben': 0.9},
        {'yemek_pisirmek': 0.9},
      ]),
    );
    expect(find.text('Yemek pişiriyorum.'), findsOneWidget);
  });

  testWidgets('gonullu testi: geri sayim iptal edilir, kayit kendiliginden biter', (t) async {
    await ac(t);
    siradaki = {
      'top': [
        {'name': 'okul', 'p': 0.9, 'id': no('okul')},
      ],
    };
    await bas(t, find.text('İşaretler'));
    await bas(t, find.byIcon(Icons.assignment_outlined));
    await t.scrollUntilVisible(find.text('Teste başla'), 100, scrollable: find.byType(Scrollable).first);
    await bas(t, find.text('Teste başla'));
    cagrilar.clear();
    await t.tap(find.text('Kaydet'));
    await t.pump();
    expect(find.text('3'), findsOneWidget);
    await t.pump(const Duration(seconds: 1));
    expect(find.text('2'), findsOneWidget);
    await t.tap(find.text('İptal'));
    await t.pump(const Duration(seconds: 5));
    expect(cagrilar, isEmpty);

    await t.tap(find.text('Kaydet'));
    await t.pump();
    for (var i = 0; i < 3; i++) {
      expect(cagrilar, isEmpty);
      await t.pump(const Duration(seconds: 1));
    }
    expect(cagrilar, ['recordAuto:null']);
    expect(find.text('Şimdi'), findsOneWidget);
    final olay = const StandardMethodCodec().encodeSuccessEnvelope({'autoStop': true});
    for (var i = 0; i < 2; i++) {
      // ikinci bildirim kaydi bir daha bitirmemeli
      await b.defaultBinaryMessenger.handlePlatformMessage('tid/landmarks', olay, (_) {});
      await t.pump(const Duration(milliseconds: 100));
    }
    expect(cagrilar.where((c) => c == 'record:false').length, 1);
    expect(cagrilar.where((c) => c.startsWith('saveLast')).length, 1);
    expect(find.text('Şimdi'), findsNothing);
    expect(find.text('Sonraki'), findsOneWidget);
  });
}
