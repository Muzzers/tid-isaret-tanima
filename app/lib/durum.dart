import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'cozucu.dart';
import 'kalip.dart';
import 'kategori.dart';

/// Kotlin tarafiyla konusan kanallar (MainActivity.kt).
const kontrol = MethodChannel('tid/control');
const _olaylar = EventChannel('tid/landmarks');

/// Kotlin'den gelen olaylar: yarim saniyede bir ozet (FPS, el sayisi) ya da {'segment': ...}.
/// Kanal tek dinleyici kabul ettigi icin uygulama boyunca tek bir abonelik paylasilir.
final Stream<Map> olayAkisi = _olaylar.receiveBroadcastStream().map((e) => e as Map).asBroadcastStream();

class Tahmin {
  final String ad;
  final double p;
  final int id;
  Tahmin(Map m) : ad = '${m['name']}', p = (m['p'] as num).toDouble(), id = (m['id'] as num?)?.toInt() ?? -1;

  String get yuzde => '%${(p * 100).toStringAsFixed(0)}';
}

/// Metindeki bir parca: tek kelime ya da kurulmus bir cumle.
class Parca {
  String metin;
  Parca(this.metin);
}

/// Ekranlar arasinda paylasilan durum: biriken metin, kurulmakta olan cumle, ayarlar, isaret listesi.
class UygulamaDurumu extends ChangeNotifier {
  final List<Parca> parcalar = [];
  final List<Isaret> dizi = []; // cumle modunda henuz metne eklenmemis isaretler
  List<(String, List<Isaret>)> oneriler = const []; // son kayitta kabul edilmeyen ama yakin cumleler
  double esik = 0.6; // ml/cumle/son_test.py: 0,6'da test isaretlerinin %92'si kabul, bunlarin %96'si dogru
  bool onKamera = true;
  bool surekli = false;
  bool cumleModu = false;
  bool supheliler = false; // isaret dilinde dogrulanmamis kaliplar da kullanilsin mi
  int hizModu = 1; // 0 hepsi CPU, 1 el GPU + poz CPU, 2 hepsi GPU
  List<String> isaretler = const []; // sinif numarasi sirasiyla, Turkce yazim
  List<String> _anahtarlar = const [];
  Map _kaliplar = const {};
  KalipMotoru? motor;
  Kategoriler kategoriler = Kategoriler.bos;

  String get metin => parcalar.map((p) => p.metin).join(' ');

  Parca ekle(String metin) {
    final p = Parca(metin);
    parcalar.add(p);
    notifyListeners();
    return p;
  }

  void sil(int i) {
    parcalar.removeAt(i);
    notifyListeners();
  }

  void temizle() {
    parcalar.clear();
    notifyListeners();
  }

  void ayarla(VoidCallback degisiklik) {
    degisiklik();
    notifyListeners();
  }

  /// Cumle modunda bir kaydi cozer. [y], [t]: kare basina bilek yuksekligi ve zaman; [sor]: parcalarin
  /// olasiliklarini modelden alir. Once az kesimle denenir, emin olunamazsa ek kesimlerle bir daha.
  /// Onceki cumle tamamsa metne gecer; degilse yeni isaretler onun devamina eklenir.
  /// Hic isaret bulunamazsa false doner.
  Future<bool> akisCoz(List<double> y, List<double> t, Future<List<List<double>>?> Function(AkisBolumu) sor) async {
    final b = AkisCozucu.bol(y, t);
    final p = b.parcalar.isEmpty ? null : await sor(b);
    if (p == null) return false;
    final cumleler = motor!.cumleler;
    var aday = [for (final s in AkisCozucu.coz(b, p, cumleler)) (s, p)];
    var kelimeler = [for (final q in AkisCozucu.serbest(b, p)) p[q]];
    if (aday.isEmpty || aday.first.$1.puan < AkisCozucu.kabul) {
      final b2 = AkisCozucu.bol(y, t, ek: true);
      final p2 = b2.dilim > b.dilim ? await sor(b2) : null;
      if (p2 != null) {
        aday.addAll([for (final s in AkisCozucu.coz(b2, p2, cumleler)) (s, p2)]);
        if (AkisCozucu.atlanan(b, AkisCozucu.serbest(b, p)) >= AkisCozucu.enCokAtlanan) {
          kelimeler = [for (final q in AkisCozucu.serbest(b2, p2)) p2[q]];
        }
      }
      aday.sort((a, b) => b.$1.puan.compareTo(a.$1.puan));
      final gorulen = <String>{};
      aday = [
        for (final a in aday)
          if (gorulen.add(a.$1.cumle.metin)) a,
      ];
    }
    List<Isaret> isaretler((AkisSonucu, List<List<double>>) a) => [
      for (final (i, q) in a.$1.yol.indexed) Isaret(a.$2[q], secim: a.$1.cumle.isaretler[i]),
    ];
    final onceki = motor!.coz(dizi).cumle;
    if (onceki != null) {
      parcalar.add(Parca(onceki.metin));
      dizi.clear();
    }
    oneriler = const [];
    if (dizi.isEmpty && aday.isNotEmpty && aday.first.$1.puan >= AkisCozucu.kabul) {
      dizi.addAll(isaretler(aday.first));
    } else {
      if (dizi.isEmpty) {
        oneriler = [
          for (final a in aday.take(3))
            if (a.$1.puan >= AkisCozucu.oneri) (a.$1.cumle.metin, isaretler(a)),
        ];
      }
      dizi.addAll(kelimeler.map(Isaret.new));
    }
    notifyListeners();
    return dizi.isNotEmpty;
  }

  void motoruKur() {
    motor = KalipMotoru(_kaliplar, _anahtarlar, supheliler: supheliler);
    notifyListeners();
  }

  Future<void> isaretleriYukle() async {
    isaretler = await kontrol.invokeListMethod<String>('signs') ?? const [];
    _anahtarlar = await kontrol.invokeListMethod<String>('signKeys') ?? const [];
    _kaliplar = jsonDecode(await rootBundle.loadString('assets/kaliplar.json')) as Map;
    kategoriler = Kategoriler(
      jsonDecode(await rootBundle.loadString('assets/kategoriler.json')) as Map,
      _kaliplar,
      _anahtarlar,
    );
    motoruKur();
  }
}

final durum = UygulamaDurumu();

const _harfler = 'aâbcçdefgğhıiîjklmnoöprsştuûüvyz';

/// Turkce alfabe sirasina gore siralama anahtari (c < ç, o < ö ...).
String siraAnahtari(String s) {
  final k = StringBuffer();
  for (final r in s.replaceAll('I', 'ı').replaceAll('İ', 'i').toLowerCase().runes) {
    final c = String.fromCharCode(r);
    final i = _harfler.indexOf(c);
    k.writeCharCode(i < 0 ? r : 0x100 + i);
  }
  return k.toString();
}

/// Aramada "corba" yazinca "çorba" da bulunsun diye harfleri sadelestirir.
String sadelestir(String s) {
  const a = 'çğıöşüâîûÇĞİÖŞÜI', b = 'cgiosuaiucgiosui';
  final k = StringBuffer();
  for (final r in s.runes) {
    final c = String.fromCharCode(r);
    final i = a.indexOf(c);
    k.write(i < 0 ? c : b[i]);
  }
  return k.toString().toLowerCase();
}
