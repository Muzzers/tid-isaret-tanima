import 'dart:math';

/// Taninan tek bir isaret: modelin 226 kelime icin verdigi olasiliklar ve (varsa) kullanicinin secimi.
class Isaret {
  final List<double> p;
  int? secim;

  Isaret(this.p, {this.secim});

  /// En olasi [n] kelimenin numaralari.
  List<int> ilk(int n) {
    final s = List.generate(p.length, (i) => i)..sort((a, b) => p[b].compareTo(p[a]));
    return s.take(n).toList();
  }

  int get enIyi => secim ?? ilk(1).first;

  /// Kullanici bir kelime sectiyse o kesin kabul edilir.
  double logP(int k) => log((secim == null ? p[k] : (secim == k ? 1.0 : 0.0)) + 1e-6);
}

class Cumle {
  final List<int> isaretler;
  final String metin;
  final int kalip; // kaliplar.json'daki sira
  const Cumle(this.isaretler, this.metin, this.kalip);
}

class Aday {
  final Cumle cumle;
  final double guven; // isaret olasiliklarinin geometrik ortalamasi
  const Aday(this.cumle, this.guven);
}

/// Bir isaret dizisinin cozumu.
class Cozum {
  final List<Aday> adaylar; // en olasi cumleler, buyukten kucuge
  final bool devamEdebilir; // dizi daha uzun bir cumlenin basi olabilir
  const Cozum(this.adaylar, this.devamEdebilir);

  Cumle? get cumle => adaylar.isNotEmpty && adaylar.first.guven >= KalipMotoru.esik ? adaylar.first.cumle : null;

  /// Kabul edilmeyen ama yakin cumleler ("Bunu mu demek istediniz?").
  List<Cumle> get oneriler => cumle != null
      ? const []
      : [
          for (final a in adaylar.take(3))
            if (a.guven >= KalipMotoru.oneriEsigi) a.cumle,
        ];
}

/// ml/kaliplar.json'daki bosluklu kaliplari acar (ml/kaliplar.py ile ayni kural) ve taninan isaretleri
/// bilinen Turkce cumlelerle eslestirir. Yalnizca listedeki cumleleri kurar.
class KalipMotoru {
  /// AUTSL val ile secildi: kaliba uyan dizilerin ~%93-96'si gecer, kalip disi dizilerin ~%1'i.
  static const esik = 0.10;
  static const oneriEsigi = 0.02;

  final List<Cumle> cumleler = [];

  /// [anahtarlar]: sinif numarasi sirasiyla kelime adlari (signs.csv 2. sutun).
  KalipMotoru(Map veri, List<String> anahtarlar, {bool supheliler = false}) {
    final no = {for (final (i, a) in anahtarlar.indexed) a: i};
    final kumeler = veri['kumeler'] as Map;
    for (final (sira, k) in (veri['kaliplar'] as List).cast<Map>().indexed) {
      if (k['supheli'] == true && !supheliler) continue;
      final parcalar = '${k['isaret']}'.split(' ');
      final haric = (k['haric'] as List? ?? const []).cast<String>();
      var diziler = <List<String>>[[]];
      for (final x in parcalar) {
        final secenek = x.startsWith('[') ? (kumeler[_kume(x)] as Map).keys.cast<String>() : [x];
        diziler = [
          for (final d in diziler)
            for (final s in secenek) [...d, s],
        ];
      }
      for (final d in diziler) {
        if (haric.contains(d.join(' '))) continue;
        final dolu = {
          for (final (i, x) in parcalar.indexed)
            if (x.startsWith('[')) _kume(x): d[i],
        };
        String doldur(String cikti) => cikti.replaceAllMapped(
          RegExp(r'\{(\w+)\.(\w+)\}'),
          (m) => '${((kumeler[m[1]] as Map)[dolu[m[1]]] as Map)[m[2]]}',
        );
        final numara = [for (final w in d) no[w]!];
        cumleler.add(Cumle(numara, doldur('${k['cikti']}'), sira));
        if (k['ben_eki'] == true) {
          cumleler.add(
            Cumle([no['ben']!, ...numara], doldur('${k['cikti']}'.replaceAll('{KISI.ad}', '{KISI.benli}')), sira),
          );
        }
      }
    }
  }

  static String _kume(String x) => x.substring(1, x.length - 1);

  Cozum coz(List<Isaret> dizi) {
    if (dizi.isEmpty) return const Cozum([], false);
    final adaylar = <Aday>[];
    var devam = false;
    for (final c in cumleler) {
      if (c.isaretler.length < dizi.length) continue;
      var t = 0.0;
      for (var i = 0; i < dizi.length; i++) {
        t += dizi[i].logP(c.isaretler[i]);
      }
      final g = exp(t / dizi.length);
      if (c.isaretler.length == dizi.length) {
        adaylar.add(Aday(c, g));
      } else if (g >= esik) {
        devam = true;
      }
    }
    adaylar.sort((a, b) => b.guven.compareTo(a.guven));
    return Cozum(adaylar.take(5).toList(), devam);
  }
}
