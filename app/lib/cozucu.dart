import 'dart:math';
import 'dart:typed_data';

import 'kalip.dart';

/// Birden cok isareti iceren kayitta olasi tek isaret parcalari. Python karsiligi: ml/cumle/cozucu.py;
/// ayni sonucu verdigi test/cozucu_test.dart ile denetlenir.
class AkisParcasi {
  final int i, j; // kesim noktalari arasindaki dilim [i, j)
  final int bas, son; // modele verilecek kareler [bas, son)
  final double sure; // elin yukarida oldugu sure (sn)
  const AkisParcasi(this.i, this.j, this.bas, this.son, this.sure);
}

class AkisBolumu {
  final int dilim;
  final List<AkisParcasi> parcalar;
  final List<double> bos; // dilim basina etkin sure: atlanirsa cezasi buna gore
  const AkisBolumu(this.dilim, this.parcalar, this.bos);
}

/// Cozulen cumle ve her isareti veren parcanin sirasi.
class AkisSonucu {
  final Cumle cumle;
  final double puan; // isaret basina ortalama log puan
  final List<int> yol;
  const AkisSonucu(this.cumle, this.puan, this.yol);
}

class AkisCozucu {
  static const _yok = 1.6, _seviyeler = [.1, .2, .35, .5, .7], _enKisa = 2, _yakin = .25, _enCok = 7, _pay = 3;
  static const _uzun = 1.5, _ara = .6;
  static const _tepe = .05, _sd = .45, _agirlik = .25, _atla = 8.0, _eps = 1e-4;
  static final _mu = log(1.15);

  /// Bu puanin ustundeki cumle kabul edilir; onerilir (28_iki_asama.py, val akislariyla secildi).
  static const kabul = -2.8, oneri = -3.8;

  /// [ham]: kare basina en yukaridaki bilegin omuz genisligi cinsinden yuksekligi (asagi dogru artar,
  /// el yoksa buyuk). [t]: saniye.
  /// [ek]: el hic inmeden uzun suren bolumlere esit aralikli kesimler de onerilir (daha cok model cagrisi).
  static AkisBolumu bol(List<double> ham, List<double> t, {bool ek = false}) {
    final n = ham.length;
    if (n < 4) return const AkisBolumu(0, [], []);
    final q = Float32List.fromList([for (final v in ham) min(v, _yok)]);
    final y = Float32List.fromList([
      for (var i = 0; i < n; i++) min(q[max(i - 1, 0)], min(q[i], q[min(i + 1, n - 1)])),
    ]);
    final r = _yuzdelik(y, .85);
    final aday = <(double, int)>[];
    for (final s in _seviyeler) {
      var i = 0;
      while (i < n) {
        if (y[i] < r - s) {
          i++;
          continue;
        }
        var j = i;
        while (j < n && y[j] >= r - s) {
          j++;
        }
        if (i > 0 && j < n && j - i >= _enKisa) {
          final m = y.sublist(i, j).reduce(max);
          final z = [
            for (var k = i; k < j; k++)
              if (y[k] >= m - .03) k,
          ];
          aday.add((m, z[z.length ~/ 2]));
        }
        i = j;
      }
    }
    for (var i = 1; i < n - 1; i++) {
      if (y[i] < y[i - 1] || y[i] <= y[i + 1]) continue;
      var sol = y[i], sag = y[i];
      for (var j = i - 1; j >= 0 && y[j] <= y[i]; j--) {
        sol = min(sol, y[j]);
      }
      for (var j = i + 1; j < n && y[j] <= y[i]; j++) {
        sag = min(sag, y[j]);
      }
      if (y[i] - max(sol, sag) >= _tepe) aday.add((y[i], i));
    }
    aday.sort((a, b) => a.$1 != b.$1 ? b.$1.compareTo(a.$1) : b.$2.compareTo(a.$2));
    final sec = <int>[];
    for (final (_, c) in aday) {
      if (sec.length < _enCok && sec.every((k) => (t[c] - t[k]).abs() >= _yakin)) sec.add(c);
    }
    final etkin = [for (final v in y) v < r - .15];
    if (ek) {
      final k = [0, ...sec..sort(), n];
      final yeni = <int>{...sec};
      for (var i = 0; i + 1 < k.length; i++) {
        final e = [
          for (var c = k[i]; c < k[i + 1]; c++)
            if (etkin[c]) c,
        ];
        if (e.length < 2) continue;
        final sure = t[e.last] - t[e.first];
        if (sure < _uzun) continue;
        final adet = min((sure / _ara).round(), 6);
        for (var z = 1; z < adet; z++) {
          final hedef = t[e.first] + sure * z / adet;
          yeni.add(t.indexWhere((x) => x >= hedef));
        }
      }
      sec
        ..clear()
        ..addAll(yeni);
    }
    final k = [0, ...sec..sort(), n];
    final dt = _yuzdelik([for (var i = 1; i < n; i++) t[i] - t[i - 1]], .5);
    final bos = [for (var i = 0; i + 1 < k.length; i++) etkin.sublist(k[i], k[i + 1]).where((e) => e).length * dt];
    final p = <AkisParcasi>[];
    for (var i = 0; i + 1 < k.length; i++) {
      for (var j = i + 1; j < k.length; j++) {
        final e = [
          for (var c = k[i]; c < k[j]; c++)
            if (etkin[c]) c,
        ];
        if (e.length < 2) continue;
        final sure = t[e.last] - t[e.first] + dt;
        if (sure < .2 || sure > 4.5) continue;
        p.add(AkisParcasi(i, j, max(k[i], e.first - _pay), min(k[j], e.last + 1 + _pay), sure));
      }
    }
    return AkisBolumu(k.length - 1, p, bos);
  }

  static double _yuzdelik(List<double> v, double q) {
    final s = [...v]..sort();
    final u = q * (s.length - 1), a = u.floor(), b = min(a + 1, s.length - 1);
    return s[a] + (s[b] - s[a]) * (u - a);
  }

  static double _sure(double s) => -.5 * _agirlik * pow((log(s) - _mu) / _sd, 2);

  /// En tutarli [adet] cumle, puana gore. [olasilik]: parca basina 226 kelimenin olasiligi.
  static List<AkisSonucu> coz(AkisBolumu b, List<List<double>> olasilik, List<Cumle> cumleler, {int adet = 3}) {
    if (b.parcalar.isEmpty) return const [];
    final gelen = [
      for (var j = 0; j <= b.dilim; j++)
        [
          for (final (q, p) in b.parcalar.indexed)
            if (p.j == j) q,
        ],
    ];
    final sure = [for (final p in b.parcalar) _sure(p.sure)];
    final sonuc = <AkisSonucu>[];
    for (final c in cumleler) {
      final u = c.isaretler.length;
      final puan = [for (var j = 0; j <= b.dilim; j++) List.filled(u + 1, -1e9)];
      final geri = [for (var j = 0; j <= b.dilim; j++) List.filled(u + 1, -1)];
      puan[0][0] = 0;
      for (var j = 1; j <= b.dilim; j++) {
        for (var m = 0; m <= u; m++) {
          puan[j][m] = puan[j - 1][m] - _atla * b.bos[j - 1];
          if (m == 0) continue;
          for (final q in gelen[j]) {
            final v = puan[b.parcalar[q].i][m - 1] + log(olasilik[q][c.isaretler[m - 1]] + _eps) + sure[q];
            if (v > puan[j][m]) {
              puan[j][m] = v;
              geri[j][m] = q;
            }
          }
        }
      }
      final p = puan[b.dilim][u] / u;
      if (p < -20 || (sonuc.length >= adet && p <= sonuc.last.puan)) continue;
      final yol = <int>[];
      for (var j = b.dilim, m = u; j > 0;) {
        final q = geri[j][m];
        if (q < 0) {
          j--;
        } else {
          yol.insert(0, q);
          j = b.parcalar[q].i;
          m--;
        }
      }
      sonuc
        ..add(AkisSonucu(c, p, yol))
        ..sort((a, b) => b.puan.compareTo(a.puan));
      if (sonuc.length > adet) sonuc.removeLast();
    }
    return sonuc;
  }

  /// Kalip aramadan en tutarli bolunme: her parcada en olasi kelime. Cumle kabul edilmezse gosterilir.
  static List<int> serbest(AkisBolumu b, List<List<double>> olasilik) {
    final puan = List.filled(b.dilim + 1, 0.0), geri = List.filled(b.dilim + 1, -1);
    for (var j = 1; j <= b.dilim; j++) {
      puan[j] = puan[j - 1] - _atla * b.bos[j - 1];
      for (final (q, p) in b.parcalar.indexed) {
        if (p.j != j) continue;
        final v = puan[p.i] + log(olasilik[q].reduce(max) + _eps) + _sure(p.sure);
        if (v > puan[j]) {
          puan[j] = v;
          geri[j] = q;
        }
      }
    }
    final yol = <int>[];
    for (var j = b.dilim; j > 0;) {
      final q = geri[j];
      if (q < 0) {
        j--;
      } else {
        yol.insert(0, q);
        j = b.parcalar[q].i;
      }
    }
    return yol;
  }

  /// [yol]daki parcalarin disinda kalan etkin sure (sn): buradaki isaretler hic okunmamis demektir.
  static double atlanan(AkisBolumu b, List<int> yol) {
    var s = b.bos.fold(0.0, (a, x) => a + x);
    for (final q in yol) {
      for (var d = b.parcalar[q].i; d < b.parcalar[q].j; d++) {
        s -= b.bos[d];
      }
    }
    return s;
  }

  /// Bu kadar etkin sure bosta kaldiysa ek kesimlerle yeniden bolunur (29_yedek.py).
  static const enCokAtlanan = .6;
}
