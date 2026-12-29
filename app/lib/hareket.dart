import 'dart:math';

import 'package:flutter/material.dart';

import 'iskelet.dart';

/// Kelimelerin ornek hareketlerini (reference.bin) tek bir akici cumle hareketine birlestirir.
/// Kelimeler farkli kisilerin ayri kayitlaridir; bu yuzden:
///  - her kelimenin basindaki ve sonundaki "eller asagida" kisim kesilir (cumlenin basi ve sonu haric),
///  - baskin el butun kelimelerde ayni tarafa getirilir,
///  - kelimeler arasina yumusak gecis kareleri eklenir.
/// Ayni hesap: ml/cumle_hareketi.py (test/hareket_ornek.json ile karsilastirilir).
class CumleHareketi {
  static const kareHizi = 24; // kelime animasyonu: 48 kare = 2 sn

  final List<List<double>> kareler;
  final List<(int, int)> araliklar; // her kelimenin ilk ve son karesi; aradakiler gecis

  const CumleHareketi(this.kareler, this.araliklar);

  double get sure => kareler.length / kareHizi;

  /// [kare] sirasinda yapilan kelime; geciste bir sonraki kelime.
  int kelime(int kare) {
    for (final (i, a) in araliklar.indexed) {
      if (kare <= a.$2) return i;
    }
    return araliklar.length - 1;
  }

  factory CumleHareketi.kur(List<int> isaretler) => CumleHareketi.birlestir([
    for (final s in isaretler) [for (var k = 0; k < Referans.kareSayisi; k++) Referans.kare(s, k)],
  ]);

  factory CumleHareketi.birlestir(List<List<List<double>>> kelimeler) {
    final kareler = <List<double>>[];
    final araliklar = <(int, int)>[];
    for (final (i, ham) in kelimeler.indexed) {
      var k = _duzelt(ham);
      if (_etkinlik(k, 1) > 1.25 * _etkinlik(k, 0)) k = [for (final v in k) _aynala(v)];
      var (bas, son) = _etkinKisim(k);
      bas = max(0, bas - (i == 0 ? 8 : 1));
      son = min(k.length - 1, son + (i == kelimeler.length - 1 ? 10 : 1));
      if (kareler.isNotEmpty) kareler.addAll(_gecis(kareler.last, k[bas]));
      araliklar.add((kareler.length, kareler.length + son - bas));
      kareler.addAll(k.sublist(bas, son + 1));
    }
    return CumleHareketi(kareler, araliklar);
  }

  // Kare duzeni: 0-83 iki el (21'er nokta), 84-97 govde, 98-99 el gorunuyor mu. El 0'in bilegi 94-95, el 1'inki 96-97.
  static int _bx(int el) => 94 + 2 * el;

  static double _uzaklik(double dx, double dy) => sqrt(dx * dx + dy * dy);

  static double _ara(double a, double b, double o) => a * (1 - o) + b * o;

  /// El ile bilegin ayri yerde gorundugu (hatali) kareleri ve elin kayboldugu kisa anlari komsu karelerden doldurur.
  static List<List<double>> _duzelt(List<List<double>> ham) {
    final k = [for (final v in ham) List.of(v)];
    void doldur(List<int> iyi, void Function(List<double> v, List<double> a, List<double> b, double o) yaz) {
      for (var i = 0; i + 1 < iyi.length; i++) {
        final a = iyi[i], b = iyi[i + 1];
        for (var f = a + 1; f < b; f++) {
          yaz(k[f], k[a], k[b], (f - a) / (b - a));
        }
      }
    }

    for (var s = 0; s < 2; s++) {
      final x = _bx(s), e = s * 42;
      bool hatali(List<double> v) => v[98 + s] > 0.5 && _uzaklik(v[e] - v[x], v[e + 1] - v[x + 1]) > 0.35;
      doldur(
        [
          for (final (f, v) in k.indexed)
            if (!hatali(v)) f,
        ],
        (v, a, b, o) {
          v[x] = _ara(a[x], b[x], o);
          v[x + 1] = _ara(a[x + 1], b[x + 1], o);
          v[98 + s] = 0;
        },
      );
    }
    for (var s = 0; s < 2; s++) {
      doldur(
        [
          for (final (f, v) in k.indexed)
            if (v[98 + s] > 0.5) f,
        ],
        (v, a, b, o) {
          for (var j = s * 42; j < s * 42 + 42; j++) {
            v[j] = _ara(a[j], b[j], o);
          }
          v[98 + s] = 1;
        },
      );
    }
    return k;
  }

  /// Elin ne kadar kullanildigi: kare basina aldigi yol + ne kadar yukarida durdugu.
  static double _etkinlik(List<List<double>> k, int el) {
    final x = _bx(el);
    var yol = 0.0, yukari = 0.0;
    for (final (f, v) in k.indexed) {
      if (f > 0) yol += _uzaklik(v[x] - k[f - 1][x], v[x + 1] - k[f - 1][x + 1]);
      yukari += max(0.0, 1.0 - v[x + 1]);
    }
    return (yol * 10 + yukari) / k.length;
  }

  static List<double> _aynala(List<double> v) => [
    for (final j in _aynaSirasi) j < 98 && j.isEven ? -v[j] : v[j],
  ];

  static final List<int> _aynaSirasi = [
    for (var j = 42; j < 84; j++) j,
    for (var j = 0; j < 42; j++) j,
    84, 85, 88, 89, 86, 87, 92, 93, 90, 91, 96, 97, 94, 95, 99, 98,
  ];

  /// En az bir elin yukarida oldugu ilk ve son kare.
  static (int, int) _etkinKisim(List<List<double>> k) {
    final y = [for (final v in k) min(v[95], v[97])];
    final enUst = y.reduce(min), enAlt = y.reduce(max);
    if (enAlt - enUst < 0.25) return (0, k.length - 1);
    bool etkin(double q) => q <= enUst + 0.6 * (enAlt - enUst);
    return (y.indexWhere(etkin), y.lastIndexWhere(etkin));
  }

  static List<List<double>> _gecis(List<double> a, List<double> b) {
    final yol = max(_uzaklik(b[94] - a[94], b[95] - a[95]), _uzaklik(b[96] - a[96], b[97] - a[97]));
    final n = (6 + 5 * yol + 0.5).floor().clamp(7, 14);
    return [for (var i = 1; i < n; i++) _araKare(a, b, i / n)];
  }

  static List<double> _araKare(List<double> a, List<double> b, double t) {
    final o = t * t * (3 - 2 * t);
    final v = [for (var j = 0; j < a.length; j++) _ara(a[j], b[j], o)];
    for (var s = 0; s < 2; s++) {
      final aVar = a[98 + s] > 0.5, bVar = b[98 + s] > 0.5;
      if (aVar == bVar) {
        v[98 + s] = aVar ? 1 : 0;
        continue;
      }
      // El yalnizca bir tarafta gorunuyor: o elin bicimi bilekle birlikte tasinir.
      final kaynak = aVar ? a : b, x = _bx(s);
      for (var j = 0; j < 42; j++) {
        v[s * 42 + j] = kaynak[s * 42 + j] + v[x + j % 2] - kaynak[x + j % 2];
      }
      v[98 + s] = (aVar ? o < 0.5 : o >= 0.5) ? 1 : 0;
    }
    return v;
  }
}

/// Bir cumlenin hareketini dongu halinde oynatir; yapilan kelimenin sirasini [aktif]'e yazar.
class CumleAnimasyonu extends StatefulWidget {
  final CumleHareketi hareket;
  final ValueNotifier<int> aktif;
  final bool cevir;
  final double hiz;

  const CumleAnimasyonu({
    super.key,
    required this.hareket,
    required this.aktif,
    this.cevir = false,
    this.hiz = 1.0,
  });

  @override
  State<CumleAnimasyonu> createState() => _CumleAnimasyonuState();
}

class _CumleAnimasyonuState extends State<CumleAnimasyonu> with SingleTickerProviderStateMixin {
  static const _bekleme = 0.8;
  late final AnimationController _c = AnimationController(vsync: this);

  int get _kare {
    final h = widget.hareket;
    return (_c.value * (h.sure + _bekleme) * CumleHareketi.kareHizi).floor().clamp(0, h.kareler.length - 1);
  }

  @override
  void initState() {
    super.initState();
    _c.addListener(() => widget.aktif.value = widget.hareket.kelime(_kare));
    _baslat();
  }

  void _baslat() {
    _c.duration = Duration(milliseconds: ((widget.hareket.sure + _bekleme) * 1000 / widget.hiz).round());
    _c.repeat();
  }

  @override
  void didUpdateWidget(CumleAnimasyonu old) {
    super.didUpdateWidget(old);
    if (old.hiz != widget.hiz) _baslat();
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final renk = Theme.of(context).colorScheme;
    return AnimatedBuilder(
      animation: _c,
      builder: (_, _) => CustomPaint(
        size: Size.infinite,
        painter: IskeletCizici(
          widget.hareket.kareler[_kare],
          cevir: widget.cevir,
          govde: renk.onSurfaceVariant,
          el1: renk.primary,
          el2: renk.tertiary,
        ),
      ),
    );
  }
}
