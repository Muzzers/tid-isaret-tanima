import 'package:flutter/material.dart';

import 'kalip.dart';

class Kategori {
  final String ad;
  final Set<int> kelimeler;
  final bool genel; // eylem, soru gibi her konuda gecen kelimeler
  const Kategori(this.ad, this.kelimeler, {this.genel = false});
}

/// Sunumda ya da alistirmada sirayla gosterilecek kisa bir konusma.
class Konusma {
  final String baslik;
  final List<List<int>> cumleler; // isaret numaralari
  const Konusma(this.baslik, this.cumleler);
}

/// assets/kategoriler.json ve kaliplar.json'daki "sunum" bolumu.
class Kategoriler {
  static const bos = Kategoriler._([], {}, []);

  final List<Kategori> liste;
  final Map<String, String> _ozel; // kelimelerinden konusu anlasilmayan cumleler
  final List<Konusma> sunum;

  const Kategoriler._(this.liste, this._ozel, this.sunum);

  /// [anahtarlar]: sinif numarasi sirasiyla kelime adlari (signs.csv 2. sutun).
  factory Kategoriler(Map veri, Map kaliplar, List<String> anahtarlar) {
    final no = {for (final (i, a) in anahtarlar.indexed) a: i};
    String dizi(String isaretler) => isaretler.split(' ').map((a) => no[a]!).join(' ');
    return Kategoriler._(
      [
        for (final k in (veri['kategoriler'] as List).cast<Map>())
          Kategori('${k['ad']}', {for (final a in k['kelimeler'] as List) no[a]!}, genel: k['genel'] == true),
      ],
      {for (final e in (veri['cumle_kategorisi'] as Map).entries) dizi('${e.key}'): '${e.value}'},
      [
        for (final s in (kaliplar['sunum'] as List).cast<Map>())
          Konusma('${s['baslik']}', [
            for (final c in s['cumleler'] as List) [for (final a in '$c'.split(' ')) no[a]!],
          ]),
      ],
    );
  }

  /// Cumlenin konulari: icindeki kelimelerin kategorileri. Genel kategoriler yalnizca baskasi yoksa sayilir.
  Set<String> cumleninki(Cumle c) {
    final ozel = _ozel[c.isaretler.join(' ')];
    if (ozel != null) return {ozel};
    final hepsi = [
      for (final k in liste)
        if (c.isaretler.any(k.kelimeler.contains)) k,
    ];
    final konulu = hepsi.where((k) => !k.genel);
    return {for (final k in konulu.isEmpty ? hepsi : konulu) k.ad};
  }
}

/// Yana kaydirilan kategori dugmeleri; null "Tümü" demektir.
class KategoriSecici extends StatelessWidget {
  final List<String> adlar;
  final String? secili;
  final ValueChanged<String?> onSecim;

  const KategoriSecici({super.key, required this.adlar, required this.secili, required this.onSecim});

  @override
  Widget build(BuildContext context) => SingleChildScrollView(
    scrollDirection: Axis.horizontal,
    padding: const EdgeInsets.symmetric(horizontal: 16),
    child: Row(
      children: [
        for (final ad in [null, ...adlar])
          Padding(
            padding: const EdgeInsets.only(right: 8),
            child: ChoiceChip(
              label: Text(ad ?? 'Tümü'),
              selected: ad == secili,
              showCheckmark: false,
              onSelected: (_) => onSecim(ad),
            ),
          ),
      ],
    ),
  );
}
