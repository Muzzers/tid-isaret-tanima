import 'package:flutter/material.dart';

import 'cumle_detayi.dart';
import 'durum.dart';
import 'kalip.dart';
import 'kategori.dart';

/// Cumle modunun kurabildigi butun cumleler, konulara ayrilmis; dokununca nasil yapildigi oynatilir.
/// "Sunum" altinda, sirayla gosterilebilecek kisa konusmalar vardir.
class CumleListesi extends StatefulWidget {
  const CumleListesi({super.key});

  @override
  State<CumleListesi> createState() => _CumleListesiState();
}

class _CumleListesiState extends State<CumleListesi> {
  static const _sunum = 'Sunum';

  String _ara = '';
  String? _kategori;

  Widget _satir(Cumle c, {int? sira}) => ListTile(
    leading: sira == null ? null : CircleAvatar(radius: 14, child: Text('$sira')),
    title: Text(c.metin),
    subtitle: Text(c.isaretler.map((i) => durum.isaretler[i]).join(' → ')),
    trailing: const Icon(Icons.play_circle_outline),
    onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => CumleDetayi(cumle: c))),
  );

  /// Konusmalar basliklariyla, cumleleri numarali. [uygun]: aramaya uyan cumleler.
  List<Widget> _konusmalar(bool Function(Cumle) uygun) {
    final bul = {for (final c in durum.motor?.cumleler ?? const <Cumle>[]) c.isaretler.join(' '): c};
    final satirlar = <Widget>[];
    for (final k in durum.kategoriler.sunum) {
      final cumleler = [
        for (final (i, d) in k.cumleler.indexed)
          if (bul[d.join(' ')] case final c? when uygun(c)) _satir(c, sira: i + 1),
      ];
      if (cumleler.isEmpty) continue;
      satirlar
        ..add(
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 16, 16, 4),
            child: Text(k.baslik, style: Theme.of(context).textTheme.titleMedium),
          ),
        )
        ..addAll(cumleler);
    }
    return satirlar;
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: durum,
    builder: (_, _) {
      final q = sadelestir(_ara.trim());
      bool uygun(Cumle c) => q.isEmpty || sadelestir(c.metin).contains(q);
      // Ayni cumle "BEN" ile de soylenebiliyorsa yalnizca kisa hali listelenir.
      final tek = <String, Cumle>{};
      for (final c in durum.motor?.cumleler ?? const <Cumle>[]) {
        tek.putIfAbsent(c.metin, () => c);
      }
      final konular = {for (final c in tek.values) c: durum.kategoriler.cumleninki(c)};
      final dolu = {for (final k in konular.values) ...k};
      final liste = [
        for (final MapEntry(key: c, value: k) in konular.entries)
          if (uygun(c) && (_kategori == null || k.contains(_kategori))) c,
      ];
      final sunum = _kategori == _sunum ? _konusmalar(uygun) : null;
      final adet = sunum == null ? liste.length : null;
      return Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
            child: SearchBar(
              hintText: '${tek.length} cümle içinde ara',
              leading: const Icon(Icons.search),
              onChanged: (s) => setState(() => _ara = s),
            ),
          ),
          KategoriSecici(
            adlar: [
              _sunum,
              for (final k in durum.kategoriler.liste)
                if (dolu.contains(k.ad)) k.ad,
            ],
            secili: _kategori,
            onSecim: (k) => setState(() => _kategori = k),
          ),
          Expanded(
            child: adet == 0 || (sunum != null && sunum.isEmpty)
                ? const Center(child: Text('Uygun cümle bulunamadı.'))
                : sunum != null
                ? ListView(children: sunum)
                : ListView.builder(itemCount: adet, itemBuilder: (_, k) => _satir(liste[k])),
          ),
        ],
      );
    },
  );
}
