import 'package:flutter/material.dart';

import 'durum.dart';
import 'hareket.dart';
import 'isaretler_ekrani.dart';
import 'iskelet.dart';
import 'kalip.dart';

/// Bir cumlenin nasil yapildigi: isaretler tek hareket halinde art arda oynar, yapilan isaret vurgulanir.
class CumleDetayi extends StatefulWidget {
  final Cumle cumle;

  const CumleDetayi({super.key, required this.cumle});

  @override
  State<CumleDetayi> createState() => _CumleDetayiState();
}

class _CumleDetayiState extends State<CumleDetayi> {
  final _aktif = ValueNotifier(0);
  late final CumleHareketi? _hareket = Referans.hazir ? CumleHareketi.kur(widget.cumle.isaretler) : null;
  bool _ayna = true;
  bool _yavas = false;

  @override
  void dispose() {
    _aktif.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final isaretler = widget.cumle.isaretler;
    return Scaffold(
      appBar: AppBar(title: Text(widget.cumle.metin)),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          ValueListenableBuilder(
            valueListenable: _aktif,
            builder: (_, aktif, _) => Wrap(
              alignment: WrapAlignment.center,
              spacing: 8,
              children: [
                for (final (i, no) in isaretler.indexed)
                  ChoiceChip(
                    label: Text('${i + 1}. ${durum.isaretler[no]}'),
                    selected: i == aktif,
                    showCheckmark: false,
                    onSelected: (_) =>
                        Navigator.of(context).push(MaterialPageRoute(builder: (_) => IsaretDetayi(sinif: no))),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 8),
          Center(
            child: ConstrainedBox(
              constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).height * 0.6),
              child: Card(
                clipBehavior: Clip.antiAlias,
                child: AspectRatio(
                  aspectRatio: 1,
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: _hareket == null
                        ? const Center(child: Text('Örnek hareketler yüklenemedi.'))
                        : CumleAnimasyonu(
                            hareket: _hareket,
                            aktif: _aktif,
                            cevir: !_ayna,
                            hiz: _yavas ? 0.5 : 1.0,
                          ),
                  ),
                ),
              ),
            ),
          ),
          const SizedBox(height: 8),
          SwitchListTile(
            title: const Text('Ayna görüntüsü'),
            subtitle: const Text('Açıkken hareketi aynaya bakar gibi görürsünüz; taklit etmesi daha kolaydır.'),
            value: _ayna,
            onChanged: (v) => setState(() => _ayna = v),
          ),
          SwitchListTile(title: const Text('Yavaş oynat'), value: _yavas, onChanged: (v) => setState(() => _yavas = v)),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: Text(
              'Bir işarete dokununca yalnızca o işaret oynar. Bu hareket, AUTSL veri setindeki tek kelimelik kayıtların '
              'bilgisayarda birleştirilmesiyle oluşturuldu; gerçek bir cümle kaydı değildir. Yüz ifadesi gösterilmez.',
              style: tema.textTheme.bodySmall,
            ),
          ),
        ],
      ),
    );
  }
}
