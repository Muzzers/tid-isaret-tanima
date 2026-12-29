import 'package:flutter/material.dart';

import 'durum.dart';
import 'ortak.dart';

/// Teknik ayarlar ve olcumler: guven esigi, islemci secimi, FPS, oz-test.
class AyarlarEkrani extends StatefulWidget {
  const AyarlarEkrani({super.key});

  @override
  State<AyarlarEkrani> createState() => _AyarlarEkraniState();
}

class _AyarlarEkraniState extends State<AyarlarEkrani> {
  String _ozTest = '';
  bool _calisiyor = false;

  Future<void> _ozTestCalistir() async {
    setState(() {
      _calisiyor = true;
      _ozTest = 'Öz-test çalışıyor…';
    });
    final r = await kontrol.invokeMethod<Map>('selftest');
    if (!mounted) return;
    setState(() {
      _calisiyor = false;
      _ozTest = r == null
          ? 'Sonuç alınamadı.'
          : r['error'] != null
          ? '${r['error']}'
          : '${r['n']} örnek, doğruluk %${((r['accuracy'] as double) * 100).toStringAsFixed(1)}, '
                'Python ile aynı tahmin %${((r['agreePython'] as double) * 100).toStringAsFixed(1)}, '
                '${(r['msPerSample'] as double).toStringAsFixed(1)} ms/örnek';
    });
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final yuzde = '%${(durum.esik * 100).round()}';
    return Scaffold(
      appBar: AppBar(title: const Text('Ayarlar')),
      body: ListView(
        padding: const EdgeInsets.all(12),
        children: [
          Kart(
            baslik: 'Güven eşiği',
            ikon: Icons.tune,
            sag: Etiket(yuzde, tema.colorScheme.primary),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('Kelime modunda, bu değerin altındaki tahminler metne kendiliğinden eklenmez.'),
                Slider(
                  min: 0.3,
                  max: 0.9,
                  divisions: 12,
                  value: durum.esik,
                  label: yuzde,
                  onChanged: (v) => setState(() => durum.ayarla(() => durum.esik = v)),
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),
          Kart(
            baslik: 'Cümle kalıpları',
            ikon: Icons.short_text,
            child: SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Doğrulanmamış kalıpları da kullan'),
              subtitle: const Text('Örnek: ANNE EV VAR → "Annem evde." İşaret dilinde böyle söylendiği doğrulanmadı.'),
              value: durum.supheliler,
              onChanged: (v) => setState(() {
                durum.supheliler = v;
                durum.motoruKur();
              }),
            ),
          ),
          const SizedBox(height: 12),
          Kart(
            baslik: 'Hız',
            ikon: Icons.speed,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                SegmentedButton<int>(
                  segments: const [
                    ButtonSegment(value: 0, label: Text('CPU')),
                    ButtonSegment(value: 1, label: Text('El GPU')),
                    ButtonSegment(value: 2, label: Text('GPU')),
                  ],
                  selected: {durum.hizModu},
                  onSelectionChanged: (s) {
                    setState(() => durum.ayarla(() => durum.hizModu = s.first));
                    kontrol.invokeMethod('setMode', s.first);
                  },
                ),
                const SizedBox(height: 12),
                StreamBuilder<Map>(
                  stream: olayAkisi.where((m) => m['fps'] != null),
                  builder: (_, a) => _Olcumler(a.data ?? const {}),
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),
          Kart(
            baslik: 'Öz-test',
            ikon: Icons.fact_check_outlined,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(_ozTest.isEmpty ? 'Modeli telefondaki 200 kayıtlı örnekle dener.' : _ozTest),
                const SizedBox(height: 8),
                OutlinedButton(onPressed: _calisiyor ? null : _ozTestCalistir, child: const Text('Çalıştır')),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _Olcumler extends StatelessWidget {
  final Map m;

  const _Olcumler(this.m);

  @override
  Widget build(BuildContext context) {
    String f(String k, [int h = 0]) => (m[k] as num?)?.toStringAsFixed(h) ?? '-';
    final taraf = (m['sides'] as String?)?.isEmpty ?? true ? 'yok' : m['sides'];
    return Text(
      'FPS ${f('fps', 1)} · Çıkarım ${f('inferMs')} ms\n'
      'El ${f('handMs')} ms · Poz ${f('poseMs')} ms · Dönüşüm ${f('convMs')} ms\n'
      '${m['delegate'] ?? '-'} · ${m['w'] ?? '-'}x${m['h'] ?? '-'} · El: ${m['hands'] ?? '-'} ($taraf) · '
      'Gövde: ${m['pose'] == true ? 'var' : 'yok'}',
      style: Theme.of(context).textTheme.bodySmall,
    );
  }
}
