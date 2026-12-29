import 'package:flutter/material.dart';

import 'durum.dart';

/// Kotlin'deki kamera gorunumu (CameraX onizleme + nokta kaplamasi). Gorunum her olusturuldugunda
/// Kotlin tarafi varsayilana doner; bu yuzden kayitli ayarlar burada yeniden gonderilir.
class KameraGorunumu extends StatelessWidget {
  final bool surekli, cumle;

  const KameraGorunumu({super.key, this.surekli = false, this.cumle = false});

  @override
  Widget build(BuildContext context) => AndroidView(
    viewType: 'tid/camera_view',
    onPlatformViewCreated: (_) {
      kontrol.invokeMethod('setLens', durum.onKamera);
      kontrol.invokeMethod('setMode', durum.hizModu);
      kontrol.invokeMethod('setSentence', cumle);
      kontrol.invokeMethod('setContinuous', surekli);
    },
  );
}

/// Kisi isaret icin uygun yerde degilse kameranin altinda ne yapmasi gerektigini yazar (Durus.kt).
class DurusUyarisi extends StatelessWidget {
  const DurusUyarisi({super.key});

  static const _metin = {
    'govde_yok': 'Kamerada görünmüyorsunuz. Başınız ve omuzlarınız görünsün.',
    'yakin': 'Biraz geri çekilin ve ortalayın; elleriniz için boşluk kalsın.',
    'uzak': 'Biraz yaklaşın.',
  };

  @override
  Widget build(BuildContext context) => StreamBuilder<Map>(
    stream: _duruslar,
    builder: (_, a) {
      final metin = _metin[a.data?['durus']];
      if (metin == null) return const SizedBox.shrink();
      return Align(
        alignment: Alignment.bottomCenter,
        child: Container(
          margin: const EdgeInsets.all(12),
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
          decoration: BoxDecoration(color: Colors.amber.shade700, borderRadius: BorderRadius.circular(16)),
          child: Text(
            metin,
            textAlign: TextAlign.center,
            style: const TextStyle(color: Colors.black, fontWeight: FontWeight.w600),
          ),
        ),
      );
    },
  );
}

final _duruslar = olayAkisi.where((m) => m['durus'] != null);

/// Kamera izni alinana kadar bekler; izin yoksa aciklama gosterir.
class KameraIzni extends StatefulWidget {
  final Widget child;

  const KameraIzni({super.key, required this.child});

  @override
  State<KameraIzni> createState() => _KameraIzniState();
}

class _KameraIzniState extends State<KameraIzni> {
  static bool? _izin;

  @override
  void initState() {
    super.initState();
    if (_izin != true) _iste();
  }

  Future<void> _iste() async {
    final ok = await kontrol.invokeMethod<bool>('ensureCamera') ?? false;
    if (mounted) setState(() => _izin = ok);
  }

  @override
  Widget build(BuildContext context) => switch (_izin) {
    null => const Center(child: CircularProgressIndicator()),
    false => Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(Icons.no_photography_outlined, size: 48),
          const SizedBox(height: 12),
          const Text('İşaretleri tanımak için kamera izni gerekli.'),
          const SizedBox(height: 12),
          FilledButton(onPressed: _iste, child: const Text('İzin ver')),
          const SizedBox(height: 8),
          const Text('İzin penceresi açılmıyorsa telefonun ayarlarından kamera iznini açın.', textAlign: TextAlign.center),
        ],
      ),
    ),
    true => widget.child,
  };
}
