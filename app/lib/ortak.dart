import 'package:flutter/material.dart';

import 'durum.dart';
import 'kalip.dart';

/// Basligi ve ikonu olan yuvarlak kenarli bilgi karti.
class Kart extends StatelessWidget {
  final String baslik;
  final IconData ikon;
  final Widget? sag;
  final Widget child;

  const Kart({super.key, required this.baslik, required this.ikon, required this.child, this.sag});

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    return Material(
      color: tema.colorScheme.surfaceContainer,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: BorderSide(color: tema.colorScheme.outlineVariant.withValues(alpha: 0.5)),
      ),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(ikon, size: 18, color: tema.colorScheme.primary),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    baslik,
                    style: tema.textTheme.labelLarge?.copyWith(color: tema.colorScheme.onSurfaceVariant),
                  ),
                ),
                ?sag,
              ],
            ),
            const SizedBox(height: 8),
            child,
          ],
        ),
      ),
    );
  }
}

class Etiket extends StatelessWidget {
  final String metin;
  final Color renk;

  const Etiket(this.metin, this.renk, {super.key});

  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
    decoration: BoxDecoration(color: renk.withValues(alpha: 0.15), borderRadius: BorderRadius.circular(20)),
    child: Text(
      metin,
      style: TextStyle(color: renk, fontWeight: FontWeight.w600, fontSize: 12),
    ),
  );
}

/// Dokunulabilir aday: kelime, olasilik cubugu, yuzde; secili olanda onay isareti.
class AdaySatiri extends StatelessWidget {
  final int no;
  final double p;
  final bool ilk, secili;
  final VoidCallback onTap;

  const AdaySatiri({
    super.key,
    required this.no,
    required this.p,
    required this.ilk,
    required this.secili,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final renk = tema.colorScheme;
    return Semantics(
      button: true,
      selected: secili,
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 48),
          child: Row(
            children: [
              Icon(
                secili ? Icons.check_circle : Icons.add_circle_outline,
                size: 22,
                color: secili ? renk.primary : renk.outline,
              ),
              const SizedBox(width: 10),
              Expanded(
                flex: 5,
                child: Text(
                  durum.isaretler[no],
                  overflow: TextOverflow.ellipsis,
                  style: ilk
                      ? tema.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w600)
                      : tema.textTheme.titleMedium,
                ),
              ),
              Expanded(
                flex: 4,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    value: p.clamp(0, 1),
                    minHeight: 6,
                    color: p >= durum.esik ? Colors.green : (ilk ? Colors.amber.shade700 : renk.outline),
                    backgroundColor: renk.surfaceContainerHighest,
                  ),
                ),
              ),
              SizedBox(width: 50, child: Text('%${(p * 100).toStringAsFixed(0)}', textAlign: TextAlign.right)),
            ],
          ),
        ),
      ),
    );
  }
}

/// Bir isaretin ilk 5 adayini alttan acilan listede gosterir. Secilen kelimenin numarasini,
/// "kaldir" secilirse -1, vazgecilirse null dondurur.
Future<int?> adaySec(BuildContext context, Isaret isaret, {int? secili, bool kaldirilabilir = false}) {
  final liste = isaret.ilk(5);
  if (secili != null && !liste.contains(secili)) liste.add(secili);
  return showModalBottomSheet<int>(
    context: context,
    showDragHandle: true,
    isScrollControlled: true,
    builder: (c) => SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text('Hangi işareti yaptınız?', style: Theme.of(c).textTheme.titleMedium),
            const SizedBox(height: 8),
            for (final (i, no) in liste.indexed)
              AdaySatiri(
                no: no,
                p: isaret.p[no],
                ilk: i == 0,
                secili: no == secili,
                onTap: () => Navigator.of(c).pop(no),
              ),
            if (kaldirilabilir)
              TextButton.icon(
                onPressed: () => Navigator.of(c).pop(-1),
                icon: const Icon(Icons.delete_outline),
                label: const Text('Bu işareti kaldır'),
              ),
          ],
        ),
      ),
    ),
  );
}
