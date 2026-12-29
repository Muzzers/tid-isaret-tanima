import 'dart:async';

import 'package:flutter/material.dart';

import 'ayarlar_ekrani.dart';
import 'cozucu.dart';
import 'durum.dart';
import 'kalip.dart';
import 'kamera.dart';
import 'ortak.dart';

/// Canli tanima. Ustte kamera, altta sonuc. Iki mod var:
/// Kelime: her isaret bir kelime; yanlissa diger adaylardan birine dokunulur.
/// Cumle: isaretler tek kayitta art arda yapilir; cozucu isaretleri ayirip bilinen bir Turkce cumle kurar.
/// Kamera, MediaPipe ve model Kotlin'de calisir; buraya yalnizca ozet ve tahminler gelir (PLAN.md P-05).
class TanimaEkrani extends StatefulWidget {
  const TanimaEkrani({super.key});

  @override
  State<TanimaEkrani> createState() => _TanimaEkraniState();
}

class _TanimaEkraniState extends State<TanimaEkrani> {
  StreamSubscription<Map>? _abone;
  Map _istat = const {};
  bool _kayitta = false, _bekliyor = false;
  String _hata = '';
  Isaret? _isaret; // kelime modunda son taninan isaret
  Parca? _eklenen; // o isaret icin metne eklenen parca (aday secilince degistirilir)

  @override
  void initState() {
    super.initState();
    _abone = olayAkisi.listen((m) {
      if (!mounted) return;
      if (m['segment'] != null) {
        _sonuc(m['segment'] as Map);
      } else if (m['fps'] != null) {
        setState(() => _istat = m);
      }
    });
  }

  @override
  void dispose() {
    _abone?.cancel();
    super.dispose();
  }

  /// Birden cok isaret icerebilen kayit: olasi parcalar modele sorulur, en tutarli dizi secilir.
  Future<void> _akis(Map r) async {
    final y = (r['y'] as List).cast<double>(), t = (r['t'] as List).cast<double>();
    Future<List<List<double>>?> sor(AkisBolumu b) async {
      final p = await kontrol.invokeListMethod<List>('classifyRanges', {
        'stream': r['stream'],
        'ranges': [
          for (final x in b.parcalar) ...[x.bas, x.son],
        ],
      });
      return p?.map((x) => x.cast<double>()).toList();
    }

    var bulundu = true;
    if (durum.cumleModu) {
      bulundu = await durum.akisCoz(y, t, sor);
    } else {
      // Surekli kelime modu: bolumdeki isaretler sirayla; sonuncusu ekranda duzeltilebilir kalir.
      var b = AkisCozucu.bol(y, t);
      var p = b.parcalar.isEmpty ? null : await sor(b);
      if (p != null && AkisCozucu.atlanan(b, AkisCozucu.serbest(b, p)) >= AkisCozucu.enCokAtlanan) {
        final b2 = AkisCozucu.bol(y, t, ek: true);
        final p2 = b2.dilim > b.dilim ? await sor(b2) : null;
        if (p2 != null) (b, p) = (b2, p2);
      }
      if (p != null && mounted) {
        for (final q in AkisCozucu.serbest(b, p)) {
          _kelime(Isaret(p[q]));
        }
      }
    }
    if (!mounted) return;
    setState(
      () => _hata = bulundu || durum.surekli
          ? ''
          : 'İşaret bulunamadı. Ellerinizi göğüs hizasına kaldırarak yeniden deneyin.',
    );
  }

  Future<void> _sonuc(Map r) async {
    if (r['stream'] != null) return _akis(r);
    setState(() {
      _hata = '${r['error'] ?? ''}';
      if (_hata.isNotEmpty) return;
      final i = Isaret((r['probs'] as List).cast<double>());
      _kelime(i);
    });
  }

  /// Kelime modunda taninan isaret; esigi gecerse metne eklenir, gecmezse kullanici adaydan secer.
  void _kelime(Isaret i) {
    _isaret = i;
    _eklenen = null;
    final k = i.enIyi;
    if (i.p[k] >= durum.esik) _kelimeSec(k);
  }

  /// Bu isaret icin metne [k] yazilir; daha once baska bir aday eklendiyse onun yerine gecer.
  void _kelimeSec(int k) {
    _isaret!.secim = k;
    final e = _eklenen;
    if (e != null && durum.parcalar.contains(e)) {
      durum.ayarla(() => e.metin = durum.isaretler[k]);
    } else {
      _eklenen = durum.ekle(durum.isaretler[k]);
    }
  }

  Future<void> _kayit() async {
    if (!_kayitta) {
      setState(() {
        _kayitta = true;
        _hata = '';
        _isaret = null;
        _eklenen = null;
      });
      await kontrol.invokeMethod('record', true);
      return;
    }
    setState(() {
      _kayitta = false;
      _bekliyor = true;
    });
    try {
      final r = await kontrol.invokeMethod<Map>('record', false);
      if (r != null && mounted) await _sonuc(r);
    } catch (e) {
      if (mounted) setState(() => _hata = 'Kayıt işlenemedi, yeniden deneyin.');
    } finally {
      // Hata olsa da dugme "Tanınıyor…"da kilitli kalmasin.
      if (mounted) setState(() => _bekliyor = false);
    }
  }

  void _modSec(bool cumle) => setState(() {
    durum.ayarla(() => durum.cumleModu = cumle);
    kontrol.invokeMethod('setSentence', cumle);
    _hata = '';
  });

  void _surekli(bool s) => setState(() {
    durum.ayarla(() => durum.surekli = s);
    kontrol.invokeMethod('setContinuous', s);
    _hata = '';
  });

  void _kameraDegistir() => setState(() {
    durum.ayarla(() => durum.onKamera = !durum.onKamera);
    kontrol.invokeMethod('setLens', durum.onKamera);
  });

  Future<void> _ayarlar() async {
    // Ayarlar acikken surekli mod arkada isaret toplamasin.
    if (durum.surekli) kontrol.invokeMethod('setContinuous', false);
    await Navigator.of(context).push(MaterialPageRoute(builder: (_) => const AyarlarEkrani()));
    if (!mounted) return;
    if (durum.surekli) kontrol.invokeMethod('setContinuous', true);
    setState(() {});
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final renk = tema.colorScheme;
    final mesgul = _kayitta || _bekliyor;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Tanı'),
        actions: [
          IconButton(
            tooltip: durum.onKamera ? 'Arka kameraya geç' : 'Ön kameraya geç',
            icon: const Icon(Icons.cameraswitch_outlined),
            onPressed: mesgul ? null : _kameraDegistir,
          ),
          IconButton(
            tooltip: 'Ayarlar',
            icon: const Icon(Icons.settings_outlined),
            onPressed: mesgul ? null : _ayarlar,
          ),
        ],
      ),
      body: KameraIzni(
        child: Column(
          children: [
            Expanded(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(12, 4, 12, 0),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(20),
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      KameraGorunumu(surekli: durum.surekli, cumle: durum.cumleModu),
                      const IgnorePointer(child: DurusUyarisi()),
                      Positioned(
                        left: 10,
                        top: 10,
                        child: _Rozet(istat: _istat, kayitta: _kayitta),
                      ),
                    ],
                  ),
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(12, 10, 12, 0),
              child: Row(
                children: [
                  Expanded(
                    child: SegmentedButton<bool>(
                      showSelectedIcon: false,
                      segments: const [
                        ButtonSegment(value: false, label: Text('Kelime')),
                        ButtonSegment(value: true, label: Text('Cümle')),
                      ],
                      selected: {durum.cumleModu},
                      onSelectionChanged: mesgul ? null : (s) => _modSec(s.first),
                    ),
                  ),
                  const SizedBox(width: 10),
                  FilterChip(
                    label: const Text('Sürekli'),
                    tooltip: 'Düğmeye basmadan, elleri kaldırınca kendiliğinden tanır',
                    selected: durum.surekli,
                    onSelected: mesgul ? null : _surekli,
                  ),
                ],
              ),
            ),
            Expanded(
              child: ListenableBuilder(
                listenable: durum,
                builder: (_, _) => ListView(
                  padding: const EdgeInsets.all(12),
                  children: [
                    if (_hata.isNotEmpty)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 10),
                        child: Text(_hata, style: tema.textTheme.bodyLarge?.copyWith(color: renk.error)),
                      ),
                    durum.cumleModu ? _CumleKarti(ipucu: _ipucu) : _kelimeKarti(tema),
                    if (durum.parcalar.isNotEmpty) ...[const SizedBox(height: 10), const _MetinKarti()],
                  ],
                ),
              ),
            ),
            if (!durum.surekli)
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
                child: FilledButton.icon(
                  onPressed: _bekliyor ? null : _kayit,
                  icon: Icon(_kayitta ? Icons.stop_rounded : Icons.fiber_manual_record),
                  label: Text(
                    _bekliyor
                        ? 'Tanınıyor…'
                        : _kayitta
                        ? 'Bitir ve tanı'
                        : durum.cumleModu
                        ? 'Cümleyi kaydet'
                        : 'İşareti kaydet',
                  ),
                  style: FilledButton.styleFrom(
                    backgroundColor: _kayitta ? renk.error : null,
                    foregroundColor: _kayitta ? renk.onError : null,
                    minimumSize: const Size.fromHeight(54),
                    textStyle: tema.textTheme.titleMedium,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  String get _ipucu {
    if (_kayitta) {
      return '${durum.cumleModu ? 'İşaretleri art arda' : 'İşareti'} yapın, bitince "Bitir ve tanı"ya basın.';
    }
    if (durum.surekli) {
      return _istat['state'] == 'isaret'
          ? 'İşaret algılanıyor…'
          : durum.cumleModu
          ? 'İşaretleri art arda yapın, cümle bitince ellerinizi 2-3 saniye indirin.'
          : 'İşareti yapın, sonra ellerinizi kısa süre indirin.';
    }
    return durum.cumleModu
        ? 'Kaydı başlatıp işaretleri art arda yapın. Her işaretten sonra ellerinizi biraz indirmek sonucu iyileştirir.'
        : 'Kaydı başlatıp işareti yapın.';
  }

  Widget _kelimeKarti(ThemeData tema) {
    final i = _isaret;
    if (i == null || durum.isaretler.isEmpty) {
      return Kart(
        baslik: 'Sonuç',
        ikon: Icons.insights_outlined,
        child: Text(_ipucu, style: tema.textTheme.titleMedium),
      );
    }
    final secili = _eklenen != null && durum.parcalar.contains(_eklenen) ? i.secim : null;
    final ilk = i.ilk(3);
    if (secili != null && !ilk.contains(secili)) ilk.add(secili);
    return Kart(
      baslik: secili == null ? 'Emin değilim, doğrusuna dokunun' : 'Metne eklendi, yanlışsa doğrusuna dokunun',
      ikon: secili == null ? Icons.help_outline : Icons.check,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final (sira, no) in ilk.indexed)
            AdaySatiri(
              no: no,
              p: i.p[no],
              ilk: sira == 0,
              secili: no == secili,
              onTap: () => setState(() => _kelimeSec(no)),
            ),
          Align(
            alignment: Alignment.centerLeft,
            child: TextButton(
              onPressed: () async {
                final k = await adaySec(context, i, secili: secili);
                if (k != null && mounted && identical(i, _isaret)) setState(() => _kelimeSec(k));
              },
              child: const Text('Diğer adaylar'),
            ),
          ),
        ],
      ),
    );
  }
}

/// Biriken metin ve son parcayi geri alma.
class _MetinKarti extends StatelessWidget {
  const _MetinKarti();

  @override
  Widget build(BuildContext context) => Kart(
    baslik: 'Metin',
    ikon: Icons.subject,
    sag: TextButton.icon(
      onPressed: () => durum.sil(durum.parcalar.length - 1),
      icon: const Icon(Icons.undo, size: 18),
      label: const Text('Geri al'),
    ),
    child: Text(durum.metin, style: Theme.of(context).textTheme.titleLarge),
  );
}

/// Kurulmakta olan cumle: isaret kutucuklari ve kaliptan cikan Turkce cumle.
class _CumleKarti extends StatelessWidget {
  final String ipucu;

  const _CumleKarti({required this.ipucu});

  Future<void> _duzelt(BuildContext context, Isaret i, int gorunen) async {
    final k = await adaySec(context, i, secili: gorunen, kaldirilabilir: true);
    if (k == null) return;
    durum.ayarla(() {
      k < 0 ? durum.dizi.remove(i) : i.secim = k;
      durum.oneriler = const [];
    });
  }

  void _degistir(void Function() f) => durum.ayarla(() {
    f();
    durum.oneriler = const [];
  });

  void _ekle(List<String> parcalar) {
    _degistir(durum.dizi.clear);
    parcalar.forEach(durum.ekle);
  }

  @override
  Widget build(BuildContext context) {
    final tema = Theme.of(context);
    final renk = tema.colorScheme;
    final dizi = durum.dizi, motor = durum.motor;
    if (dizi.isEmpty || motor == null) {
      return Kart(
        baslik: 'Cümle',
        ikon: Icons.short_text,
        child: Text(ipucu, style: tema.textTheme.titleMedium),
      );
    }
    final cozum = motor.coz(dizi);
    final cumle = cozum.cumle;
    final oneriler = {
      for (final (m, d) in durum.oneriler) m: d,
      for (final o in cozum.oneriler) o.metin: [for (final (i, x) in dizi.indexed) Isaret(x.p, secim: o.isaretler[i])],
    }.entries.map((e) => (e.key, e.value)).take(3).toList();
    final gorunen = [for (final (i, x) in dizi.indexed) cumle?.isaretler[i] ?? x.enIyi];
    return Kart(
      baslik: 'Cümle',
      ikon: Icons.short_text,
      sag: TextButton.icon(
        onPressed: () => _degistir(dizi.removeLast),
        icon: const Icon(Icons.undo, size: 18),
        label: const Text('Geri al'),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            spacing: 8,
            children: [
              for (final (i, x) in dizi.indexed)
                ActionChip(
                  label: Text(durum.isaretler[gorunen[i]]),
                  avatar: Icon(cumle != null || x.secim != null ? Icons.check : Icons.help_outline, size: 18),
                  tooltip: 'Değiştir ya da kaldır',
                  onPressed: () => _duzelt(context, x, gorunen[i]),
                ),
            ],
          ),
          const SizedBox(height: 8),
          if (cumle != null) ...[
            Text(cumle.metin, style: tema.textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w600)),
            if (cozum.devamEdebilir)
              Text(
                'Bitmediyse sıradaki işareti yapın.',
                style: tema.textTheme.bodySmall?.copyWith(color: renk.onSurfaceVariant),
              ),
            const SizedBox(height: 8),
            FilledButton.tonalIcon(
              onPressed: () => _ekle([cumle.metin]),
              icon: const Icon(Icons.add),
              label: const Text('Cümleyi metne ekle'),
            ),
          ] else ...[
            Text(
              cozum.devamEdebilir
                  ? 'Cümle henüz tamamlanmadı, sıradaki işareti yapın.'
                  : 'Bu işaretler bilinen bir cümleye uymuyor. Yanlış kelimeye dokunup düzeltebilirsiniz.',
              style: tema.textTheme.bodyLarge,
            ),
            if (oneriler.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text('Bunu mu demek istediniz?', style: tema.textTheme.labelLarge),
              Wrap(
                spacing: 8,
                children: [
                  for (final (metin, yeni) in oneriler)
                    ActionChip(
                      label: Text(metin),
                      onPressed: () => durum.ayarla(() {
                        durum.dizi
                          ..clear()
                          ..addAll(yeni);
                        durum.oneriler = const [];
                      }),
                    ),
                ],
              ),
            ],
            Wrap(
              children: [
                TextButton(
                  onPressed: () => _ekle([for (final k in gorunen) durum.isaretler[k]]),
                  child: const Text('Kelime kelime ekle'),
                ),
                TextButton(onPressed: () => _degistir(dizi.clear), child: const Text('Temizle')),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

/// Kamera ustundeki kucuk durum rozeti (el sayisi ya da kayittaki kare sayisi).
class _Rozet extends StatelessWidget {
  final Map istat;
  final bool kayitta;

  const _Rozet({required this.istat, required this.kayitta});

  @override
  Widget build(BuildContext context) {
    final el = istat['hands'] ?? 0;
    final metin = kayitta
        ? 'Kaydediliyor · ${istat['recFrames'] ?? 0} kare'
        : (el == 0 ? 'El görünmüyor' : '$el el görünüyor');
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: (kayitta ? Colors.red : Colors.black).withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(kayitta ? Icons.fiber_manual_record : Icons.back_hand_outlined, size: 14, color: Colors.white),
          const SizedBox(width: 6),
          Text(metin, style: const TextStyle(color: Colors.white)),
        ],
      ),
    );
  }
}
