import 'dart:async';
import 'dart:math';

import 'package:flutter/material.dart';

import 'durum.dart';
import 'iskelet.dart';
import 'kamera.dart';

/// Gonullu testi (tez onerisi Tablo 2: gercek ortam dogrulugu, 30 isaret, hedef >= %75).
///
/// Katilimciya sirayla isaret gosterilir, katilimci isareti kameraya yapar, tahmin kaydedilir.
/// Her deneme yalnizca nokta koordinatlari ve tahminle birlikte JSON olarak telefona yazilir
/// (goruntu saklanmaz); bilgisayarda ml/live_analysis.py ile incelenir.
class GonulluTesti extends StatefulWidget {
  const GonulluTesti({super.key});

  @override
  State<GonulluTesti> createState() => _GonulluTestiState();
}

class _Deneme {
  final int hedef;
  final List<Tahmin> tahmin;
  _Deneme(this.hedef, this.tahmin);
  bool get dogru => tahmin.isNotEmpty && tahmin.first.id == hedef;
  bool get ilk3 => tahmin.any((t) => t.id == hedef);
}

class _GonulluTestiState extends State<GonulluTesti> {
  final _kod = TextEditingController(text: 'K01');
  int _adet = 30;
  List<int> _sira = const [];
  int _i = -1; // -1: giris ekrani, _sira.length: sonuc ekrani
  final List<_Deneme> _denemeler = [];
  bool _kayitta = false;
  bool _bekliyor = false;
  int _sayac = 0; // geri sayimda kalan saniye; 0: sayim yok
  Timer? _zamanlayici;
  StreamSubscription<Map>? _abone;
  List<Tahmin>? _son;
  List<Tahmin>? _ilk; // bu isaretteki ilk deneme: olcume yalnizca bu girer
  int _deneme = 0;
  String? _hata;
  String _oturum = '';

  @override
  void initState() {
    super.initState();
    // Isaret bitince (OtoBitis.kt) ya da sure dolunca kayit dugmeye basilmadan kapanir
    _abone = olayAkisi.where((m) => m['autoStop'] == true).listen((_) {
      if (mounted && _kayitta) _bitir();
    });
  }

  @override
  void dispose() {
    _zamanlayici?.cancel();
    _abone?.cancel();
    _kod.dispose();
    super.dispose();
  }

  void _basla() {
    final r = Random();
    _sira = (List.generate(durum.isaretler.length, (i) => i)..shuffle(r)).take(_adet).toList();
    _denemeler.clear();
    _oturum = DateTime.now().millisecondsSinceEpoch.toString();
    setState(() {
      _i = 0;
      _son = null;
      _ilk = null;
      _deneme = 0;
    });
  }

  /// Tek dugme: geri sayimi baslatir, sayim surerken iptal eder, kayit surerken bitirir.
  void _dugme() {
    if (_kayitta) {
      _bitir();
    } else if (_sayac > 0) {
      _zamanlayici?.cancel();
      setState(() => _sayac = 0);
    } else {
      setState(() {
        _sayac = 3;
        _son = null;
        _hata = null;
      });
      _zamanlayici = Timer.periodic(const Duration(seconds: 1), (z) {
        if (_sayac > 1) {
          setState(() => _sayac--);
          return;
        }
        z.cancel();
        setState(() {
          _sayac = 0;
          _kayitta = true;
        });
        kontrol.invokeMethod('recordAuto');
      });
    }
  }

  Future<void> _bitir() async {
    setState(() {
      _kayitta = false;
      _bekliyor = true;
    });
    Map? r;
    try {
      r = await kontrol.invokeMethod<Map>('record', false);
    } catch (e) {
      r = {'error': 'Kayıt işlenemedi, yeniden deneyin.'}; // dugme kilitli kalmasin
    }
    if (!mounted) return;
    setState(() {
      _bekliyor = false;
      final top = r?['top'] as List?;
      if (top == null) {
        _hata = '${r?['error'] ?? 'Kayıt alınamadı'}';
      } else {
        _son = top.map((e) => Tahmin(e as Map)).toList();
        _ilk ??= _son;
        _deneme++;
      }
    });
    // Kayit "Bitir"de hemen yazilir; ekrandan cikilsa da kaybolmaz. Her deneme ayri dosyaya gider.
    if (_son == null) return;
    final yol = await _kaydet(_sira[_i], _son!);
    if (yol == null && mounted) setState(() => _hata = 'Kayıt dosyaya yazılamadı; telefonda boş yer olduğundan emin olun.');
  }

  /// Yazilan dosyanin yolu; yazilamadiysa null.
  Future<String?> _kaydet(int hedef, List<Tahmin> t) => kontrol.invokeMethod<String>('saveLast', {
        'katilimci': _kod.text.trim(),
        'oturum': _oturum,
        'sira': _i + 1,
        'deneme': _deneme,
        'hedef_id': hedef,
        'hedef_ad': durum.isaretler[hedef],
        'tahmin': [for (final x in t) {'id': x.id, 'ad': x.ad, 'p': x.p}],
        'esik': durum.esik,
        'zaman': DateTime.now().toIso8601String(),
      });

  Future<void> _sonraki() async {
    final hedef = _sira[_i];
    _denemeler.add(_Deneme(hedef, _ilk!));
    setState(() {
      _i++;
      _son = null;
      _ilk = null;
      _deneme = 0;
      _hata = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    final govde = _i < 0
        ? _giris(context)
        : _i >= _sira.length
            ? _ozet(context)
            : _test(context);
    return Scaffold(appBar: AppBar(title: const Text('Gönüllü testi')), body: govde);
  }

  Widget _giris(BuildContext context) {
    final tema = Theme.of(context);
    return ListView(padding: const EdgeInsets.all(20), children: [
      Text('Nasıl yapılır?', style: tema.textTheme.titleLarge),
      const SizedBox(height: 8),
      const Text('1. Telefonu sabit bir yere koyun; baş, omuzlar ve eller görüntüde olsun.\n'
          '2. Ekranda bir kelime ve örnek hareketi çıkar. Hareketi birkaç kez izleyin.\n'
          '3. "Kaydet"e basıp geri çekilin, kollarınızı indirin. 3 saniye sonra "Şimdi" yazınca işareti bir kez yapın.\n'
          '   Ellerinizi indirince kayıt kendiliğinden biter.\n'
          '4. Sonucu görün ve sonraki kelimeye geçin.\n\n'
          'Görüntü kaydedilmez; yalnızca el ve gövde noktaları ile tahmin telefona yazılır.'),
      const SizedBox(height: 20),
      TextField(
        controller: _kod,
        decoration: const InputDecoration(labelText: 'Katılımcı kodu (ad yazmayın)', border: OutlineInputBorder()),
      ),
      const SizedBox(height: 16),
      Text('İşaret sayısı', style: tema.textTheme.titleSmall),
      const SizedBox(height: 8),
      SegmentedButton<int>(
        segments: const [
          ButtonSegment(value: 10, label: Text('10')),
          ButtonSegment(value: 20, label: Text('20')),
          ButtonSegment(value: 30, label: Text('30')),
        ],
        selected: {_adet},
        onSelectionChanged: (s) => setState(() => _adet = s.first),
      ),
      const SizedBox(height: 24),
      FilledButton.icon(
        onPressed: durum.isaretler.isEmpty ? null : _basla,
        icon: const Icon(Icons.play_arrow),
        label: const Text('Teste başla'),
        style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52)),
      ),
    ]);
  }

  Widget _test(BuildContext context) {
    final tema = Theme.of(context);
    final hedef = _sira[_i];
    final son = _son;
    return KameraIzni(
      child: Column(children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
          child: Row(children: [
            SizedBox(
              width: 110,
              height: 110,
              child: Card(child: IskeletAnimasyonu(sinif: hedef)),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('${_i + 1} / ${_sira.length}', style: tema.textTheme.labelLarge),
                Text(durum.isaretler[hedef], style: tema.textTheme.headlineMedium),
                LinearProgressIndicator(value: _i / _sira.length),
              ]),
            ),
          ]),
        ),
        Expanded(
          child: Stack(
            fit: StackFit.expand,
            children: [
              const KameraGorunumu(),
              const IgnorePointer(child: DurusUyarisi()),
              if (_sayac > 0 || _kayitta)
                IgnorePointer(
                  child: Align(
                    alignment: _kayitta ? Alignment.topCenter : Alignment.center,
                    child: Container(
                      margin: const EdgeInsets.all(12),
                      padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 8),
                      decoration: BoxDecoration(
                        color: _kayitta ? tema.colorScheme.error : Colors.black54,
                        borderRadius: BorderRadius.circular(24),
                      ),
                      child: Text(
                        _kayitta ? 'Şimdi' : '$_sayac',
                        style: TextStyle(
                          fontSize: _kayitta ? 40 : 120,
                          fontWeight: FontWeight.bold,
                          color: _kayitta ? tema.colorScheme.onError : Colors.white,
                        ),
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ),
        Padding(
          padding: const EdgeInsets.all(16),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            if (_hata != null) Text(_hata!, style: TextStyle(color: tema.colorScheme.error)),
            if (son != null) ...[
              Text(
                son.first.id == hedef ? 'Doğru: ${son.first.ad} ${son.first.yuzde}' : 'Tahmin: ${son.first.ad} ${son.first.yuzde}',
                style: tema.textTheme.titleLarge?.copyWith(
                    color: son.first.id == hedef ? Colors.green.shade700 : tema.colorScheme.error),
              ),
              Text('Diğer adaylar: ${son.skip(1).map((t) => '${t.ad} ${t.yuzde}').join(', ')}'),
              if (_deneme > 1) const Text('Tekrar denemeler alıştırma sayılır; sonuca ilk deneme girer.'),
              const SizedBox(height: 8),
            ],
            Row(children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: _bekliyor ? null : _dugme,
                  icon: Icon(_kayitta
                      ? Icons.stop_rounded
                      : _sayac > 0
                          ? Icons.close
                          : Icons.fiber_manual_record),
                  label: Text(_kayitta ? 'Bitir' : _sayac > 0 ? 'İptal' : (son == null ? 'Kaydet' : 'Yeniden kaydet')),
                  style: FilledButton.styleFrom(
                    backgroundColor: _kayitta ? tema.colorScheme.error : null,
                    minimumSize: const Size.fromHeight(52),
                  ),
                ),
              ),
              if (son != null && !_kayitta) ...[
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.tonalIcon(
                    onPressed: _sonraki,
                    icon: const Icon(Icons.arrow_forward),
                    label: const Text('Sonraki'),
                    style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52)),
                  ),
                ),
              ],
            ]),
          ]),
        ),
      ]),
    );
  }

  Widget _ozet(BuildContext context) {
    final tema = Theme.of(context);
    final n = _denemeler.length;
    final dogru = _denemeler.where((d) => d.dogru).length;
    final ilk3 = _denemeler.where((d) => d.ilk3).length;
    final kabul = _denemeler.where((d) => d.tahmin.first.p >= durum.esik).toList();
    final kabulDogru = kabul.where((d) => d.dogru).length;
    String yuzde(int a, int b) => b == 0 ? '-' : '%${(a * 100 / b).toStringAsFixed(1)}';
    return ListView(padding: const EdgeInsets.all(20), children: [
      Text('Katılımcı ${_kod.text}', style: tema.textTheme.titleLarge),
      const SizedBox(height: 12),
      Card(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('Doğruluk (ilk tahmin): ${yuzde(dogru, n)}  ($dogru / $n)', style: tema.textTheme.titleMedium),
            Text('İlk 3 tahmin içinde: ${yuzde(ilk3, n)}'),
            Text('Eşiği geçenler: ${kabul.length} / $n, bunlarda doğruluk ${yuzde(kabulDogru, kabul.length)}'),
            const SizedBox(height: 4),
            Text('Hedef (tez önerisi): ≥ %75', style: tema.textTheme.bodySmall),
          ]),
        ),
      ),
      const SizedBox(height: 12),
      for (final d in _denemeler)
        ListTile(
          dense: true,
          leading: Icon(d.dogru ? Icons.check_circle : Icons.cancel,
              color: d.dogru ? Colors.green : tema.colorScheme.error),
          title: Text(durum.isaretler[d.hedef]),
          subtitle: Text(d.tahmin.map((t) => '${t.ad} ${t.yuzde}').join(' · ')),
        ),
      const SizedBox(height: 12),
      Text('Kayıtlar telefonda: Android/data/tr.edu.erciyes.tid_app.deneme/files/gonullu_testi',
          style: tema.textTheme.bodySmall),
      const SizedBox(height: 12),
      FilledButton(onPressed: () => setState(() => _i = -1), child: const Text('Yeni katılımcı')),
    ]);
  }
}
