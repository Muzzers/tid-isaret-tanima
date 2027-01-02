package tr.edu.erciyes.tid_app

import android.content.Context
import android.hardware.display.DisplayManager
import android.os.Handler
import android.os.Looper
import android.view.Display
import android.view.View
import android.widget.FrameLayout
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors

class CameraViewFactory(
    private val owner: LifecycleOwner,
    private val events: () -> EventChannel.EventSink?,
    private val onCreated: (CameraPlatformView) -> Unit,
    private val onDisposed: (CameraPlatformView) -> Unit,
) : PlatformViewFactory(StandardMessageCodec.INSTANCE) {
    override fun create(context: Context, viewId: Int, args: Any?): PlatformView =
        CameraPlatformView(context, owner, events, onDisposed).also { onCreated(it) }
}

/** CameraX onizleme + MediaPipe cikarimi + nokta kaplamasi. Kare akisi Dart'a gitmez, yalnizca ozet (FPS, el sayisi) gider. */
class CameraPlatformView(
    private val context: Context,
    private val owner: LifecycleOwner,
    private val events: () -> EventChannel.EventSink?,
    private val onDisposed: (CameraPlatformView) -> Unit,
) : PlatformView {
    private val root = FrameLayout(context)
    private val preview = PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE }
    private val overlay = LandmarkOverlay(context)
    private val executor = Executors.newSingleThreadExecutor()
    @Volatile private var wantMode = 1
    private val recLock = Any()
    @Volatile private var recording = false
    private val rec = ArrayList<SignClassifier.Sample>()
    private var lastRec: List<SignClassifier.Sample> = emptyList()  // gonullu testinde dosyaya yazilir
    private var classifier: SignClassifier? = null
    private val classifyExec = Executors.newSingleThreadExecutor()
    @Volatile private var continuous = false
    private val tracker = SegmentTracker { frames -> classifySegment(frames) }
    private var pipeline: LandmarkPipeline? = null
    private var provider: ProcessCameraProvider? = null
    private var front = false
    private var kapandi = false  // ana is parcacigindan okunur ve yazilir
    private var prev: Preview? = null
    private var analysis: ImageAnalysis? = null
    private val ekranlar = context.getSystemService(Context.DISPLAY_SERVICE) as DisplayManager
    /** Cihaz cevrilince ekran yeniden acilmiyor (manifest configChanges); kameraya yeni yon bildirilmezse modele yan ya da ters goruntu gider. */
    private val yonDinleyici = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(id: Int) {}
        override fun onDisplayRemoved(id: Int) {}
        override fun onDisplayChanged(id: Int) { if (id == Display.DEFAULT_DISPLAY) yonuBildir() }
    }
    private var lastReport = System.nanoTime()
    private var frames = 0
    private var inferSum = 0L
    private var convSum = 0L
    private var handSum = 0L
    private var poseSum = 0L
    private var poseRuns = 0

    init {
        ekranlar.registerDisplayListener(yonDinleyici, Handler(Looper.getMainLooper()))
        root.addView(preview, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            // Kamera hazir olmadan ekrandan cikildiysa baglanmaz; yoksa kapanmis ekran kamerayi acik tutar
            if (kapandi) return@addListener
            provider = future.get()
            prev = Preview.Builder().build().also { it.setSurfaceProvider(preview.surfaceProvider) }
            analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis!!.setAnalyzer(executor) { img ->
                try {
                    var pl = pipeline
                    if (pl == null || pl.mode != wantMode) {
                        pl?.close()
                        pl = LandmarkPipeline(context, wantMode).also { pipeline = it }
                    }
                    val f = try {
                        pl.process(img)
                    } catch (e: Exception) {
                        // GPU bazi cihazlarda (or. emulator) kare islenirken hata veriyor: CPU'ya dus
                        android.util.Log.w("TIDPIPE", "kare islenemedi (mod ${pl.mode}): ${e.message}")
                        if (pl.mode != 0) wantMode = 0
                        return@setAnalyzer
                    }
                    val now = System.nanoTime()
                    val sample = SignClassifier.Sample(f.hands.toTypedArray(), f.pose, f.width, f.height, now)
                    if (recording) {
                        synchronized(recLock) { rec.add(sample) }
                        otoBitis?.let { if (it.bitti(sample, now)) { otoBitis = null; otoBildir() } }
                    }
                    if (continuous) tracker.add(sample, now)
                    overlay.update(f.hands, f.pose, f.width, f.height)
                    report(f)
                } finally {
                    img.close()
                }
            }
            bind()
        }, ContextCompat.getMainExecutor(context))
    }

    /** Arka/on kamera degistir. Analiz goruntusu aynalanmaz (AUTSL videolari gibi); yalnizca kaplama onizlemeyle hizalanir. */
    fun setFront(f: Boolean) {
        front = f
        ContextCompat.getMainExecutor(context).execute { bind() }
    }

    fun setMode(m: Int) { wantMode = m }

    /** Cumle modu ve surekli mod: kayit siniflandirilmaz, el yuksekligi Dart'a gider; parcalar [classifyRanges] ile sorulur. */
    @Volatile private var sentence = false
    fun setSentence(c: Boolean) { tracker.reset(); tracker.sentence = c; sentence = c }

    private val streams = LinkedHashMap<Int, List<SignClassifier.Sample>>()  // yalnizca classifyExec'te
    private var streamNo = 0

    private fun openStream(frames: List<SignClassifier.Sample>): Map<String, Any> {
        val c = classifier ?: SignClassifier(context).also { classifier = it }
        val id = ++streamNo
        streams[id] = frames
        while (streams.size > 3) streams.remove(streams.keys.first())
        val t0 = frames[0].ns
        return mapOf("stream" to id, "y" to c.wristHeights(frames), "t" to DoubleArray(frames.size) { (frames[it].ns - t0) / 1e9 })
    }

    /** [ranges] = [bas0, son0, bas1, son1 ...]; her aralik icin 226 olasilik. */
    fun classifyRanges(id: Int, ranges: List<Int>, result: MethodChannel.Result) {
        classifyExec.execute {
            val reply: List<DoubleArray>? = try {
                val frames = streams[id]
                val c = classifier
                if (frames == null || c == null) null else {
                    val t0 = System.nanoTime()
                    val r = ranges.chunked(2).map { (a, b) ->
                        val p = c.probabilities(kirp(frames.subList(a, b)))
                        DoubleArray(p.size) { p[it].toDouble() }
                    }
                    val oz = r.joinToString(" | ") { p -> val i = p.indices.maxByOrNull { p[it] }!!; "${c.nameOf(i)} %${(p[i] * 100).toInt()}" }
                    android.util.Log.i("TIDAKIS", "$oz :: ${frames.size} kare, ${r.size} parca, ${(System.nanoTime() - t0) / 1_000_000} ms")
                    r
                }
            } catch (e: Exception) { android.util.Log.w("TIDAKIS", "hata: $e"); null }
            ContextCompat.getMainExecutor(context).execute { result.success(reply) }
        }
    }

    fun setContinuous(c: Boolean) { tracker.reset(); continuous = c }

    /**
     * AUTSL kliplerinde el ilk kareden son kareye kadar gorunuyor; canli kayitta bastaki/sondaki elsiz
     * kareler modelin gormedigi bir girdi. Kayit elin ilk ve son gorundugu kareye (+-1) kirpilir
     * (ml/features.py el_gorunen_kisim gibi). 8 kareden kisa kalirsa kirpilmaz.
     */
    private fun kirp(frames: List<SignClassifier.Sample>): List<SignClassifier.Sample> {
        val elVar = frames.indices.filter { i -> frames[i].hands.any { it != null } }
        if (elVar.isEmpty()) return frames
        val k = frames.subList(maxOf(elVar.first() - 1, 0), minOf(elVar.last() + 2, frames.size))
        return if (k.size >= 8) k else frames
    }

    /** Surekli modda bir bolum kapaninca Dart'a haber verir; icindeki isaretleri Dart ayirir (lib/cozucu.dart). */
    private fun classifySegment(frames: List<SignClassifier.Sample>) {
        classifyExec.execute {
            val m = try { openStream(frames) } catch (e: Exception) { mapOf("error" to (e.message ?: e.toString())) }
            ContextCompat.getMainExecutor(context).execute { events()?.success(mapOf("segment" to m)) }
        }
    }

    @Volatile private var otoBitis: OtoBitis? = null

    /** Kaydi baslatir; isaret bitince (ya da sure dolunca) Dart'a 'autoStop' haber verilir, kaydi Dart bitirir. */
    fun recordAuto(result: MethodChannel.Result) {
        synchronized(recLock) { rec.clear() }
        otoBitis = OtoBitis(System.nanoTime())
        recording = true
        result.success(null)
    }

    private fun otoBildir() =
        ContextCompat.getMainExecutor(context).execute { events()?.success(mapOf("autoStop" to true)) }

    /** Kaydi baslat / bitir; bitirince kare dizisini siniflandirip ilk 3 tahmini dondurur. */
    fun record(start: Boolean, result: MethodChannel.Result) {
        otoBitis = null
        if (start) {
            synchronized(recLock) { rec.clear() }
            recording = true
            result.success(null)
            return
        }
        recording = false
        val frames = synchronized(recLock) { ArrayList(rec) }
        lastRec = frames
        if (frames.size < 8) {
            result.success(mapOf("error" to "Çok az kare (${frames.size}); işareti kamerada biraz daha uzun yapın."))
            return
        }
        // El neredeyse hic gorunmediyse modele vermiyoruz: model "eller yok" girdilerinde de bazen
        // yuksek guvenle bir kelime seciyor (ml/calibrate_threshold.py, negatif ornekler).
        val handFrames = frames.count { f -> f.hands.any { it != null } }
        if (handFrames < frames.size / 5) {
            result.success(mapOf("error" to "El görünmedi. Ellerinizin kamerada göründüğünden emin olun."))
            return
        }
        val kirpik = kirp(frames)
        classifyExec.execute {
            val reply: Map<String, Any> = if (sentence) try { openStream(frames) } catch (e: Exception) {
                mapOf("error" to "Sınıflandırma hatası: ${e.message}")
            } else try {
                val c = classifier ?: SignClassifier(context).also { classifier = it }
                val t0 = System.nanoTime()
                val isaret = c.beklemeyiKes(kirpik)
                val probs = c.probabilities(isaret)
                val top = c.top(probs)
                mapOf(
                    "frames" to frames.size,
                    "usedFrames" to isaret.size,
                    "handFrames" to handFrames,
                    "ms" to (System.nanoTime() - t0) / 1_000_000,
                    "top" to top.map { mapOf("name" to it.name, "p" to it.prob.toDouble(), "id" to it.index) },
                    "probs" to DoubleArray(probs.size) { probs[it].toDouble() },
                )
            } catch (e: Exception) {
                mapOf("error" to "Sınıflandırma hatası: ${e.message}")
            }
            ContextCompat.getMainExecutor(context).execute { result.success(reply) }
        }
    }

    /**
     * Gonullu testi: son kaydedilen hareketi (yalnizca nokta koordinatlari, goruntu yok) ve tahmini
     * JSON olarak uygulamanin dosya klasorune yazar. Bilgisayara almak icin:
     *   adb pull /sdcard/Android/data/tr.edu.erciyes.tid_app.deneme/files/gonullu_testi
     * Python tarafinda ml/live_analysis.py okur.
     */
    fun saveLast(info: Map<*, *>, result: MethodChannel.Result) {
        val frames = lastRec
        if (frames.isEmpty()) { result.success(null); return }
        classifyExec.execute {
            val path = try {
                val dir = java.io.File(context.getExternalFilesDir(null), "gonullu_testi").apply { mkdirs() }
                val who = (info["katilimci"] as? String ?: "anonim").replace(Regex("[^A-Za-z0-9_-]"), "_")
                val oturum = (info["oturum"] as? String ?: "").ifEmpty { System.currentTimeMillis().toString() }
                val deneme = (info["deneme"] as? Number)?.toInt() ?: 1
                val ek = if (deneme > 1) "_d$deneme" else ""  // tekrar denemeler ilk kaydin uzerine yazmaz
                val f = java.io.File(dir, "${who}_${oturum}_${info["sira"] ?: 0}$ek.json")
                val js = org.json.JSONObject()
                info.forEach { (k, v) -> js.put(k.toString(), org.json.JSONObject.wrap(v)) }
                js.put("w", frames[0].w); js.put("h", frames[0].h); js.put("on_kamera", front)
                js.put("sure_ms", (frames.last().ns - frames[0].ns) / 1_000_000)  // el gorunurken gercek kare hizi bundan cikar
                val arr = org.json.JSONArray()
                for (fr in frames) {
                    val o = org.json.JSONObject()
                    o.put("el", org.json.JSONArray(fr.hands.map { h -> h?.let { org.json.JSONArray(it.map(Float::toDouble)) } ?: org.json.JSONObject.NULL }))
                    o.put("govde", fr.pose?.let { org.json.JSONArray(it.map(Float::toDouble)) } ?: org.json.JSONObject.NULL)
                    arr.put(o)
                }
                js.put("kareler", arr)
                f.writeText(js.toString())
                f.absolutePath
            } catch (e: Exception) { null }
            ContextCompat.getMainExecutor(context).execute { result.success(path) }
        }
    }

    private fun yonuBildir() {
        val yon = ekranlar.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: return
        prev?.targetRotation = yon
        analysis?.targetRotation = yon
    }

    private fun bind() {
        val p = provider ?: return
        if (kapandi) return
        yonuBildir()
        fun kameraVar(c: CameraSelector) = try { p.hasCamera(c) } catch (e: Exception) { false }
        val istenen = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
        val diger = if (front) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
        // Istenen kamera yoksa cokmek yerine digerine gec
        val sel = if (kameraVar(istenen)) istenen else if (kameraVar(diger)) diger else return
        front = sel == CameraSelector.DEFAULT_FRONT_CAMERA
        overlay.mirror = front
        p.unbindAll()
        p.bindToLifecycle(owner, sel, prev!!, analysis!!)
    }

    private fun report(f: LandmarkPipeline.Frame) {
        frames++; inferSum += f.inferMs; convSum += f.convMs; handSum += f.handMs
        if (f.poseRan) { poseSum += f.poseMs; poseRuns++ }
        val now = System.nanoTime()
        if (now - lastReport >= 500_000_000L) {
            val fps = frames * 1e9 / (now - lastReport)
            val msg = mapOf(
                "fps" to fps, "inferMs" to inferSum.toDouble() / frames,
                "hands" to f.hands.count { it != null }, "pose" to (f.pose != null),
                // MediaPipe'in ham etiketi (slot 0 = Left, slot 1 = Right); gercek elle karsilastirmak icin
                "sides" to f.hands.withIndex().filter { it.value != null }.joinToString("+") { if (it.index == 0) "Left" else "Right" },
                "w" to f.width, "h" to f.height, "front" to front, "durus" to Durus.bak(f.pose, f.width, f.height), "recFrames" to synchronized(recLock) { rec.size }, "recording" to recording, "state" to (if (!continuous) "-" else if (tracker.inSegment) "isaret" else "bekliyor"), "delegate" to (pipeline?.delegate ?: "-"),
                "convMs" to convSum.toDouble() / frames, "handMs" to handSum.toDouble() / frames, "poseMs" to poseSum.toDouble() / maxOf(poseRuns, 1),
            )
            // Hiz olcumu icin: adb logcat -s TIDHIZ
            android.util.Log.i("TIDHIZ", "%.1f fps, cikarim %.0f ms, el %.0f ms, govde %.0f ms, donusum %.0f ms, %s el, %s".format(
                java.util.Locale.ROOT, fps, msg["inferMs"], msg["handMs"], msg["poseMs"], msg["convMs"], msg["hands"], msg["delegate"]))
            ContextCompat.getMainExecutor(context).execute { events()?.success(msg) }
            frames = 0; inferSum = 0; convSum = 0; handSum = 0; poseSum = 0; poseRuns = 0; lastReport = now
        }
    }

    override fun getView(): View = root

    override fun dispose() {
        kapandi = true
        ekranlar.unregisterDisplayListener(yonDinleyici)
        // unbindAll, o sirada acilan yeni kamera ekranini da kapatirdi
        provider?.let { p -> prev?.let { p.unbind(it) }; analysis?.let { p.unbind(it) } }
        // classifyExec analiz yurutucusunun icinden kapatilir: o an islenen kare bir segment bitirirse
        // gorevi kapanmis yurutucuye verip RejectedExecutionException ile cokmesin.
        executor.execute {
            pipeline?.close()
            classifyExec.execute { classifier?.close() }
            classifyExec.shutdown()
        }
        executor.shutdown() // kuyruktaki close() calisir
        onDisposed(this)
    }
}
