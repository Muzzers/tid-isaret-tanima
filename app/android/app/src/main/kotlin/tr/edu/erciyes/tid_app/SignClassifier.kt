package tr.edu.erciyes.tid_app

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Kaydedilen kare dizisini egitimle ayni sekilde (ml/features.py: normalize + fix_length + to_vec)
 * isleyip LiteRT modeliyle siniflandirir. Python ile birebir ayni olmasi ZORUNLU (PLAN.md P-01).
 *
 * Koordinatlar piksel birimine cevrilir; omuz genisligine bolundugu icin egitimdeki kare (512x512) ile
 * telefondaki dikdortgen goruntu arasindaki olcek farki ortadan kalkar.
 */
class SignClassifier(context: Context) {
    class Sample(val hands: Array<FloatArray?>, val pose: FloatArray?, val w: Int, val h: Int, val ns: Long = 0L)
    class Prediction(val name: String, val prob: Float, val index: Int)

    private val interpreter: Interpreter
    private val names: List<String>
    private val outputs: Int

    init {
        val fd = context.assets.openFd("sign_model.tflite")
        val map: MappedByteBuffer = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        interpreter = Interpreter(map, Interpreter.Options().setNumThreads(2))
        outputs = interpreter.getOutputTensor(0).shape()[1]
        names = context.assets.open("signs.csv").bufferedReader().readLines().drop(1)
            .map { line -> line.split(",").let { c -> c.getOrNull(3) ?: c[1].replace('_', ' ') } }  // 4. sutun: Turkce yazim
    }

    fun classify(frames: List<Sample>, topK: Int = 3): List<Prediction> = top(probabilities(frames), topK)

    fun top(p: FloatArray, topK: Int = 3): List<Prediction> =
        p.indices.sortedByDescending { p[it] }.take(topK).map { Prediction(names[it], p[it], it) }

    fun nameOf(i: Int) = names[i]

    /** Piksel noktalari ve kare basina omuz merkezi/olcegi. */
    private class Points(val hands: Array<FloatArray>, val pose: Array<FloatArray>, val hok: Array<FloatArray>,
                         val center: Array<FloatArray>, val scale: FloatArray)

    private fun points(frames: List<Sample>): Points {
        val t = frames.size
        // [T, 2, 21, 2] el, [T, 7, 2] poz, [T, 2] el var mi
        val hands = Array(t) { FloatArray(84) }
        val pose = Array(t) { FloatArray(14) }
        val hok = Array(t) { FloatArray(2) }
        val center = Array(t) { FloatArray(2) }
        val scale = FloatArray(t)
        val good = BooleanArray(t)

        for (i in 0 until t) {
            val f = frames[i]
            f.hands.forEachIndexed { s, h ->
                if (h != null) {
                    hok[i][s] = 1f
                    for (j in 0 until 21) {
                        hands[i][s * 42 + 2 * j] = h[2 * j] * f.w
                        hands[i][s * 42 + 2 * j + 1] = h[2 * j + 1] * f.h
                    }
                }
            }
            f.pose?.let { p -> for (k in 0 until 7) { pose[i][2 * k] = p[2 * k] * f.w; pose[i][2 * k + 1] = p[2 * k + 1] * f.h } }
            val lx = pose[i][2]; val ly = pose[i][3]; val rx = pose[i][4]; val ry = pose[i][5] // idx1 sol omuz, idx2 sag omuz
            center[i][0] = (lx + rx) / 2; center[i][1] = (ly + ry) / 2
            scale[i] = sqrt((lx - rx) * (lx - rx) + (ly - ry) * (ly - ry))
            good[i] = f.pose != null && scale[i] > 1e-4f
        }
        // omuz bulunamayan karelerde son gecerli degeri tasi (ilk gecerli kareye geri doldur)
        val first = good.indexOfFirst { it }
        if (first < 0) {
            val f = frames[0]
            for (i in 0 until t) { center[i][0] = 0.5f * f.w; center[i][1] = 0.5f * f.h; scale[i] = 0.3f * max(f.w, f.h) }
        } else {
            val idx = IntArray(t)
            var last = first
            for (i in 0 until t) { if (good[i]) last = i; idx[i] = if (i <= first) first else last }
            val c = Array(t) { center[idx[it]].copyOf() }
            val s = FloatArray(t) { scale[idx[it]] }
            for (i in 0 until t) { center[i] = c[i]; scale[i] = s[i] }
        }
        return Points(hands, pose, hok, center, scale)
    }

    /**
     * Kare basina en yukaridaki bilegin yuksekligi: omuz ortasindan asagi, omuz genisligi cinsinden; el yoksa 9.
     * Cumle modunda isaretlerin olasi sinirlari bundan bulunur (lib/cozucu.dart).
     */
    fun wristHeights(frames: List<Sample>): DoubleArray {
        val p = points(frames)
        return DoubleArray(frames.size) { i ->
            var y = 9f
            for (s in 0 until 2) if (p.hok[i][s] > 0.5f) y = min(y, (p.hands[i][s * 42 + 1] - p.center[i][1]) / p.scale[i])
            y.toDouble()
        }
    }

    /**
     * Isaretten once ve sonra ellerin hareketsiz bekledigi kareleri atar (ml/features.py beklemeyi_kes ile ayni).
     * Bir kare, el hareket ediyorsa ya da dinlendigi yerden yukaridaysa isarete aittir. Dinlenme yeri kaydin
     * basindan ve sonundan olculur; boylece masada duran el de bekliyor sayilir.
     */
    fun beklemeyiKes(frames: List<Sample>): List<Sample> {
        if (frames.size < 2 * EN_AZ_KARE) return frames
        val p = points(frames)
        val n = max(3, frames.size / 10)
        val isaret = BooleanArray(frames.size)
        for (s in 0 until 2) {
            val gorunen = frames.indices.filter { p.hok[it][s] > 0.5f }
            if (gorunen.size < 3) continue
            val x = titremesiz(gorunen.map { (p.hands[it][s * 42] - p.center[it][0]) / p.scale[it] })
            val y = titremesiz(gorunen.map { (p.hands[it][s * 42 + 1] - p.center[it][1]) / p.scale[it] })
            val dinlenme = max(ortanca(y.take(n)), ortanca(y.takeLast(n)))
            val sinir = min(EN_ALT, max(EN_UST, dinlenme - PAY))
            for (k in gorunen.indices) {
                val hareketli = k > 0 && hypot(x[k] - x[k - 1], y[k] - y[k - 1]) > HAREKET
                if (hareketli || y[k] < sinir) isaret[gorunen[k]] = true
            }
        }
        val kareler = frames.indices.filter { isaret[it] }
        if (kareler.size < EN_AZ_KARE) return frames
        var bas = kareler.first() - 3
        var son = min(kareler.last() + 4, frames.size)
        if (bas < EN_AZ_KARE) bas = 0  // kisa bekleme zarar vermiyor
        if (frames.size - son < EN_AZ_KARE) son = frames.size
        return if (son - bas >= EN_AZ_KARE) frames.subList(bas, son) else frames
    }

    /** Uc karelik ortanca: tek karelik sicramalar hareket sayilmasin. */
    private fun titremesiz(v: List<Float>): List<Float> =
        v.indices.map { ortanca(listOf(v[max(it - 1, 0)], v[it], v[min(it + 1, v.size - 1)])) }

    private fun ortanca(v: List<Float>): Float {
        val s = v.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    /**
     * Butun kelimelerin olasiliklari. Modelin 227. ciktisi varsa "tek bir isaret degil" demektir; o pay
     * kelimelere dagitilmaz, bu yuzden toplam 1'den kucuk olabilir.
     */
    fun probabilities(frames: List<Sample>): FloatArray {
        val t = frames.size
        val q = points(frames)
        val hands = q.hands; val pose = q.pose; val hok = q.hok; val center = q.center; val scale = q.scale

        // normalize: (xy - merkez) / olcek; eksik el = 0
        for (i in 0 until t) {
            for (s in 0 until 2) for (j in 0 until 21) for (c in 0 until 2) {
                val k = s * 42 + 2 * j + c
                hands[i][k] = (hands[i][k] - center[i][c]) / scale[i] * hok[i][s]
            }
            for (k in 0 until 7) for (c in 0 until 2) pose[i][2 * k + c] = (pose[i][2 * k + c] - center[i][c]) / scale[i]
        }

        // sabit 64 kareye dogrusal yeniden ornekleme (egitimdeki resample ile ayni)
        val T = 64
        val input = Array(1) { Array(T) { FloatArray(100) } }
        for (o in 0 until T) {
            val pos = if (t == 1) 0f else o * (t - 1f) / (T - 1f)
            val lo = floor(pos).toInt()
            val hi = min(lo + 1, t - 1)
            val w = pos - lo
            val row = input[0][o]
            for (k in 0 until 84) row[k] = hands[lo][k] * (1 - w) + hands[hi][k] * w
            for (k in 0 until 14) row[84 + k] = pose[lo][k] * (1 - w) + pose[hi][k] * w
            for (s in 0 until 2) row[98 + s] = if (hok[lo][s] * (1 - w) + hok[hi][s] * w > 0.5f) 1f else 0f
        }

        val out = Array(1) { FloatArray(outputs) }
        interpreter.run(input, out)
        val logits = out[0]
        val mx = logits.max()
        val ex = FloatArray(logits.size) { exp(logits[it] - mx) }
        val sum = ex.sum()
        return FloatArray(names.size) { ex[it] / sum }
    }

    fun close() = interpreter.close()

    private companion object {
        const val EN_AZ_KARE = 8
        const val HAREKET = 0.09f  // iki kare arasinda bilegin aldigi yol; butun uzunluklar omuz genisligi cinsinden
        const val PAY = 0.15f       // el, dinlendigi yerden bu kadar yukselince isaret baslamis sayilir
        const val EN_ALT = 1.05f    // sinirin omuzlardan asagi en cok ve en az uzakligi
        const val EN_UST = 0.6f
    }
}
