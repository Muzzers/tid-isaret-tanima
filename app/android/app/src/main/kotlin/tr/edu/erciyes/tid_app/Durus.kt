package tr.edu.erciyes.tid_app

import kotlin.math.hypot
import kotlin.math.min

/**
 * Kisinin kameradaki yeri isaret icin uygun mu? Bosluklar omuz genisligi cinsindendir. AUTSL kayitlarinin %99'unda
 * yanlarda en az 1,6, altta en az 1,8 bosluk var; sinirlar bundan biraz gevsek tutuldu.
 */
object Durus {
    const val TAMAM = "tamam"
    const val GOVDE_YOK = "govde_yok"
    const val YAKIN = "yakin"
    const val UZAK = "uzak"

    private const val YAN = 1.1f
    private const val UST = 0.9f
    private const val ALT = 1.4f
    private const val EN_KUCUK_OMUZ = 0.12f  // goruntunun kisa kenarina orani; AUTSL'de en az 0,15

    /** [p]: LandmarkPipeline.Frame.pose (0-1), 1-2. noktalar omuzlar. */
    fun bak(p: FloatArray?, w: Int, h: Int): String {
        p ?: return GOVDE_YOK
        val x = (p[2] + p[4]) / 2 * w
        val y = (p[3] + p[5]) / 2 * h
        val omuz = hypot((p[2] - p[4]) * w, (p[3] - p[5]) * h)
        if (omuz < 1f) return GOVDE_YOK
        return when {
            min(x, w - x) < YAN * omuz || y < UST * omuz || h - y < ALT * omuz -> YAKIN
            omuz < EN_KUCUK_OMUZ * min(w, h) -> UZAK
            else -> TAMAM
        }
    }
}
