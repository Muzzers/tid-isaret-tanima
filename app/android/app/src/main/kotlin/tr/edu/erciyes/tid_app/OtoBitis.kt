package tr.edu.erciyes.tid_app

import kotlin.math.hypot

/**
 * Gonullu testinde kaydin kendiliginden bitmesi: el isaret alanina cikip (2 kare) sonra [BEKLE_MS] boyunca
 * inik kalirsa isaret bitmistir. El hic cikmazsa ya da inmezse [EN_COK_MS] dolunca biter.
 * El modeli bir an kacirsa da kayit kesilmesin diye govde modelinin bilek noktasina da bakilir.
 */
class OtoBitis(private val basNs: Long) {
    private var ust = 0
    private var basladi = false
    private var sonNs = 0L

    fun bitti(s: SignClassifier.Sample, ns: Long): Boolean {
        if (yukarida(s)) {
            ust++; sonNs = ns
            if (ust >= 2) basladi = true
        } else if (!basladi) ust = 0
        return (basladi && ns - sonNs >= BEKLE_MS * 1_000_000) || ns - basNs >= EN_COK_MS * 1_000_000
    }

    private fun yukarida(s: SignClassifier.Sample): Boolean {
        val p = s.pose ?: return s.hands.any { it != null }
        val sw = hypot((p[2] - p[4]) * s.w, (p[3] - p[5]) * s.h)
        if (sw < 1f) return false
        val sinir = (p[3] + p[5]) / 2 * s.h + sw * SINIR
        if (s.hands.any { it != null && it[1] * s.h < sinir }) return true
        return (5..6).any { val x = p[2 * it]; val y = p[2 * it + 1]; x in 0f..1f && y in 0f..1f && y * s.h < sinir }
    }

    companion object {
        const val SINIR = 0.7f  // omuzlarin kac omuz genisligi alti; masadaki el ~1,0 (TID_Egitim_Yerel/34_oto_bitis.py)
        const val BEKLE_MS = 800L
        const val EN_COK_MS = 6000L
    }
}
