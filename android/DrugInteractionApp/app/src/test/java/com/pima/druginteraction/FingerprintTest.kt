package com.pima.druginteraction

import com.pima.druginteraction.ml.FingerprintExtractor
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FingerprintTest {

    @Test
    fun testAspirinFingerprint() {
        val aspirinSmiles = "CC(=O)Oc1ccccc1C(=O)O"
        val fp = FingerprintExtractor.smilesToFeatures(aspirinSmiles, nBits = 1024)
        assertEquals(1024, fp.size)
        var sum = 0f
        for (v in fp) sum += v
        assertTrue("Fingerprint should have active bits", sum > 0)

        val fpRepeat = FingerprintExtractor.smilesToFeatures(aspirinSmiles, nBits = 1024)
        assertArrayEquals(fp, fpRepeat, 0.0f)
    }

    @Test
    fun testEmptySmiles() {
        val fp = FingerprintExtractor.smilesToFeatures("", nBits = 1024)
        assertEquals(1024, fp.size)
        var sum = 0f
        for (v in fp) sum += v
        assertEquals(0f, sum, 0.001f)
    }
}
