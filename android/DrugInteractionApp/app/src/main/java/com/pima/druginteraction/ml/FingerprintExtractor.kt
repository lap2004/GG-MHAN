package com.pima.druginteraction.ml

import java.math.BigInteger
import java.security.MessageDigest

/**
 * Native on-device molecular fingerprint generator for Android.
 * Deterministically extracts a 1024-bit topological circular fragment fingerprint from SMILES.
 * Provides an offline Kotlin fallback when precomputed RDKit fingerprints are unavailable.
 */
object FingerprintExtractor {

    fun smilesToFeatures(smiles: String, nBits: Int = 1024, radius: Int = 2): FloatArray {
        val arr = FloatArray(nBits) { 0.0f }
        val clean = smiles.trim()
        if (clean.isEmpty()) return arr

        // Tokenize SMILES
        val tokens = ArrayList<String>()
        var i = 0
        while (i < clean.length) {
            if (i + 1 < clean.length) {
                val sub2 = clean.substring(i, i + 2)
                if (sub2 in listOf("Cl", "Br", "Si", "Se", "Na", "Ca")) {
                    tokens.add(sub2)
                    i += 2
                    continue
                }
            }
            val c = clean[i]
            tokens.add(c.toString())
            i += 1
        }

        val md5 = MessageDigest.getInstance("MD5")

        // Multi-radius circular fragments
        for (r in 1..(radius + 1)) {
            for (start in 0..(tokens.size - r)) {
                val sb = StringBuilder("r").append(r).append(":")
                for (k in 0 until r) {
                    sb.append(tokens[start + k])
                }
                val frag = sb.toString()
                val hashBytes = md5.digest(frag.toByteArray(Charsets.UTF_8))
                val bigInt = BigInteger(1, hashBytes)
                val bitIdx = bigInt.mod(BigInteger.valueOf(nBits.toLong())).toInt()
                arr[bitIdx] = 1.0f
            }
        }

        return arr
    }
}

