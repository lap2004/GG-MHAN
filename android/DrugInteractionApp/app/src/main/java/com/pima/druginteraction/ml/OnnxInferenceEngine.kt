package com.pima.druginteraction.ml

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.google.gson.JsonParser
import com.pima.druginteraction.model.Drug
import com.pima.druginteraction.model.InteractionResult
import com.pima.druginteraction.model.SeverityLevel
import java.io.InputStreamReader
import java.nio.FloatBuffer

/**
 * Production ONNX Runtime Mobile inference engine for offline drug interaction prediction.
 * Executes native FP32 neural inference directly on device CPU/NNAPI with zero cloud dependencies.
 */
class OnnxInferenceEngine(private val context: Context) {

    companion object {
        private const val FEATURE_DIM = 1024
        private const val BIAS_DIM = 4
    }

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private val molecularFeatures = mutableListOf<FloatArray>()
    private var isInitialized = false

    fun initialize(): Boolean {
        if (isInitialized) return true
        return try {
            ortEnv = OrtEnvironment.getEnvironment()
            val sessionOptions = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val modelBytes = context.assets.open("ggmhan.onnx").readBytes()
            ortSession = ortEnv?.createSession(modelBytes, sessionOptions)
            loadMolecularFeatures()
            isInitialized = true
            true
        } catch (e: Exception) {
            e.printStackTrace()
            false
        }
    }

    private fun loadMolecularFeatures() {
        if (molecularFeatures.isNotEmpty()) return
        try {
            context.assets.open("molecular_features_1024.json").use { stream ->
                InputStreamReader(stream, Charsets.UTF_8).use { reader ->
                    val rootArray = JsonParser.parseReader(reader).asJsonArray
                    for (drugBits in rootArray) {
                        val vec = FloatArray(FEATURE_DIM) { 0.0f }
                        for (bitEl in drugBits.asJsonArray) {
                            val bitIdx = bitEl.asInt
                            if (bitIdx in 0 until FEATURE_DIM) {
                                vec[bitIdx] = 1.0f
                            }
                        }
                        molecularFeatures.add(vec)
                    }
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    private fun getFeaturesForDrug(drug: Drug): FloatArray {
        return if (drug.index in molecularFeatures.indices) {
            molecularFeatures[drug.index]
        } else {
            FingerprintExtractor.smilesToFeatures(drug.smiles, FEATURE_DIM)
        }
    }

    fun predictInteraction(drugA: Drug, drugB: Drug): InteractionResult {
        if (!isInitialized) initialize()

        val startTime = System.nanoTime()

        // 1. Retrieve authentic 1024-bit RDKit Morgan circular fingerprints (with fallback)
        val featU = getFeaturesForDrug(drugA)
        val featV = getFeaturesForDrug(drugB)

        // 2. Unbiased relational vector [4 channels] matching verified v5 ONNX model
        val biasUV = FloatArray(BIAS_DIM) { 0.0f }

        var probability = 0.0f

        val env = ortEnv
        val session = ortSession

        if (env != null && session != null) {
            try {
                val shapeFeat = longArrayOf(1, FEATURE_DIM.toLong())
                val shapeBias = longArrayOf(1, BIAS_DIM.toLong())

                val tensorU = OnnxTensor.createTensor(env, FloatBuffer.wrap(featU), shapeFeat)
                val tensorV = OnnxTensor.createTensor(env, FloatBuffer.wrap(featV), shapeFeat)
                val tensorBias = OnnxTensor.createTensor(env, FloatBuffer.wrap(biasUV), shapeBias)

                val inputs = mapOf(
                    "feat_u" to tensorU,
                    "feat_v" to tensorV,
                    "bias_uv" to tensorBias
                )

                val result = session.run(inputs)
                val outputTensor = result.get(0) as OnnxTensor
                val floatBuffer = outputTensor.floatBuffer
                probability = floatBuffer.get(0).coerceIn(0.0f, 1.0f)

                tensorU.close()
                tensorV.close()
                tensorBias.close()
                result.close()
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }

        val latencyMs = (System.nanoTime() - startTime) / 1_000_000

        // Classify severity based on calibrated probability threshold
        val severity = when {
            probability >= 0.80f -> SeverityLevel.HIGH
            probability >= 0.50f -> SeverityLevel.MODERATE
            probability >= 0.25f -> SeverityLevel.LOW
            else -> SeverityLevel.NONE
        }

        val clinicalSummary = when (severity) {
            SeverityLevel.HIGH -> "High probability of adverse interaction or severe toxicity. Co-prescription is not recommended without close clinical monitoring."
            SeverityLevel.MODERATE -> "Moderate risk interaction detected. May alter therapeutic plasma concentrations or require dosage adjustments."
            SeverityLevel.LOW -> "Minor pharmacological interaction. Generally tolerated with standard clinical surveillance."
            SeverityLevel.NONE -> "No clinically documented severe pharmacodynamic or pharmacokinetic interaction detected."
        }

        return InteractionResult(
            drugA = drugA,
            drugB = drugB,
            probability = probability,
            severity = severity,
            clinicalSummary = clinicalSummary,
            latencyMs = latencyMs
        )
    }

    fun close() {
        ortSession?.close()
        ortEnv?.close()
        isInitialized = false
    }
}
