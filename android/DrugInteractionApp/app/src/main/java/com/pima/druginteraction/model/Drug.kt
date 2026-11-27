package com.pima.druginteraction.model

data class Drug(
    val id: String,
    val name: String,
    val smiles: String,
    val drugClass: String,
    val index: Int
)

enum class SeverityLevel(val label: String, val colorHex: Long) {
    NONE("No Interaction", 0xFF2E7D32),
    LOW("Low / Monitor", 0xFF1976D2),
    MODERATE("Moderate Risk", 0xFFF57C00),
    HIGH("High / Dangerous", 0xFFD32F2F)
}

data class InteractionResult(
    val drugA: Drug,
    val drugB: Drug,
    val probability: Float,
    val severity: SeverityLevel,
    val clinicalSummary: String,
    val latencyMs: Long
)

