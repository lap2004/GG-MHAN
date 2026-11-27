package com.pima.druginteraction.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val MedicalBluePrimary = Color(0xFF00668B)
val MedicalBlueSecondary = Color(0xFF00A896)
val RiskHighRed = Color(0xFFD32F2F)
val RiskModerateAmber = Color(0xFFF57C00)
val RiskLowBlue = Color(0xFF1976D2)
val RiskNoneGreen = Color(0xFF2E7D32)

private val DarkColorScheme = darkColorScheme(
    primary = Color(0xFF7AD0FF),
    secondary = MedicalBlueSecondary,
    tertiary = Color(0xFF80D4F6),
    background = Color(0xFF101416),
    surface = Color(0xFF1A1F22)
)

private val LightColorScheme = lightColorScheme(
    primary = MedicalBluePrimary,
    secondary = MedicalBlueSecondary,
    tertiary = Color(0xFF004D68),
    background = Color(0xFFF8FAFC),
    surface = Color(0xFFFFFFFF)
)

@Composable
fun DrugInteractionTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = if (darkTheme) DarkColorScheme else LightColorScheme
    MaterialTheme(
        colorScheme = colorScheme,
        content = content
    )
}

