package com.pima.druginteraction.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import com.pima.druginteraction.ui.screens.AnalysisScreen
import com.pima.druginteraction.ui.screens.HomeScreen
import com.pima.druginteraction.ui.screens.ModelInfoScreen
import com.pima.druginteraction.ui.theme.DrugInteractionTheme
import com.pima.druginteraction.viewmodel.MainViewModel

enum class Screen {
    HOME,
    ANALYSIS,
    MODEL_INFO
}

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            DrugInteractionTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    AppNavigation(viewModel)
                }
            }
        }
    }
}

@Composable
fun AppNavigation(viewModel: MainViewModel) {
    var currentScreen by remember { mutableStateOf(Screen.HOME) }

    when (currentScreen) {
        Screen.HOME -> HomeScreen(
            viewModel = viewModel,
            onNavigateToAnalysis = { currentScreen = Screen.ANALYSIS },
            onNavigateToModelInfo = { currentScreen = Screen.MODEL_INFO }
        )
        Screen.ANALYSIS -> AnalysisScreen(
            viewModel = viewModel,
            onNavigateBack = { currentScreen = Screen.HOME }
        )
        Screen.MODEL_INFO -> ModelInfoScreen(
            onNavigateBack = { currentScreen = Screen.HOME }
        )
    }
}

