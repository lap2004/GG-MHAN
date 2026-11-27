package com.pima.druginteraction.viewmodel

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pima.druginteraction.data.DrugRepository
import com.pima.druginteraction.ml.OnnxInferenceEngine
import com.pima.druginteraction.model.Drug
import com.pima.druginteraction.model.InteractionResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val repository = DrugRepository(application)
    private val inferenceEngine = OnnxInferenceEngine(application)

    private val _selectedDrugs = MutableStateFlow<List<Drug>>(emptyList())
    val selectedDrugs: StateFlow<List<Drug>> = _selectedDrugs.asStateFlow()

    private val _searchQuery = MutableStateFlow("")
    val searchQuery: StateFlow<String> = _searchQuery.asStateFlow()

    private val _searchResults = MutableStateFlow<List<Drug>>(emptyList())
    val searchResults: StateFlow<List<Drug>> = _searchResults.asStateFlow()

    private val _interactionResults = MutableStateFlow<List<InteractionResult>>(emptyList())
    val interactionResults: StateFlow<List<InteractionResult>> = _interactionResults.asStateFlow()

    private val _isAnalyzing = MutableStateFlow(false)
    val isAnalyzing: StateFlow<Boolean> = _isAnalyzing.asStateFlow()

    private val _totalInferenceTimeMs = MutableStateFlow(0L)
    val totalInferenceTimeMs: StateFlow<Long> = _totalInferenceTimeMs.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) {
            repository.loadDrugs()
            inferenceEngine.initialize()
            _searchResults.value = repository.searchDrugs("")
        }
    }

    fun onSearchQueryChanged(query: String) {
        _searchQuery.value = query
        viewModelScope.launch(Dispatchers.IO) {
            _searchResults.value = repository.searchDrugs(query)
        }
    }

    fun addDrug(drug: Drug) {
        if (!_selectedDrugs.value.contains(drug)) {
            _selectedDrugs.value = _selectedDrugs.value + drug
        }
    }

    fun removeDrug(drug: Drug) {
        _selectedDrugs.value = _selectedDrugs.value.filter { it.id != drug.id }
        if (_selectedDrugs.value.size < 2) {
            _interactionResults.value = emptyList()
        }
    }

    fun clearAllDrugs() {
        _selectedDrugs.value = emptyList()
        _interactionResults.value = emptyList()
    }

    fun analyzeInteractions() {
        val drugs = _selectedDrugs.value
        if (drugs.size < 2) return

        viewModelScope.launch(Dispatchers.Default) {
            _isAnalyzing.value = true
            val results = mutableListOf<InteractionResult>()
            var totalTime = 0L

            for (i in 0 until drugs.size) {
                for (j in (i + 1) until drugs.size) {
                    val res = inferenceEngine.predictInteraction(drugs[i], drugs[j])
                    results.add(res)
                    totalTime += res.latencyMs
                }
            }

            // Sort with highest risk first
            results.sortByDescending { it.probability }

            _interactionResults.value = results
            _totalInferenceTimeMs.value = totalTime
            _isAnalyzing.value = false
        }
    }

    override fun onCleared() {
        super.onCleared()
        inferenceEngine.close()
    }
}

