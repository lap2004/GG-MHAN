package com.pima.druginteraction.data

import android.content.Context
import com.google.gson.Gson
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.pima.druginteraction.model.Drug
import java.io.InputStreamReader

class DrugRepository(private val context: Context) {

    private val drugList = mutableListOf<Drug>()
    private var isLoaded = false

    fun loadDrugs(): List<Drug> {
        if (isLoaded) return drugList

        try {
            val assetManager = context.assets
            val inputStream = assetManager.open("drug_vocabulary.json")
            val reader = InputStreamReader(inputStream, Charsets.UTF_8)
            val jsonObject = Gson().fromJson(reader, JsonObject::class.java)

            val drugsElement = jsonObject.get("drugs")
            val drugsArray: JsonArray = when {
                drugsElement != null && drugsElement.isJsonArray -> drugsElement.asJsonArray
                drugsElement != null && drugsElement.isJsonObject ->
                    drugsElement.asJsonObject.getAsJsonArray("drugs")
                else -> JsonArray()
            }

            drugsArray.forEachIndexed { idx, element ->
                val obj = element.asJsonObject
                val id = obj.get("id")?.takeIf { !it.isJsonNull }?.asString ?: "DRUG_$idx"
                val name = obj.get("name")?.takeIf { !it.isJsonNull }?.asString ?: id
                val smiles = obj.get("smiles")?.takeIf { !it.isJsonNull }?.asString ?: ""
                val degree = obj.get("degree")?.takeIf { !it.isJsonNull }?.asInt ?: 0
                val drugClass = obj.get("class")?.takeIf { !it.isJsonNull }?.asString
                    ?: "BioSNAP DrugBank (deg=$degree)"
                val drugIndex = obj.get("index")?.takeIf { !it.isJsonNull }?.asInt ?: idx

                drugList.add(
                    Drug(
                        id = id,
                        name = name,
                        smiles = smiles,
                        drugClass = drugClass,
                        index = drugIndex
                    )
                )
            }
            isLoaded = true
        } catch (e: Exception) {
            e.printStackTrace()
        }

        return drugList
    }

    fun searchDrugs(query: String): List<Drug> {
        if (!isLoaded) loadDrugs()
        if (query.isBlank()) return drugList.take(25)
        val q = query.trim().lowercase()
        return drugList.filter {
            it.name.lowercase().contains(q) || it.id.lowercase().contains(q) || it.drugClass.lowercase().contains(q)
        }
    }
}
