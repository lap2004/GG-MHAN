package com.pima.druginteraction.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Psychology
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelInfoScreen(onNavigateBack: () -> Unit) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Model Architecture & Benchmarks", fontWeight = FontWeight.Bold) },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack) {
                        Icon(Icons.Default.ArrowBack, contentDescription = "Back")
                    }
                }
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(16.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // Architecture Summary Card
            Card(
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Psychology, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                        Spacer(modifier = Modifier.width(8.dp))
                        Text("GG-MHAN Framework", fontWeight = FontWeight.Bold, fontSize = 16.sp)
                    }
                    Spacer(modifier = Modifier.height(8.dp))
                    Text(
                        "Graph-Guided Multi-Head Attention Network combining molecular chemical fingerprints with pharmacological relational bias B(R).",
                        fontSize = 13.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            // Specs Table
            Card(
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Edge Deployment Specifications:", fontWeight = FontWeight.Bold, fontSize = 14.sp)
                    Divider()
                    SpecRow("Runtime Format", "ONNX Runtime Mobile (Opset 14)")
                    SpecRow("Model Size on Disk", "1.65 MB (ggmhan.onnx)")
                    SpecRow("Input Dimensions", "1024-bit Morgan ECFP4 (r=2)")
                    SpecRow("Relational Channels", "4 Channels (Unbiased v5)")
                    SpecRow("Attention Configuration", "4 Heads, 128 Latent Dim, 2 GAT Layers")
                    SpecRow("Order Invariance", "max |f(u,v) - f(v,u)| = 0.0")
                    SpecRow("Device Acceleration", "CPU / NNAPI (100% Offline)")
                }
            }

            // Empirical Benchmark Performance Card
            Card(
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Memory, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                        Spacer(modifier = Modifier.width(8.dp))
                        Text("Audited Benchmark Metrics (5 Seeds):", fontWeight = FontWeight.Bold, fontSize = 14.sp)
                    }
                    Divider()
                    SpecRow("Transductive AUROC", "0.9713 +/- 0.0027")
                    SpecRow("Dynamic Masked AUROC", "0.9714 +/- 0.0030")
                    SpecRow("Edge-Disjoint AUROC", "0.9378 +/- 0.0042")
                    SpecRow("Cold-Start MLP Prior AUROC", "0.7376 +/- 0.0176")
                    SpecRow("Baseline MLP (Transductive)", "0.9586 +/- 0.0021")
                    SpecRow("Baseline GAT (Transductive)", "0.9358 +/- 0.0022")
                }
            }

            // Research Publication Context
            Card(
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.4f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("Scientific Heritage & Team:", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        "Developed as a scientific successor to the published PIMA multimodal framework (Computers, Materials & Continua, 2026, DOI: 10.32604/cmc.2026.086877). Engineered for reproducible polypharmacy research and private on-device healthcare deployment.",
                        fontSize = 12.sp,
                        lineHeight = 16.sp,
                        color = MaterialTheme.colorScheme.onPrimaryContainer
                    )
                }
            }
        }
    }
}

@Composable
fun SpecRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(label, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
    }
}

