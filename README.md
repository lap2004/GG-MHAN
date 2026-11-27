# GG-MHAN

Reference implementation and Android edge application for:

**Graph-Guided Multi-Head Attention Networks for Drug-Drug Interaction Prediction: Leakage-Free Protocols, Mechanistic Auditing, and Clinical Edge Deployment**

GG-MHAN combines 1024-bit RDKit Morgan circular fingerprints (ECFP4, radius 2), 2-layer Graph Attention Network (GAT) message passing, 4-head pairwise cross-attention, and a symmetrized classification head guaranteeing order invariance (`pred(u, v) = pred(v, u)`). It includes the offline Android application (`android/DrugInteractionApp`) powered by ONNX Runtime Mobile (`1.65 MB`, Opset 14).

## Structure

```text
GG-MHAN/
├── android/DrugInteractionApp/   Android app (Kotlin, Jetpack Compose, ONNX Runtime Mobile)
├── checkpoints/                  Reference seed-42 GG-MHAN PyTorch checkpoints
├── configs/                      YAML/JSON experiment configurations
├── data/                         Processed Stanford BioSNAP (ChCh-Miner) 400-drug benchmark
├── desktop_app/                  Optional local Streamlit screening UI
├── docs/android_deployment.md    Android build and runtime specifications
├── models/onnx/                  Exported ONNX model (ggmhan_v5_verified.onnx, 1.65 MB)
├── results/                      Canonical summary metrics and statistical test CSVs
├── scripts/                      Training, evaluation, statistical test, and ONNX parity scripts
├── src/                          Model architectures, splitters, graph builders, ONNX export
├── tests/                        Unit, leakage-audit, and export test suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/lap2004/GG-MHAN.git
cd GG-MHAN

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

If needed, install `torch` and `torch-geometric` matching your CUDA or CPU environment before running `pip install -r requirements.txt`.

## Quick Check

Run the unit and leakage-audit test suite:

```bash
python -m pytest -q
```

Verify the exported ONNX model (`models/onnx/ggmhan_v5_verified.onnx`), reference checkpoint (`seed_42`), 400-drug vocabulary synchronization, order invariance, and CPU latency:

```bash
python scripts/verify_onnx_parity_v5.py
```

## Reproducing Experiments

Run from the repository root:

```bash
# Static edge-disjoint protocol (MLP, GAT, GG-MHAN x 5 seeds = 15 runs)
python scripts/run_reproducible_edge_disjoint.py
python scripts/replay_edge_disjoint_checkpoints.py

# Dynamic query-edge masked protocol (5 seeds)
python scripts/run_masked_protocol_5seeds.py

# Transductive and cold-start multi-seed benchmarks
python scripts/run_v5_fresh_training.py

# Statistical tests (paired t-test, 95% CI, Holm-Bonferroni, Wilcoxon, Cohen's d)
python scripts/recompute_final_statistics.py

# Graph density validation (23.59% on 79,800 pairs) and publication figures
python scripts/validate_graph_density.py
python scripts/generate_publication_figures.py
```

Reference 5-seed AUROC summary (mean +/- SD):

| Protocol | Model | AUROC |
| :--- | :--- | :--- |
| Transductive | Baseline MLP | 0.9064 +/- 0.0049 |
| Transductive | Baseline GAT | 0.9416 +/- 0.0041 |
| Transductive | GG-MHAN | 0.9713 +/- 0.0028 |
| Dynamic Masked | GG-MHAN | 0.9714 +/- 0.0030 |
| Edge-Disjoint | Baseline MLP | 0.9064 +/- 0.0049 |
| Edge-Disjoint | Baseline GAT | 0.8875 +/- 0.0103 |
| Edge-Disjoint | GG-MHAN | 0.9378 +/- 0.0042 |
| Cold-Start | Baseline MLP | 0.7376 +/- 0.0176 |
| Cold-Start | GG-MHAN | 0.7048 +/- 0.0197 |
| Cold-Start | Baseline GAT | 0.6428 +/- 0.0151 |

## Android App

A prebuilt APK and the standalone ONNX model are published under GitHub Releases (`v1.0.0`):

- Release page: https://github.com/lap2004/GG-MHAN/releases/tag/v1.0.0
- APK file: `GG-MHAN-v1.0.0-android.apk` (Android 8.0+ / API 26+, 100% offline inference, zero network permissions)
- Checksums: `SHA256SUMS.txt`

Install on an Android device or emulator:

```bash
adb install GG-MHAN-v1.0.0-android.apk
```

To build from source, open `android/DrugInteractionApp` in Android Studio or run Gradle (JDK 17, Android SDK API 34, Gradle 8.4):

```bash
cd android/DrugInteractionApp
gradle testDebugUnitTest assembleDebug
```

See [docs/android_deployment.md](./docs/android_deployment.md) for runtime and asset details.

## Desktop Demo

An optional local Streamlit UI is available in `desktop_app/`:

```bash
streamlit run desktop_app/app.py
```

## Data and License

- Benchmark dataset: derived from the Stanford BioSNAP `ChCh-Miner` drug-drug interaction network (`data/v3_real/ChCh-Miner.tsv.gz`, 400 DrugBank compounds, 1024-bit RDKit Morgan fingerprints).
- License: MIT ([LICENSE](./LICENSE)).
- Disclaimer: this software is a research prototype for computational evaluation only and is not intended for clinical diagnosis or medical decision-making.
