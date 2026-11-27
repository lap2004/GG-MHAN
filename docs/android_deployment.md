# Android Deployment Guide

The Android client in `android/DrugInteractionApp` is a native offline application written in Kotlin with Jetpack Compose (Material 3) and ONNX Runtime Mobile (`com.microsoft.onnxruntime:onnxruntime-android:1.17.1`).

## Architecture and Assets

- `app/src/main/assets/ggmhan.onnx`: Exported GG-MHAN v5 ONNX model (Opset 14, 1.65 MB, inputs `feat_u: [batch, 1024]`, `feat_v: [batch, 1024]`, `bias_uv: [batch, 4]`, output `interaction_prob: [batch]`).
- `app/src/main/assets/drug_vocabulary.json`: 400 DrugBank compounds from the BioSNAP benchmark.
- `app/src/main/assets/molecular_features_1024.json`: Precomputed 1024-bit RDKit Morgan ECFP4 (radius 2) bit indices for all 400 formulary drugs, with a Kotlin SMILES fingerprint fallback (`FingerprintExtractor.kt`).
- `app/src/main/AndroidManifest.xml`: Requests zero network permissions; all inference runs on-device via CPU/NNAPI.

## Runtime Specifications

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Model Size | 1.65 MB (`ggmhan.onnx`) | ONNX Opset 14 |
| Input Dimension | 1024-bit Morgan ECFP4 | Precomputed RDKit + SMILES fallback |
| Min / Target SDK | API 26 / API 34 | Android 8.0+ |
| Network Permission | None | Offline execution only |
| Float32 Parity | <= 2.98e-8 | Max difference vs. PyTorch reference |

## Prebuilt APK

Download `GG-MHAN-v1.0.0-android.apk` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/lap2004/GG-MHAN/releases/tag/v1.0.0) and install via ADB:

```bash
adb install GG-MHAN-v1.0.0-android.apk
```

## Build from Source

Prerequisites: JDK 17, Android SDK (compileSdk 34, minSdk 26), Gradle 8.4 (or Android Studio).

1. Open `android/DrugInteractionApp` in Android Studio and let Gradle sync, then run the `app` configuration on an emulator or device.
2. Or build from the command line:

```bash
cd android/DrugInteractionApp
gradle testDebugUnitTest assembleDebug
```

The compiled APK is written to `android/DrugInteractionApp/app/build/outputs/apk/debug/app-debug.apk`.
