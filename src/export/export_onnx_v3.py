"""
ONNX Model Export & Numerical Parity Validation for GG-MHAN v3.
Exports PyTorch GG-MHAN v3 standalone inference pipeline to ONNX format (Opset 14),
validates operator compatibility, and asserts strict numerical parity (< 1e-5) against ONNX Runtime.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3


class GGMHANv3OnnxWrapper(nn.Module):
    def __init__(self, model: GGMHANv3):
        super().__init__()
        self.model = model
        self.model.eval()

    def forward(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        logits = self.model.forward_standalone(feat_u, feat_v, bias_uv)
        return torch.sigmoid(logits)


def export_ggmhan_v3_to_onnx(
    checkpoint_path: str = "checkpoints/v3_real_ddi/ggmhan_v3_best.pt",
    output_path: str = "checkpoints/v3_real_ddi/ggmhan_v3.onnx",
    android_asset_path: str = "android/DrugInteractionApp/app/src/main/assets/ggmhan.onnx",
    in_dim: int = 1024,
    hidden_dim: int = 256,
    embed_dim: int = 128,
    bias_dim: int = 4
) -> str:
    full_ckpt_path = os.path.join(PROJECT_ROOT, checkpoint_path)
    full_out_path = os.path.join(PROJECT_ROOT, output_path)
    full_android_path = os.path.join(PROJECT_ROOT, android_asset_path)

    os.makedirs(os.path.dirname(full_out_path), exist_ok=True)
    os.makedirs(os.path.dirname(full_android_path), exist_ok=True)

    device = torch.device("cpu")
    print(f"Instantiating GG-MHAN v3 for ONNX export (in_dim={in_dim}, bias_dim={bias_dim})...")
    model = GGMHANv3(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        num_heads=4,
        bias_dim=bias_dim,
        num_gnn_layers=2,
        dropout=0.0  # Inference mode
    )

    if os.path.exists(full_ckpt_path):
        state_dict = torch.load(full_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        print(f"Loaded trained checkpoint: {full_ckpt_path}")
    else:
        print(f"Warning: Checkpoint not found at {full_ckpt_path}. Exporting initialized weights.")

    model.eval()
    onnx_wrapper = GGMHANv3OnnxWrapper(model)

    # Dummy inputs for ONNX tracing
    dummy_feat_u = torch.randn(1, in_dim, dtype=torch.float32)
    dummy_feat_v = torch.randn(1, in_dim, dtype=torch.float32)
    dummy_bias_uv = torch.randn(1, bias_dim, dtype=torch.float32)

    with torch.no_grad():
        ref_prob = onnx_wrapper(dummy_feat_u, dummy_feat_v, dummy_bias_uv).numpy()

    print(f"Exporting ONNX model to: {full_out_path} (Opset 14)...")
    torch.onnx.export(
        onnx_wrapper,
        (dummy_feat_u, dummy_feat_v, dummy_bias_uv),
        full_out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["feat_u", "feat_v", "bias_uv"],
        output_names=["interaction_prob"],
        dynamic_axes={
            "feat_u": {0: "batch_size"},
            "feat_v": {0: "batch_size"},
            "bias_uv": {0: "batch_size"},
            "interaction_prob": {0: "batch_size"}
        }
    )

    file_size_mb = os.path.getsize(full_out_path) / (1024 * 1024)
    print(f"ONNX export successful! File size: {file_size_mb:.2f} MB")

    # Copy to Android assets
    import shutil
    shutil.copy2(full_out_path, full_android_path)
    print(f"Copied ONNX model to Android assets: {full_android_path}")

    # Copy V3 authentic drug vocabulary to Android assets
    drugs_v3_path = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed", "drugs.json")
    if os.path.exists(drugs_v3_path):
        with open(drugs_v3_path, "r", encoding="utf-8") as f:
            drugs_v3 = json.load(f)
        android_vocab_path = os.path.join(os.path.dirname(full_android_path), "drug_vocabulary.json")
        android_vocab_v3_path = os.path.join(os.path.dirname(full_android_path), "drug_vocabulary_v3.json")
        vocab_payload = {
            "model_version": "3.0.0-real",
            "in_dim": in_dim,
            "bias_dim": bias_dim,
            "drugs": drugs_v3
        }
        with open(android_vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab_payload, f, indent=2)
        with open(android_vocab_v3_path, "w", encoding="utf-8") as f:
            json.dump(vocab_payload, f, indent=2)
        print(f"Synchronized authentic 400-drug vocabulary to Android assets: {android_vocab_path}")

    # Verify numerical parity with ONNX Runtime
    try:
        import onnxruntime as ort
        print("\nVerifying numerical parity with ONNX Runtime CPU...")
        session = ort.InferenceSession(full_out_path, providers=["CPUExecutionProvider"])

        # Test batch of 16 random vectors
        test_u = np.random.randn(16, in_dim).astype(np.float32)
        test_v = np.random.randn(16, in_dim).astype(np.float32)
        test_bias = np.random.randn(16, bias_dim).astype(np.float32)

        with torch.no_grad():
            torch_prob = onnx_wrapper(
                torch.from_numpy(test_u),
                torch.from_numpy(test_v),
                torch.from_numpy(test_bias)
            ).numpy()

        ort_inputs = {
            "feat_u": test_u,
            "feat_v": test_v,
            "bias_uv": test_bias
        }
        ort_prob = session.run(["interaction_prob"], ort_inputs)[0]

        max_abs_diff = float(np.max(np.abs(torch_prob - ort_prob)))
        print(f"Maximum absolute difference (PyTorch vs ONNX Runtime): {max_abs_diff:.8e}")
        assert max_abs_diff < 1e-5, f"Numerical discrepancy exceeds tolerance: {max_abs_diff}"
        print("[SUCCESS] Strict numerical parity verified (tolerance < 1e-5)!")

    except ImportError:
        print("onnxruntime not installed. Skipping numerical parity test.")

    return full_out_path


def main():
    parser = argparse.ArgumentParser(description="Export GG-MHAN v3 to ONNX")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/v3_real_ddi/ggmhan_v3_best.pt")
    parser.add_argument("--output", type=str, default="checkpoints/v3_real_ddi/ggmhan_v3.onnx")
    args = parser.parse_args()

    export_ggmhan_v3_to_onnx(args.checkpoint, args.output)


if __name__ == "__main__":
    main()

