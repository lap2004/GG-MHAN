import unittest
import os
import torch
from src.export.export_onnx import export_ggmhan_to_onnx


class TestExport(unittest.TestCase):
    def test_onnx_export(self):
        output_onnx = "tests/test_model.onnx"
        if os.path.exists(output_onnx):
            os.remove(output_onnx)

        export_path = export_ggmhan_to_onnx(
            checkpoint_path="non_existent_dummy.pt",
            output_path=output_onnx,
            in_dim=128,
            bias_dim=5,
            embed_dim=64,
            num_heads=2,
            num_relations=4,
            metadata_json_path="tests/dummy_meta.json"
        )

        self.assertTrue(os.path.exists(output_onnx))
        file_size = os.path.getsize(output_onnx)
        self.assertGreater(file_size, 1000)

        # Cleanup
        if os.path.exists(output_onnx):
            os.remove(output_onnx)


if __name__ == "__main__":
    unittest.main()

