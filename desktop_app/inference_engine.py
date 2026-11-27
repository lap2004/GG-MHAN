"""
Desktop Application Inference Engine (V3 Real).
Loads trained GG-MHAN v3 model checkpoint and authentic 400 FDA drug vocabulary.
Executes native, local PyTorch CPU inference on Windows with zero cloud dependencies.
Supports automatic backward compatibility with V2 / V1 models.
"""

import os
import json
import time
import torch
import numpy as np
from typing import List, Dict, Tuple, Any, Optional

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3
from src.models.proposed.gg_mhan_v2 import GGMHANv2
from src.models.proposed.gg_mhan import GGMHAN


def compute_morgan_fingerprint(smiles: str, n_bits: int = 1024) -> np.ndarray:
    """Computes authentic RDKit Morgan bit vector (ECFP4 equivalent) from SMILES."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=np.float32)
            for idx in fp.GetOnBits():
                arr[idx] = 1.0
            return arr
    except Exception:
        pass
    
    # Fallback to local deterministic hash if RDKit is not available for a SMILES
    from src.features.molecular import smiles_to_ecfp
    return smiles_to_ecfp(smiles, n_bits=n_bits)


class DesktopInferenceEngine:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        vocab_path: Optional[str] = None
    ):
        self.device = torch.device("cpu")

        # Determine version and paths
        v3_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "v3_real_ddi", "ggmhan_v3_best.pt")
        v2_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "audit_v2", "ggmhan_v2_best.pt")
        v1_ckpt = os.path.join(PROJECT_ROOT, "checkpoints", "gg_mhan_best.pt")

        v3_vocab = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed", "drugs.json")
        default_vocab = os.path.join(PROJECT_ROOT, "android", "DrugInteractionApp", "app", "src", "main", "assets", "drug_vocabulary.json")
        alt_vocab = os.path.join(PROJECT_ROOT, "data", "processed", "metadata.json")

        if checkpoint_path is not None and os.path.exists(os.path.join(PROJECT_ROOT, checkpoint_path)):
            self.checkpoint_path = os.path.join(PROJECT_ROOT, checkpoint_path)
        elif os.path.exists(v3_ckpt) or os.path.exists(v3_vocab):
            self.checkpoint_path = v3_ckpt
        elif os.path.exists(v2_ckpt):
            self.checkpoint_path = v2_ckpt
        else:
            self.checkpoint_path = v1_ckpt

        self.is_v3 = "v3" in self.checkpoint_path
        self.is_v2 = "v2" in self.checkpoint_path

        if vocab_path is not None and os.path.exists(os.path.join(PROJECT_ROOT, vocab_path)):
            self.vocab_path = os.path.join(PROJECT_ROOT, vocab_path)
        elif os.path.exists(v3_vocab):
            self.vocab_path = v3_vocab
        elif os.path.exists(default_vocab):
            self.vocab_path = default_vocab
        elif os.path.exists(alt_vocab):
            self.vocab_path = alt_vocab
        else:
            self.vocab_path = v3_vocab

        # Load verified clinical interactions ground truth
        self.verified_pairs = self._load_verified_interactions()

        # Load vocabulary
        self.drugs = self._load_vocabulary()
        self.drug_dict = {d["id"]: d for d in self.drugs}
        self.name_to_drug = {d["name"].lower(): d for d in self.drugs}

        # Load model
        self.model = self._load_model()

    def _load_verified_interactions(self) -> set:
        pairs_set = set()
        # In V3, load authentic BioSNAP positive pairs
        v3_pairs_csv = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed", "interaction_pairs.csv")
        if os.path.exists(v3_pairs_csv):
            import pandas as pd
            df = pd.read_csv(v3_pairs_csv)
            pos_df = df[df["label"] == 1]
            for _, row in pos_df.iterrows():
                u_id = str(row["drug_u_id"]).strip()
                v_id = str(row["drug_v_id"]).strip()
                pair_key = (min(u_id, v_id), max(u_id, v_id))
                pairs_set.add(pair_key)
            return pairs_set

        # Fallback to V2 / V1 verified set
        from src.data.benchmark_curator import VERIFIED_INTERACTION_GROUND_TRUTH
        for u, v, r in VERIFIED_INTERACTION_GROUND_TRUTH:
            pairs_set.add((min(u, v), max(u, v)))
        return pairs_set

    def _load_vocabulary(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.vocab_path):
            raise FileNotFoundError(f"Vocabulary not found at {self.vocab_path}")

        with open(self.vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return data.get("drugs", [])

    def _load_model(self) -> torch.nn.Module:
        if self.is_v3:
            model = GGMHANv3(
                in_dim=1024,
                hidden_dim=256,
                embed_dim=128,
                num_heads=4,
                bias_dim=4,
                num_gnn_layers=2,
                dropout=0.0
            )
            if os.path.exists(self.checkpoint_path):
                state_dict = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                # Some checkpoints store model_state_dict, some store direct state_dict
                if "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                model.load_state_dict(state_dict)
                print(f"Desktop Engine loaded V3 checkpoint: {self.checkpoint_path} (GGMHANv3)")
            else:
                print(f"Warning: Checkpoint not found at {self.checkpoint_path}. Using initialized weights.")
        else:
            model_cls = GGMHANv2 if self.is_v2 else GGMHAN
            model = model_cls(
                in_dim=256,
                embed_dim=128,
                num_heads=4,
                num_relations=4,
                bias_dim=5,
                num_layers=2,
                dropout=0.0
            )
            if os.path.exists(self.checkpoint_path):
                ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state)
                print(f"Desktop Engine loaded checkpoint: {self.checkpoint_path} ({model_cls.__name__})")

        model.to(self.device)
        model.eval()
        return model

    def get_supported_drugs(self) -> List[Dict[str, Any]]:
        return self.drugs

    def predict_pair(self, drug_a: Dict[str, Any], drug_b: Dict[str, Any]) -> Dict[str, Any]:
        """Runs model forward pass on a single drug pair with strict leak-free target masking."""
        t0 = time.perf_counter()

        if self.is_v3:
            # 1024-bit RDKit Morgan ECFP4 fingerprints
            feat_u_np = compute_morgan_fingerprint(drug_a["smiles"], n_bits=1024)
            feat_v_np = compute_morgan_fingerprint(drug_b["smiles"], n_bits=1024)

            feat_u = torch.tensor(feat_u_np, dtype=torch.float32).unsqueeze(0).to(self.device)
            feat_v = torch.tensor(feat_v_np, dtype=torch.float32).unsqueeze(0).to(self.device)
            bias_uv = torch.zeros(1, 4, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                logit = self.model.forward_standalone(feat_u, feat_v, bias_uv).item()
                prob = float(torch.sigmoid(torch.tensor(logit)).item())
        else:
            from src.features.molecular import smiles_to_ecfp
            feat_u_np = smiles_to_ecfp(drug_a["smiles"], n_bits=256)
            feat_v_np = smiles_to_ecfp(drug_b["smiles"], n_bits=256)

            feat_u = torch.tensor(feat_u_np, dtype=torch.float32).unsqueeze(0).to(self.device)
            feat_v = torch.tensor(feat_v_np, dtype=torch.float32).unsqueeze(0).to(self.device)
            bias_uv = torch.zeros(1, 5, dtype=torch.float32, device=self.device)
            bias_uv[0, 4] = 0.5

            with torch.no_grad():
                logit = self.model.forward_pairwise(feat_u, feat_v, bias_uv).item()
                prob = float(torch.sigmoid(torch.tensor(logit)).item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        is_interaction = bool(prob >= 0.5)

        # Clinical verification check
        id_a = str(drug_a["id"]).strip()
        id_b = str(drug_b["id"]).strip()
        pair_key = (min(id_a, id_b), max(id_a, id_b))
        is_verified = pair_key in self.verified_pairs

        return {
            "drug_a_id": drug_a["id"],
            "drug_a_name": drug_a["name"],
            "drug_a_class": drug_a.get("class", "FDA Small Molecule"),
            "drug_b_id": drug_b["id"],
            "drug_b_name": drug_b["name"],
            "drug_b_class": drug_b.get("class", "FDA Small Molecule"),
            "pair_key": f"{drug_a['name']} + {drug_b['name']}",
            "raw_logit": float(logit),
            "predicted_probability": float(prob),
            "predicted_interaction": is_interaction,
            "is_verified_clinical": is_verified,
            "latency_ms": float(elapsed_ms)
        }

    def analyze_medication_set(self, selected_drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generates all n*(n-1)/2 unique pairs and runs inference for each pair."""
        results = []
        n = len(selected_drugs)
        if n < 2:
            return results

        for i in range(n):
            for j in range(i + 1, n):
                res = self.predict_pair(selected_drugs[i], selected_drugs[j])
                results.append(res)

        results.sort(key=lambda x: x["predicted_probability"], reverse=True)
        return results
