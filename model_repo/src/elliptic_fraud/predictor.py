from typing import Dict, Any, Optional, Tuple
import os, torch
import torch.nn.functional as F

from .model import MLPClassifier, GraphSAGEClassifier
from .preprocess import parse_inputs
from .utils import load_feature_names

class FraudPredictor:
    def __init__(self, default_in_features: int = 4, model_type: str = "mlp", ckpt_path: Optional[str] = None):
        self.model_type = model_type.lower()
        self.ckpt_path = ckpt_path
        self.feature_names = load_feature_names()  # may be None
        self.model = None
        self.in_features = default_in_features

        # lazily build model on first call if we need graph F from payload
        if self.model_type == "mlp":
            self.model = MLPClassifier(self.in_features, hidden=128)
        elif self.model_type == "graphsage" and GraphSAGEClassifier is not None:
            self.model = GraphSAGEClassifier(self.in_features, hidden=128, layers=2, dropout=0.1)
        else:
            self.model = MLPClassifier(self.in_features, hidden=128)

        self._maybe_load_ckpt()

    def _maybe_load_ckpt(self):
        if self.ckpt_path and os.path.exists(self.ckpt_path):
            state = torch.load(self.ckpt_path, map_location="cpu")
            sd = state.get("state_dict", state)
            # Strip potential Lightning prefixes
            pruned = {}
            for k, v in sd.items():
                k2 = k.replace("model.", "").replace("net.", "")
                pruned[k2] = v
            missing, unexpected = self.model.load_state_dict(pruned, strict=False)
            print(f"[FraudPredictor] Loaded weights. Missing={missing}, Unexpected={unexpected}")
        else:
            print("[FraudPredictor] No checkpoint provided or not found. Using randomly initialized weights.")

    def _rebuild_if_needed(self, in_features: int):
        # If incoming F differs, rebuild model and reload ckpt if provided
        if in_features != self.in_features:
            self.in_features = in_features
            if self.model_type == "graphsage" and GraphSAGEClassifier is not None:
                self.model = GraphSAGEClassifier(self.in_features, hidden=128, layers=2, dropout=0.1)
            else:
                self.model = MLPClassifier(self.in_features, hidden=128)
            self._maybe_load_ckpt()

    def predict(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        mode, x, edge_index, used_order = parse_inputs(inputs, self.feature_names)
        if mode == "graph":
            self._rebuild_if_needed(x.shape[-1])
            self.model.eval()
            with torch.no_grad():
                if hasattr(self.model, "forward") and edge_index is not None:
                    logits = self.model(x, edge_index)  # [N]
                else:
                    logits = self.model(x)  # fallback MLP
                probs = torch.sigmoid(logits).cpu().tolist()
            return {
                "mode": "graph",
                "num_nodes": len(probs),
                "prob_illicit": probs,
                "labels": ["illicit" if p >= 0.5 else "legit" for p in probs],
            }
        else:
            # node mode
            self._rebuild_if_needed(x.shape[-1])
            self.model.eval()
            with torch.no_grad():
                logits = self.model(x)  # [1]
                prob = torch.sigmoid(logits).item()
            return {
                "mode": "node",
                "feature_order": used_order,
                "prob_illicit": prob,
                "label": "illicit" if prob >= 0.5 else "legit",
            }
