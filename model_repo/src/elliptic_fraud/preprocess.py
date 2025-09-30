from typing import Dict, Any, Tuple, Optional
import torch
from .utils import load_feature_names

def _features_dict_to_tensor(features: Dict[str, float], feature_names: Optional[list]) -> torch.Tensor:
    if feature_names:
        keys = feature_names
    else:
        keys = sorted(features.keys())
    x = torch.tensor([float(features[k]) for k in keys], dtype=torch.float32).unsqueeze(0)  # [1,F]
    return x

def parse_inputs(inputs: Dict[str, Any], feature_names: Optional[list] = None):
    """Parse payload into (mode, x, edge_index or None).
    Supported schemas:
    (A) Node mode:
        { "features": { "f1": val, "f2": val, ... } }
    (B) Graph mode:
        { "x": [[...], ...], "edge_index": [[src...],[dst...]] }
    Returns:
        mode: "node" | "graph"
        x: torch.FloatTensor [1,F] (node) or [N,F] (graph)
        edge_index: torch.LongTensor [2,E] or None
        used_feature_order: list[str] or None
    """
    if "x" in inputs and "edge_index" in inputs:
        # Graph mode
        x = torch.tensor(inputs["x"], dtype=torch.float32)
        edge_index = torch.tensor(inputs["edge_index"], dtype=torch.long)
        return "graph", x, edge_index, None

    feats = inputs.get("features", None)
    if isinstance(feats, dict) and len(feats) > 0:
        x = _features_dict_to_tensor(feats, feature_names)
        return "node", x, None, (feature_names if feature_names else sorted(feats.keys()))

    raise ValueError("Invalid payload. Expect either {'features': {...}} or {'x': [...], 'edge_index': [[...],[...]]}")
