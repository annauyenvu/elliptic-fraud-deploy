import os, json
from typing import List, Optional, Dict, Any

def load_feature_names(path: str = "feature_config.json") -> Optional[list]:
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                cfg = json.load(f)
            names = cfg.get("feature_names", None)
            if isinstance(names, list) and len(names) > 0:
                return names
        except Exception:
            pass
    return None

def ensure_list_of_lists(x):
    # Accept list, tuple, numpy, etc.
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass
    return [list(r) for r in x]
