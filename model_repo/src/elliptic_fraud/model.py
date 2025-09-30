from typing import Optional
import torch
import torch.nn as nn

try:
    from torch_geometric.nn import SAGEConv
    _HAS_PYG = True
except Exception:
    _HAS_PYG = False


class MLPClassifier(nn.Module):
    def __init__(self, in_features: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        # x: [N, F]
        logits = self.net(x).squeeze(-1)
        return logits


if _HAS_PYG:
    class GraphSAGEClassifier(nn.Module):
        def __init__(self, in_features: int, hidden: int = 128, layers: int = 2, dropout: float = 0.1):
            super().__init__()
            self.convs = nn.ModuleList()
            self.acts = nn.ModuleList()
            self.drops = nn.ModuleList()
            last = in_features
            for _ in range(layers):
                self.convs.append(SAGEConv(last, hidden))
                self.acts.append(nn.ReLU())
                self.drops.append(nn.Dropout(dropout))
                last = hidden
            self.head = nn.Linear(hidden, 1)

        def forward(self, x, edge_index):
            for conv, act, drop in zip(self.convs, self.acts, self.drops):
                x = conv(x, edge_index)
                x = act(x)
                x = drop(x)
            logits = self.head(x).squeeze(-1)
            return logits
else:
    GraphSAGEClassifier = None  # type: ignore
