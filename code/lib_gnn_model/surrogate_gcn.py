import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import inits


class AXWLayer(nn.Module):
    """One AXW layer: H = A_norm @ (X @ W) + b"""
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_dim, out_dim))
        self.b = nn.Parameter(torch.zeros(out_dim)) if bias else None

        inits.glorot(self.W)
        if self.b is not None:
            nn.init.zeros_(self.b)

    def forward(self, X: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        Z = X @ self.W
        H = A_norm.matmul(Z) 
        if self.b is not None:
            H = H + self.b
        return H


class SurrogateGCN(nn.Module):
    """Minimal 2-layer GCN with AXW and bias; log_softmax output."""
    def __init__(self, in_dim: int, hidden: int, num_classes: int,
                 bias: bool = True, dropout: float = 0.2):
        super().__init__()
        self.gcn1 = AXWLayer(in_dim, hidden, bias=bias)
        self.gcn2 = AXWLayer(hidden, num_classes, bias=bias)
        self.dropout = dropout

    def forward(self, X: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        H = self.gcn1(X, A_norm)
        H = F.relu(H)
        if self.dropout > 0:
            H = F.dropout(H, p=self.dropout, training=self.training)
        H = self.gcn2(H, A_norm)
        return F.log_softmax(H, dim=1)

    @staticmethod
    @torch.no_grad()
    def accuracy(logits, y, mask):
        pred = logits.argmax(dim=1)
        m = mask.bool()
        if m.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        return (pred[m] == y[m]).float().mean()

    def fit(self,
            X: torch.Tensor,
            A_norm: torch.Tensor,
            y: torch.Tensor,
            train_mask: torch.Tensor,
            test_mask: torch.Tensor,
            epochs: int = 100,
            lr: float = 0.05,
            weight_decay: float = 0.001,
            log_every: int = 1,
            logger=None,
            device=None):
        """
        Minimal full-batch training loop (no loaders).
        """
        device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.to(device)
        X, A_norm, y = X.to(device), A_norm.to(device), y.to(device)
        train_mask, test_mask = train_mask.to(device), test_mask.to(device)

        opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        for ep in range(1, epochs + 1):
            self.train()
            opt.zero_grad()
            out = self.forward(X, A_norm)
            loss = F.nll_loss(out[train_mask], y[train_mask])
            loss.backward()
            opt.step()

            if (ep % log_every == 0) or (ep == epochs):
                self.eval()
                with torch.no_grad():
                    out = self.forward(X, A_norm)
                    train_acc = self.accuracy(out, y, train_mask).item()
                    test_acc = self.accuracy(out, y, test_mask).item()
                    if logger is not None:
                        logger.info(f"Train: {train_acc:.4f}, Test: {test_acc:.4f}")
                    else:
                        print(f"Train: {train_acc:.4f}, Test: {test_acc:.4f}")
