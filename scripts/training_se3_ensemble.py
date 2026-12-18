#!/usr/bin/env python3
"""End-to-end SE(3)-equivariant ensemble training for BioStrucTag-2.

This optional path reads the per-model active-site PDBs directly.  It keeps
per-conformer graphs until attention pooling, unlike the voxel workflow which
stores an already pooled tensor.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ELEMENTS = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5, "P": 6, "F": 7,
            "CL": 8, "BR": 9, "I": 10, "MG": 11, "ZN": 12, "FE": 13}


def read_pdb_graph(path):
    positions, elements = [], []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            element = line[76:78].strip().upper() or line[12:16].strip()[0].upper()
            if element != "H":  # hydrogen-free graphs reduce cost and are standard for protein GNNs
                positions.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                elements.append(ELEMENTS.get(element, 0))
    if not positions:
        raise ValueError(f"No heavy atoms found in {path}")
    return torch.tensor(positions, dtype=torch.float32), torch.tensor(elements, dtype=torch.long)


class SE3FrameEncoder(nn.Module):
    """Small SE(3)-equivariant message-passing encoder.

    Scalar channels are invariant; vector channels transform with rotations.
    Relative vectors drive messages, and vector norms form the invariant readout.
    """
    def __init__(self, hidden=128, layers=3, cutoff=6.0):
        super().__init__()
        self.cutoff, self.hidden = cutoff, hidden
        self.atom_embedding = nn.Embedding(len(ELEMENTS) + 1, hidden)
        self.radial = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.message = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 3, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.update = nn.ModuleList([nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, pos, atom_types):
        scalar = self.atom_embedding(atom_types)
        vector = torch.zeros((len(pos), self.hidden, 3), device=pos.device)
        rel = pos[None, :, :] - pos[:, None, :]
        dist = torch.linalg.vector_norm(rel, dim=-1)
        edge = (dist > 1e-4) & (dist <= self.cutoff)
        src, dst = edge.nonzero(as_tuple=True)
        if len(src) == 0:
            raise ValueError("No atom pairs within --cutoff; increase the cutoff.")
        direction = rel[src, dst] / dist[src, dst, None]
        radial = self.radial(dist[src, dst, None])
        for message_layer, update_layer in zip(self.message, self.update):
            message = message_layer(torch.cat((scalar[src], scalar[dst], radial), dim=-1))
            aggregate = torch.zeros_like(scalar).index_add(0, src, message)
            vector = vector + torch.zeros_like(vector).index_add(0, src, message.unsqueeze(-1) * direction.unsqueeze(1))
            scalar = scalar + update_layer(torch.cat((scalar, aggregate), dim=-1))
        return self.readout(torch.cat((scalar.mean(0), torch.linalg.vector_norm(vector, dim=-1).mean(0)), dim=-1))


class EnsembleRegressor(nn.Module):
    def __init__(self, seq_dim, hidden, pooling, fusion, cutoff):
        super().__init__()
        self.encoder = SE3FrameEncoder(hidden=hidden, cutoff=cutoff)
        self.pooling, self.fusion = pooling, fusion
        self.sequence = nn.Linear(seq_dim, hidden)
        self.attention = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.cross_attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.regressor = nn.Sequential(nn.Linear(hidden * 2 if fusion == "concat" else hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, frames, sequence):
        embeddings = torch.stack([self.encoder(pos, kinds) for pos, kinds in frames])
        if self.pooling == "mean":
            structure = embeddings.mean(0)
        elif self.pooling == "max":
            structure = embeddings.max(0).values
        else:
            weights = torch.softmax(self.attention(embeddings).squeeze(-1), dim=0)
            structure = (weights[:, None] * embeddings).sum(0)
        seq = self.sequence(sequence).unsqueeze(0).unsqueeze(0)
        struct = structure.unsqueeze(0).unsqueeze(0)
        if self.fusion == "cross-attention":
            fused, _ = self.cross_attention(seq, struct, struct)
            return self.regressor(fused.squeeze(0)).squeeze(-1)
        return self.regressor(torch.cat((seq.squeeze(0), struct.squeeze(0)), dim=-1)).squeeze(-1)


def load_examples(root, label):
    table = pd.read_csv(root / "data" / "mutations.csv")
    seq_dir, active_dir = root / "outputs" / "1D_embeddings", root / "data" / "activesite"
    examples = []
    for _, row in table.iterrows():
        mutation = str(row["Mutations"]).replace("/", "_")
        seq_file = seq_dir / f"{mutation}.pt"
        candidates = [active_dir / f"mutant_{mutation}", active_dir / mutation]
        frame_dir = next((p for p in candidates if p.is_dir()), None)
        if not seq_file.exists() or frame_dir is None:
            print(f"[WARNING] Skipping {mutation}: missing sequence embedding or active-site frames")
            continue
        frames = [read_pdb_graph(path) for path in sorted(frame_dir.glob("*.pdb"))]
        if frames:
            examples.append((torch.load(seq_file, map_location="cpu")["embedding"].float(), frames, float(row[label]), mutation))
    if not examples:
        raise RuntimeError("No matched examples found.")
    return examples


def evaluate(model, examples):
    model.eval(); losses = []
    with torch.no_grad():
        for sequence, frames, target, _ in examples:
            frames = [(p.to(DEVICE), a.to(DEVICE)) for p, a in frames]
            prediction = model(frames, sequence.to(DEVICE))
            losses.append((prediction.item() - target) ** 2)
    return float(np.mean(losses)) ** 0.5


def main():
    parser = argparse.ArgumentParser(description="Train the optional SE(3) ensemble model end-to-end.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--ensemble-pooling", choices=("attention", "mean", "max"), default="attention")
    parser.add_argument("--fusion", choices=("cross-attention", "concat"), default="cross-attention")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    examples = load_examples(root, args.label)
    train, valid = train_test_split(examples, test_size=0.2, random_state=42)
    model = EnsembleRegressor(len(examples[0][0]), args.hidden_dim, args.ensemble_pooling, args.fusion, args.cutoff).to(DEVICE)
    optimiser, loss_fn = torch.optim.Adam(model.parameters(), lr=args.lr), nn.MSELoss()
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0
        for sequence, frames, target, _ in train:
            frames = [(p.to(DEVICE), a.to(DEVICE)) for p, a in frames]
            loss = loss_fn(model(frames, sequence.to(DEVICE)), torch.tensor([target], device=DEVICE))
            optimiser.zero_grad(); loss.backward(); optimiser.step(); total += loss.item()
        print(f"Epoch {epoch}/{args.epochs} train_mse={total / len(train):.4f} val_rmse={evaluate(model, valid):.4f}")
    out = root / "models" / "se3_ensemble_model.pt"; out.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "args": vars(args), "sequence_dim": len(examples[0][0])}, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
