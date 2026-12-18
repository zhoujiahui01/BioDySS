#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ELEMENTS = {"H": 1, "C": 2, "N": 3, "O": 4, "S": 5, "P": 6, "F": 7,
            "CL": 8, "BR": 9, "I": 10, "MG": 11, "ZN": 12, "FE": 13}


def graph_from_pdb(path):
    positions, elements = [], []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            element = line[76:78].strip().upper() or line[12:16].strip()[0].upper()
            if element != "H":
                positions.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                elements.append(ELEMENTS.get(element, 0))
    if not positions:
        raise ValueError(f"No heavy atoms in {path}")
    return np.asarray(positions, dtype=np.float32), np.asarray(elements, dtype=np.int16)


def main():
    parser = argparse.ArgumentParser(description="Write fixed-shape SE(3) ensemble graph inputs.")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--max-atoms", type=int, default=2048)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = Path(args.input_dir) if args.input_dir else root / "data" / "activesite"
    output = Path(args.output_dir) if args.output_dir else root / "outputs" / "3D_embeddings"
    output.mkdir(parents=True, exist_ok=True)
    with Path(args.input_csv).open(encoding="utf-8-sig", newline="") as handle:
        samples = [r["Items"].strip() for r in csv.DictReader(handle) if r.get("Items", "").strip()]
    manifest = {}
    for sample in samples:
        frames = sorted((source / sample).glob("*.pdb"))
        if not frames:
            raise FileNotFoundError(f"No extracted models for {sample}")
        if len(frames) > args.max_frames:
            raise ValueError(f"{sample} has {len(frames)} frames; increase --max-frames.")
        positions = np.zeros((args.max_frames, args.max_atoms, 3), dtype=np.float32)
        atom_types = np.zeros((args.max_frames, args.max_atoms), dtype=np.int16)
        atom_mask = np.zeros((args.max_frames, args.max_atoms), dtype=bool)
        for index, frame in enumerate(frames):
            coords, atoms = graph_from_pdb(frame)
            if len(atoms) > args.max_atoms:
                raise ValueError(f"{frame} has {len(atoms)} heavy atoms; increase --max-atoms.")
            positions[index, :len(atoms)], atom_types[index, :len(atoms)], atom_mask[index, :len(atoms)] = coords, atoms, True
        np.savez_compressed(output / f"{sample}_se3.npz", positions=positions, atom_types=atom_types, atom_mask=atom_mask)
        manifest[sample] = {"n_frames": len(frames), "max_frames": args.max_frames, "max_atoms": args.max_atoms,
                            "tensor_shapes": {"positions": list(positions.shape), "atom_types": list(atom_types.shape)}}
    (output / "se3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[INFO] Wrote {len(samples)} fixed-shape SE(3) input file(s) to {output}")


if __name__ == "__main__":
    main()
