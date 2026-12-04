#!/usr/bin/env python3
"""Extract one active-site PDB per model from single- or multi-model PDB files."""

import argparse
from pathlib import Path

import pymol
from pymol import cmd


def residue_expression(specification: str) -> str:
    """Convert ``A:123,B:45`` (or ``123``) into a PyMOL selection."""
    terms = []
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            chain, resi = (part.strip() for part in item.split(":", 1))
            if not chain or not resi:
                raise ValueError(f"Invalid key-residue specification: {item!r}")
            terms.append(f"(chain {chain} and resi {resi})")
        else:
            terms.append(f"(resi {item})")
    if not terms:
        raise ValueError("--key-residues must contain at least one residue")
    return " or ".join(terms)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract active sites around a substrate and catalytic residues from every PDB model."
    )
    parser.add_argument("--substrate-selection", required=True,
                        help='PyMOL selection, e.g. "resn NAD+" or "chain Z and resi 501".')
    parser.add_argument("--key-residues", required=True,
                        help='Comma-separated catalytic residues, e.g. "A:45,A:88,B:12".')
    parser.add_argument("--radius", type=float, default=10.0,
                        help="Keep protein residues within this distance (Å) of either anchor (default: 10).")
    parser.add_argument("--structures-dir", default=None, help="Defaults to data/structures.")
    parser.add_argument("--output-dir", default=None, help="Defaults to data/activesite.")
    parser.add_argument("--align", action="store_true",
                        help="Align each input structure's first model to the first input structure.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.radius <= 0:
        raise ValueError("--radius must be positive")

    root = Path(__file__).resolve().parents[1]
    struct_dir = Path(args.structures_dir) if args.structures_dir else root / "data" / "structures"
    active_dir = Path(args.output_dir) if args.output_dir else root / "data" / "activesite"
    active_dir.mkdir(parents=True, exist_ok=True)
    pdb_files = sorted(struct_dir.glob("*.pdb"))
    if not pdb_files:
        raise RuntimeError(f"No PDB files found in {struct_dir}")

    key_expr = residue_expression(args.key_residues)
    pymol.finish_launching(["pymol", "-cq"])
    try:
        if args.align:
            cmd.load(str(pdb_files[0]), "reference")
        for index, pdb_file in enumerate(pdb_files, start=1):
            # A numeric object name avoids PyMOL selection parsing issues with
            # user-provided file stems containing '-' or other punctuation.
            object_name = f"structure_{index}"
            cmd.load(str(pdb_file), object_name)
            if args.align and pdb_file != pdb_files[0]:
                cmd.align(f"{object_name} and state 1", "reference and state 1")

            sample_dir = active_dir / pdb_file.stem
            sample_dir.mkdir(parents=True, exist_ok=True)
            n_states = cmd.count_states(object_name)
            print(f"[INFO] {pdb_file.name}: extracting {n_states} model(s)")
            for state in range(1, n_states + 1):
                anchors = (f"({object_name} and state {state} and "
                           f"(({args.substrate_selection}) or ({key_expr})))")
                nearby_protein = (f"byres (({object_name} and state {state} and polymer.protein) "
                                  f"within {args.radius} of {anchors})")
                selection = f"({anchors}) or ({nearby_protein})"
                if cmd.count_atoms(selection) == 0:
                    raise RuntimeError(f"{pdb_file.name} model {state}: active-site selection is empty. "
                                       "Check --substrate-selection and --key-residues.")
                cmd.save(str(sample_dir / f"model_{state:04d}.pdb"), selection, state=state)
            cmd.delete(object_name)
    finally:
        cmd.quit()
    print(f"[INFO] Active-site models written to {active_dir}")


if __name__ == "__main__":
    main()
