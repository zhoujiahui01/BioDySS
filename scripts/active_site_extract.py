#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import pymol
from pymol import cmd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Active site extraction"
    )
    parser.add_argument("--substrate-selection", required=True,
                        help='PyMOL selection')
    parser.add_argument("--radius", type=float, default=10.0,
                        help="Keep protein residues within this distance of substrate (default: 10 angstroms).")
    parser.add_argument("--structures-dir", default=None, help="Defaults to data/structures.")
    parser.add_argument("--input-csv", default=None,
                        help="Only PDB files whose stems match its items column are processed.")
    parser.add_argument("--output-dir", default=None, help="Defaults to data/activesite.")
    parser.add_argument("--log-file", default=None, help="Defaults to data/activesite/active_site_extraction_log.json.")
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
    if args.input_csv:
        with Path(args.input_csv).open(encoding="utf-8-sig", newline="") as handle:
            requested = {row.get("Items", "").strip() for row in csv.DictReader(handle)}
        requested.discard("")
        missing = requested - {pdb.stem for pdb in pdb_files}
        if missing:
            raise FileNotFoundError(f"PDB file(s) listed in {args.input_csv} were not found: {sorted(missing)}")
        pdb_files = [pdb for pdb in pdb_files if pdb.stem in requested]
    if not pdb_files:
        raise RuntimeError(f"No PDB files found in {struct_dir}")

    extraction_log = {"parameters": {"substrate_selection": args.substrate_selection,
                                      "radius_angstrom": args.radius, "structures_dir": str(struct_dir),
                                      "input_csv": str(args.input_csv) if args.input_csv else None,
                                      "align": args.align},
                      "csv_item_count": len(pdb_files), "pdb_count": len(pdb_files), "pdbs": []}
    pymol.finish_launching(["pymol", "-cq"])
    try:
        if args.align:
            cmd.load(str(pdb_files[0]), "reference")
        for index, pdb_file in enumerate(pdb_files, start=1):
            object_name = f"structure_{index}"
            cmd.load(str(pdb_file), object_name)
            if args.align and pdb_file != pdb_files[0]:
                cmd.align(f"{object_name} and state 1", "reference and state 1")

            sample_dir = active_dir / pdb_file.stem
            sample_dir.mkdir(parents=True, exist_ok=True)
            n_states = cmd.count_states(object_name)
            print(f"[INFO] {pdb_file.name}: extracting {n_states} model(s)")
            pdb_log = {"pdb": pdb_file.name, "n_frames": n_states, "frames": []}
            for state in range(1, n_states + 1):
                anchors = f"({object_name} and state {state} and ({args.substrate_selection}))"
                nearby_protein = (f"byres (({object_name} and state {state} and polymer.protein) "
                                  f"within {args.radius} of {anchors})")
                selection = f"({anchors}) or ({nearby_protein})"
                model = cmd.get_model(selection, state=state)
                if not model.atom:
                    raise RuntimeError(f"{pdb_file.name} model {state}: active-site selection is empty. "
                                       "Check --substrate-selection.")
                residues = []
                for atom in model.atom:
                    identifier = f"{atom.chain or '_'}:{atom.resn}{atom.resi}"
                    if identifier not in residues:
                        residues.append(identifier)
                output_file = sample_dir / f"model_{state:04d}.pdb"
                cmd.save(str(output_file), selection, state=state)
                pdb_log["frames"].append({"frame": state, "output": str(output_file),
                                          "residues": residues, "atom_count": len(model.atom)})
            extraction_log["pdbs"].append(pdb_log)
            cmd.delete(object_name)
    finally:
        cmd.quit()
    log_file = Path(args.log_file) if args.log_file else active_dir / "active_site_extraction_log.json"
    log_file.write_text(json.dumps(extraction_log, indent=2), encoding="utf-8")
    print(f"[INFO] Active-site models written to {active_dir}")
    print(f"[INFO] Extraction log written to {log_file}")


if __name__ == "__main__":
    main()
