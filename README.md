# BioStrucTag-2

BioStrucTag-2 extends BioStrucTag input from single structural snapshots to **conformational ensembles**.

## Dependencies

This package is tested with Python 3.10.16 and CUDA 12.8 on Ubuntu 22.04.

- Python 3.10 
- PyTorch 2.6.0 
- Transformers 4.51.3 
- pyuul 0.4.2 
- scikit-learn 1.6.1 
- pandas 2.2.3 
- numpy 1.26.4 
- tensorflow 2.18.0 
- joblib 1.4.2 
- tqdm 4.67.1 

## Quick start

Use the pre-prepared ensemble PDB file `example/mutant_E144F.pdb`, where the PDB file corresponds to a specific variant. The filenames should follow the format `mutant_{mutation name}.pdb` to match the mutation name.

Run the command below to extract the active site from the PDB ensemble and generate fixed-size 3D embeddings. If an `example/mutant_E144F.csv` file is also provided, the script will additionally generate 1D ESM embeddings.

```bash
python scripts/prepare_ensemble_embeddings.py \
  --structures-dir example/ensemble_complex_pdb \
  --substrate-selection "resn MOL" \
  --key-residues "A:142,A:155" \
  --radius 10 \
  --spatial-size 32 \
  --pooling mean \
  --save-frame-embeddings
```
If you only want to generate 3D embeddings, please include `--skip-1d`.

Outputs are located at:

```text
data/activesite/<variant>/                            # Pocket structure for each conformation
outputs/3D_embeddings/<variant>_activesite_voxel.npy  # Merged 3D embedding
outputs/1D_embeddings/                                # If sequences.csv is provided
```

## Training Workflow

### 1. Preparing the Ensemble Structures

In this case study, the ensemble structures are generated from Amber molecular dynamics (MD) trajectories. The `cpptraj` tool is used to export these as multi-model PDB files—suitable for visualization—which are then stored in the `data/structures/` directory. Each PDB file represents a specific protein variant to be modeled and may contain multiple conformations.

BioStrucTag-2 is not restricted to any specific source for these ensembles; they can also be derived from other MD software, alternative conformational sampling methods, or structural prediction models.

Additionally, prepare a `data/mutations.csv` file containing a `Mutations` column and the target label column(s) for prediction, and place the wild-type sequence in `data/wildtype.fasta`.


### 2. Extracting Active Sites for an Ensemble

Define the active site using a PyMOL selection expression for the substrate and key catalytic residues. For example:

```bash
python scripts/active_site_extract.py \
--substrate-selection "resn MOL" \
--key-residues "A:142,A:155" \
--radius 10
```

The `--substrate-selection` argument accepts a PyMOL selection expression;

The `--key-residues` argument takes a comma-separated list of residue identifiers—for example, `A:142,A:155` refers to residues 142 and 155 on chain A. If no chain is specified, the tool will match the corresponding residue numbers across all chains; 

The `--radius 10` parameter retains all protein residues located within 10 Å of the substrate or the key residues, while ensuring that the substrate and the key residues themselves are always included.


### 3. Generating 1D and 3D Embeddings

First, generate sequences based on the mutation table:

```bash
python scripts/genesequences_from_csv.py --input mutations.csv --fasta wildtype.fasta --output sequences.csv
```

Then, generate both structural and sequence embeddings:

```bash
python scripts/prepare_ensemble_embeddings.py \
--substrate-selection "resn MOL" \
--key-residues "A:142,A:155" \
--spatial-size 32 \
--pooling mean \
--save-frame-embeddings
```

Common options:

- `--spatial-size 32`: Crops or zero-pads each frame (voxel grid) to a size of `32 × 32 × 32`, ensuring all samples are compatible with the same training framework. The same value must be used for both training and subsequent predictions.
- `--pooling mean`: Computes the element-wise mean across all conformations for a given sample, resulting in a fixed-size 3D embedding. Alternatively, `max` can be used to take the element-wise maximum.
- `--save-frame-embeddings`: Saves the individual, unaggregated frame-level tensors for inspection; only the aggregated `.npy` files are used for training.


### 4. Training

```bash
python scripts/training.py --label <LABEL_COLUMN>
```

Replace `<LABEL_COLUMN>` with the name of the target property column from `data/mutations.csv`. The model files will be saved to the `models/` directory.


## Directory Structure

```text
BioStrucTag-2/
├─ data/
│  ├─ structures/                  # PDB files of complex ensembles for training
│  ├─ activesite/<variant>/         # Active sites extracted for each conformation
│  ├─ mutations.csv
│  └─ wildtype.fasta
├─ example/
│  └─ ensemble_complex_pdb/         # Location for ensemble PDB files (for quick start)
├─ outputs/
│  ├─ sequences.csv
│  ├─ 1D_embeddings/
│  └─ 3D_embeddings/
│     └─ ensemble_manifest.json
├─ models/
└─ scripts/
└─ prepare_ensemble_embeddings.py
```
