# SVD Digit Classifier

Handwritten digit classifier (0–9) using **Singular Value Decomposition (SVD)**, applied to the [USPS dataset](https://www.kaggle.com/datasets/bistaumanga/usps-dataset).

No neural networks — just linear algebra.

---

## How it works

Each digit class is represented by a **reduced orthonormal subspace** built from the left singular vectors of its training image matrix.

```
Training images for digit d  →  SVD  →  U_d  (keep top-k columns)
```

A tolerance parameter controls how much singular-value energy is retained, which determines `k` (the subspace dimension).

**Classification:** for a new image vector `x`, compute the projection distance to each subspace:

```
distance(x, U_d) = ‖x − U_d Uᵈ ᵀ x‖₂
```

The predicted digit is the class whose subspace is closest to `x`.

---

## Dataset

| Property | Value |
|---|---|
| Source | USPS handwritten digits |
| Image size | 16 × 16 pixels → 256 features |
| Pixel range | [−1, 1] |
| Classes | 0 – 9 |

The CSV file is space-delimited with no header. First column is the label, remaining 256 columns are pixel values.

---

## Requirements

- Python ≥ 3.11
- See [`requirements.txt`](requirements.txt)

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# Basic run (Data.csv in the current directory)
python digit_classifier.py

# Custom data path and no interactive plot
python digit_classifier.py --data path/to/Data.csv --no-plot

# Evaluate only specific tolerance values
python digit_classifier.py --tolerances 0.5 0.6 0.7 0.8

# Full options
python digit_classifier.py --help
```

### CLI arguments

| Argument | Default | Description |
|---|---|---|
| `--data` | `Data.csv` | Path to the dataset file |
| `--train-frac` | `0.6` | Fraction of data for training |
| `--val-frac` | `0.2` | Fraction of data for validation |
| `--seed` | `42` | Random seed for reproducible splits |
| `--tolerances` | `0.1 … 0.9` | Tolerance values to evaluate |
| `--no-plot` | `False` | Skip the tolerance-curve plot |

---

## Project structure

```
svd-digit-classifier/
├── digit_classifier.py   # Main script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key design decisions

### Why SVD?
SVD decomposes the class matrix into an optimal orthonormal basis. The top singular vectors capture the dominant visual patterns for each digit, forming a compact low-dimensional subspace.

### Projection distance
Because the columns of `U` are orthonormal by construction, the projection formula simplifies:

```
P = U (UᵀU)⁻¹ Uᵀ  →  P = U Uᵀ     (since UᵀU = I)
```

This avoids a matrix inversion, making classification faster and numerically stable.

### Tolerance
The tolerance controls the energy-retention threshold. The optimal value is selected on the validation set before testing, preventing data leakage.

---

## Results

Typical accuracy on the USPS dataset with default settings:

| Split | Accuracy |
|---|---|
| Validation (best tolerance) | ~93–95% |
| Test | ~92–94% |

Results vary slightly with random seed.

---

## License

MIT
