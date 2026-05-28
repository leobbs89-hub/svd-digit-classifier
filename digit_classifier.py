"""
SVD-Based Handwritten Digit Classifier
=======================================
Classifies handwritten digits (0–9) using Singular Value Decomposition (SVD).

Each class is represented by a reduced orthonormal subspace built from SVD of
its training images. Classification is done by finding the subspace with the
smallest projection distance to the query image.

Dataset: USPS — 16×16 grayscale digit images (256 pixels), values in [-1, 1].
"""

import argparse
import logging
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

NUM_CLASSES = 10


# ---------------------------------------------------------------------------
# Core SVD functions
# ---------------------------------------------------------------------------

def build_subspace(X: np.ndarray, y: np.ndarray, digit: int, tolerance: float) -> np.ndarray:
    """Build a reduced orthonormal subspace for a given digit class.

    Uses SVD on the class matrix and retains the minimum number of left
    singular vectors whose cumulative singular values reach `tolerance * sum(S)`.

    Parameters
    ----------
    X : ndarray, shape (n_features, n_samples)
        Full training data matrix (column-per-sample).
    y : ndarray, shape (n_samples,)
        Class labels.
    digit : int
        Target digit class (0–9).
    tolerance : float
        Fraction of total singular-value energy to retain (0 < tolerance < 1).

    Returns
    -------
    U_red : ndarray, shape (n_features, k)
        Orthonormal basis of the reduced subspace.
    """
    X_class = X[:, y == digit]
    U, S, _ = np.linalg.svd(X_class, full_matrices=False)

    cumulative_ratio = np.cumsum(S) / S.sum()
    k = int(np.searchsorted(cumulative_ratio, tolerance)) + 1  # at least 1 vector
    return U[:, :k]


def projection_distance(x: np.ndarray, U: np.ndarray) -> float:
    """Compute the distance from vector `x` to the subspace spanned by `U`.

    Since U is orthonormal (columns from SVD), the projection simplifies to:
        P = U @ U.T          (no matrix inversion needed)
        d = ‖x − P x‖₂

    Parameters
    ----------
    x : ndarray, shape (n_features,)
        Query vector.
    U : ndarray, shape (n_features, k)
        Orthonormal basis matrix.

    Returns
    -------
    float
        Euclidean distance from `x` to its projection onto the subspace.
    """
    projection = U @ (U.T @ x)
    return float(np.linalg.norm(x - projection))


def build_all_subspaces(
    X: np.ndarray, y: np.ndarray, tolerance: float
) -> list[np.ndarray]:
    """Build one subspace per digit class (0–9).

    Parameters
    ----------
    X : ndarray, shape (n_features, n_samples)
    y : ndarray, shape (n_samples,)
    tolerance : float

    Returns
    -------
    list of ndarray
        Length-10 list; element i is the subspace for digit i.
    """
    return [build_subspace(X, y, digit, tolerance) for digit in range(NUM_CLASSES)]


def predict(X_test: np.ndarray, subspaces: list[np.ndarray]) -> np.ndarray:
    """Classify each column of `X_test` against the digit subspaces.

    Parameters
    ----------
    X_test : ndarray, shape (n_features, n_test)
    subspaces : list of ndarray
        One orthonormal basis per digit class.

    Returns
    -------
    predictions : ndarray, shape (n_test,)
        Predicted digit labels.
    """
    n_test = X_test.shape[1]
    predictions = np.zeros(n_test, dtype=int)

    for i in tqdm(range(n_test), desc="Classifying", unit="img"):
        distances = np.array(
            [projection_distance(X_test[:, i], U) for U in subspaces]
        )
        predictions[i] = int(np.argmin(distances))

    return predictions


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return classification accuracy (fraction correct)."""
    return float(np.mean(y_true == y_pred))


# ---------------------------------------------------------------------------
# Tolerance selection
# ---------------------------------------------------------------------------

def select_tolerance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    candidates: np.ndarray,
    plot: bool = True,
) -> tuple[float, np.ndarray]:
    """Evaluate a range of tolerance values on the validation set.

    Parameters
    ----------
    X_train, y_train : training data
    X_val, y_val : validation data
    candidates : 1-D array of tolerance values to try
    plot : whether to display the accuracy-vs-tolerance curve

    Returns
    -------
    best_tolerance : float
    accuracies : ndarray, shape (len(candidates),)
    """
    accuracies = np.zeros(len(candidates))

    logger.info("Searching for optimal tolerance …")
    for i, tol in enumerate(candidates):
        subspaces = build_all_subspaces(X_train, y_train, tol)
        val_pred = predict(X_val, subspaces)
        acc = accuracy(y_val, val_pred)
        accuracies[i] = acc
        logger.info("  tolerance = %.2f → validation accuracy = %.4f", tol, acc)

    best_tolerance = candidates[np.argmax(accuracies)]
    logger.info("Best tolerance: %.2f (accuracy = %.4f)", best_tolerance, accuracies.max())

    if plot:
        plt.figure(figsize=(7, 4))
        plt.plot(candidates, accuracies, marker="o")
        plt.title("Validation Accuracy vs. SVD Tolerance")
        plt.xlabel("Tolerance")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("tolerance_curve.png", dpi=150)
        plt.show()
        logger.info("Curve saved to tolerance_curve.png")

    return best_tolerance, accuracies


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Load the USPS CSV dataset.

    Expected format: space-delimited, no header, first column is the label.
    """
    df = pd.read_csv(path, header=None, delimiter=" ", skip_blank_lines=True)
    df = df.dropna(axis=1)
    return df


def split_data(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Shuffle and split DataFrame into train / validation / test sets.

    Returns
    -------
    (X_train, y_train, X_val, y_val, X_test, y_test)
        Feature matrices are (n_features, n_samples); labels are 1-D arrays.
    """
    df_shuffled = df.sample(frac=1, random_state=random_state)

    n = len(df_shuffled)
    i_val = int(train_frac * n)
    i_test = int((train_frac + val_frac) * n)

    train = df_shuffled.iloc[:i_val]
    val = df_shuffled.iloc[i_val:i_test]
    test = df_shuffled.iloc[i_test:]

    def to_Xy(subset: pd.DataFrame):
        X = subset.values[:, 1:].T.astype(float)
        y = subset.values[:, 0].astype(int)
        return X, y

    return (*to_Xy(train), *to_Xy(val), *to_Xy(test))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SVD-based handwritten digit classifier (USPS dataset)."
    )
    parser.add_argument(
        "--data", default="Data.csv", metavar="PATH",
        help="Path to the dataset CSV file (default: Data.csv)"
    )
    parser.add_argument(
        "--train-frac", type=float, default=0.6, metavar="F",
        help="Fraction of data used for training (default: 0.6)"
    )
    parser.add_argument(
        "--val-frac", type=float, default=0.2, metavar="F",
        help="Fraction of data used for validation (default: 0.2)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible splits (default: 42)"
    )
    parser.add_argument(
        "--tolerances", nargs="+", type=float,
        default=list(np.round(np.linspace(0.1, 0.9, 9), 2)),
        metavar="T",
        help="Tolerance values to evaluate (default: 0.1 0.2 … 0.9)"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip the tolerance-curve plot"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # ── Load & split ────────────────────────────────────────────────────────
    logger.info("Loading data from '%s' …", args.data)
    df = load_data(args.data)
    logger.info("Dataset: %d samples, %d features", len(df), df.shape[1] - 1)

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        df, args.train_frac, args.val_frac, args.seed
    )
    logger.info(
        "Split → train: %d | val: %d | test: %d",
        X_train.shape[1], X_val.shape[1], X_test.shape[1],
    )

    # ── Tolerance selection ──────────────────────────────────────────────────
    candidates = np.array(sorted(set(args.tolerances)))
    best_tol, _ = select_tolerance(
        X_train, y_train, X_val, y_val, candidates, plot=not args.no_plot
    )

    # ── Final evaluation on test set ─────────────────────────────────────────
    logger.info("Evaluating on test set with tolerance = %.2f …", best_tol)
    subspaces = build_all_subspaces(X_train, y_train, best_tol)
    test_pred = predict(X_test, subspaces)
    test_acc = accuracy(y_test, test_pred)

    logger.info("=" * 40)
    logger.info("Test accuracy: %.4f  (%.1f%%)", test_acc, test_acc * 100)
    logger.info("=" * 40)

    return test_acc


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
