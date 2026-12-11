import numpy as np
import pandas as pd


def load_ecg_data(filename="data/mitbih_train.csv", validation_fraction=0.2, seed=42):
    """Load labelled training beats and split them into training and validation rows."""
    data = pd.read_csv(filename, header=None).to_numpy(dtype=np.float32)
    if data.shape[1] != 188:
        raise ValueError("Expected 187 heartbeat values followed by one label in each row.")

    X = data[:, :187]
    labels = data[:, 187]
    if not np.isin(labels, [0, 1, 2, 3, 4]).all():
        raise ValueError("Expected MIT-BIH class labels numbered 0 through 4.")
    y = labels.astype(np.int64)

    # Shuffle the row indices to avoid taking the validation set from one class.
    indices = np.random.default_rng(seed).permutation(len(X))
    validation_size = int(len(X) * validation_fraction)
    if not 0 < validation_size < len(X):
        raise ValueError("The split must leave at least one training and one validation row.")
    val_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    return X[train_indices], y[train_indices], X[val_indices], y[val_indices]
