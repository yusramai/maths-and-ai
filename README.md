# IN3063 Programming and Mathematics for AI

Group coursework on classifying individual heartbeats from electrocardiogram (ECG) signals. 

## Data setup

1. Download the [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat).
2. Extract `mitbih_train.csv` and `mitbih_test.csv` into a local `data/` folder inside this repository.
3. Each row has 188 columns. The first 187 are signal values and the last is the beat label (0 to 4).

The baselines use an 80/20 split of `mitbih_train.csv` with the same random seed and rows in both notebooks. Use validation to compare settings and keep `mitbih_test.csv` for the final evaluation. The supplied files lack patient IDs, so the split cannot be checked for patient overlap.

## Run the baselines

The notebooks use NumPy, pandas and Matplotlib, Task 2 also uses PyTorch. Once the data is in place, open a notebook and run all cells from top to bottom.

| File | What it does |
| --- | --- |
| `ecg_data.py` | Loads the training CSV and makes the shared training and validation split. |
| `task1_numpy.ipynb` | Trains a dense NumPy baseline using a manual forward pass, backward pass and mini-batch gradient descent. |
| `task2_pytorch.ipynb` | Trains the same size dense network with a PyTorch `nn.Module`, cross-entropy and Adam. |

Both baselines have 187 inputs, one hidden layer with 16 ReLU units, and five outputs. Each shows validation loss, accuracy and a confusion matrix. The models share the data split and layer sizes. Their optimizers and training settings differ, so we need to compare changes against the baseline in the same notebook. The baseline notebooks do not read the test CSV.

## Next steps

- **Task 1:** Configurable depth and activations, required activation backward passes, a second optimizer and inverted dropout. Need to compare settings on the fixed validation split.
- **Task 2:** Training at least two variants and tune hyperparameters on validation data. Adding a hidden layer and adding dropout are two options.
- **Both tasks:** Need to record the settings and validation results for each run. Check per-class results because rare beat categories can be missed even when overall accuracy is high.

Dataset reference: [Kachuee, Fazeli and Sarrafzadeh, ECG Heartbeat Classification (2018)](https://arxiv.org/abs/1805.00794).
