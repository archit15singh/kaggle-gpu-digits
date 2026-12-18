# Kaggle GPU Digits

A small PyTorch network trained on a single Tesla T4 in Kaggle. It classified
**350 of 360 held-out handwritten digits correctly (97.22%)**.

## Check the weights on CPU

From the repository root in a Python virtual environment, run

```sh
python -m pip install -r requirements.txt
python evaluate.py
```

This loads `digits.pt`, recreates the test split and compares the result with
`metrics.json`. No dataset download or Kaggle account is needed for evaluation.

## Train on Kaggle

Create a Python notebook, select **GPU T4 x2** in Session options, paste
[train.py](train.py) into one cell and choose **Save & Run All**.
The script uses the first GPU and writes both files to the working directory.
It stops if CUDA is unavailable.

The input is scikit-learn’s [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
Each 8×8 image becomes 64 pixel values scaled to [0, 1]. A stratified split
(seed 42) reserves 360 examples for testing. The network has 128 hidden units,
ReLU activation and 10 output logits. It trains on all 1,437 training examples
per step for 200 Adam steps at a learning rate of 0.01.

Kaggle run 384547993 used PyTorch 2.11.0+cu130. The reported accuracy is for
one split of this dataset. Retraining on different hardware or library versions
may change the result.
