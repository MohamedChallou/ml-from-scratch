# Machine learning from scratch

[Deutsche Version](README.de.md)

[![Tests](https://github.com/MohamedChallou/ml-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedChallou/ml-from-scratch/actions/workflows/tests.yml)

Random forest, support vector machine, kernel logistic regression and neural networks, implemented
with NumPy only. The tests check the code against scikit-learn and numerical gradients, and four
experiments show why the methods work.

**Results:** The random forest reaches 96.97 % on handwritten digits, level with scikit-learn's
96.89 %. On radar data, an RBF kernel lifts logistic regression from 87.3 % to 95.2 %.

![Random forest: accuracy by number of trees and by features per split](results/random_forest.png)

## What is implemented

| Module | Content | Checked against |
|---|---|---|
| [`forest.py`](src/ml_from_scratch/forest.py) | decision tree with information gain, bagging, random forest | scikit-learn's tree predictions |
| [`linear_svm.py`](src/ml_from_scratch/linear_svm.py) | linear SVM trained with Pegasos | objective of scikit-learn's `SVC` |
| [`kernel_logistic.py`](src/ml_from_scratch/kernel_logistic.py) | linear, polynomial and RBF kernel; kernel logistic regression | scikit-learn's kernels and `LogisticRegression` |
| [`network.py`](src/ml_from_scratch/network.py) | network of any depth, backpropagation, dropout, L1/L2, early stopping | numerical gradients |
| [`optimizers.py`](src/ml_from_scratch/optimizers.py) | SGD, momentum, AdaGrad, Adam | values computed from the formulas |
| [`initializers.py`](src/ml_from_scratch/initializers.py) | He, orthogonal, LSUV | expected variance and orthogonality |

scikit-learn only supplies data sets and reference results.

## Experiments

All values are means over several random splits or seeds. The full numbers are in
[`results/`](results).

### 1. Why does a random forest beat a single tree?

Handwritten digits (1,797 images, 64 features), ten random 50/50 splits, 100 trees per forest:

| Model | Test accuracy in % | One tree alone | Two trees agree |
|---|---:|---:|---:|
| Single full tree | 83.73 ± 1.71 | | |
| Bagging (all 64 features per split) | 95.06 ± 0.70 | 80.37 | 72.01 |
| **Random forest (8 features per split)** | **96.97 ± 0.53** | 74.11 | 61.23 |
| scikit-learn random forest | 96.89 ± 0.48 | | |

The individual trees of the random forest are *worse* than those of bagging, but they agree less
often. Their mistakes cancel out better in the vote, and the forest wins in all ten splits. There is
a limit: with only one random feature per split the trees become too weak (88.80 %).

**My analysis from the exercise:**

> - The random forest is still more accurate because the individual trees are less correlated with
>   each other due to the random feature selection at each split.
> - Trees in bagging agree more often than trees in random forests, which means that their
>   predictions are more correlated. This correlation limits how much the majority vote can reduce
>   variance, so bagging generalizes worse.
> - Correlation keeps the variance of the ensemble high: the trees learn the same patterns in the
>   data and make similar mistakes, so these mistakes do not cancel out in the vote.

### 2. Do kernels pay off on a small data set?

Ionosphere radar data (351 measurements, 33 features), 20 random 80/20 splits. All hyperparameters
are chosen by 5-fold cross-validation inside the training part.

![Test accuracy of three models on 20 splits](results/ionosphere.png)

The RBF kernel beats plain logistic regression in all 20 splits, so the classes are not linearly
separable. Each test set has only 70 points, and a single split can be misleading: the kernel model
ranges from 90.0 % to 98.6 %.

**My analysis from the exercise:**

> The ionosphere data has a non-linear structure that the RBF kernel can exploit.
>
> **Bandwidth of the RBF kernel** ($\gamma = 1/(2\sigma^2)$): The bandwidth $\sigma$ defines up to
> what distance points are considered similar.
> - A large $\sigma$ means a small $\gamma$: even distant points are considered similar, so their
>   spheres of influence overlap and the decision boundary becomes smooth. This risks underfitting.
> - A small $\sigma$ means a large $\gamma$: only near points are considered similar, so their spheres
>   of influence act only locally and the decision boundary becomes jagged. This risks overfitting.
>
> **Why does every training point count?** At the minimum the gradient is 0, so
> $K(p - y + \lambda\alpha) = 0$. Multiplying both sides with $K^{-1}$ gives
> $\alpha_i = (y_i - p_i)/\lambda$. $\alpha_i = 0$ is only possible if $p_i = y_i$ applies exactly, but
> the sigmoid function never reaches exactly 0 or 1. In the SVM, only points with $m_i \le 1$
> contribute, i.e. misclassified points and correctly classified points inside or on the margin.
>
> **Margin of the SVM:** With larger $\lambda$, the margin width and the number of support vectors
> grow. This makes the model robust against outliers but may lead to underfitting. A smaller
> $\lambda$ makes margin violations expensive, which may lead to overfitting.
>
> **What each model gives you:**
> - The linear SVM only makes class decisions, no probabilities. Prediction is cheap, in $O(D)$.
> - Logistic regression also delivers probabilities, with prediction in $O(D)$.
> - Kernel logistic regression also delivers probabilities, but prediction is in $O(ND)$ and it needs
>   one parameter for each training point.
>
> **Large data sets:** For $N = 10^6$ the Gram matrix $K$ would have $N^2 = 10^{12}$ entries, which
> would cost about 8 TB of memory. Each gradient descent step takes $N^2 = 10^{12}$ operations, so
> training would need too much memory and too much time.

### 3. How do optimiser and initialisation interact?

A narrow network with three hidden layers learns two interleaved spirals. Every combination gets
its own learning rate, chosen on separate seeds.

![Validation loss by optimiser and initialisation](results/training.png)

- **Plain SGD depends on the initialisation:** With LSUV or He it reaches about 99 % accuracy. With
  small random weights, the average is 93.2 %, and the worst of 20 runs stays at 50 %, which is guessing.
- **Adam hardly does:** all four initialisations end between 99.6 % and 99.8 %.

### 4. Which regularisation helps against overfitting?

A network with two hidden layers of 64 units is trained on only 100 noisy points (20 seeds, 2,000
test points each):

| Method | Training accuracy in % | Test accuracy in % | Test loss |
|---|---:|---:|---:|
| None | 95.5 | 84.7 ± 1.8 | 1.00 |
| Dropout | 89.2 | 85.3 ± 2.0 | 0.46 |
| Early stopping | 87.9 | 85.0 ± 1.4 | 0.37 |
| L1 | 91.2 | 86.6 ± 0.9 | 0.36 |
| **L2** | 91.3 | **87.1 ± 1.0** | **0.32** |

Accuracy changes little, but the mean loss drops by more than half with every method, and it drops in
every run:
without regularisation the network is far too confident in its mistakes.

![Decision boundaries for one seed](results/regularization.png)

## Run it yourself

Requires Python 3.12 or newer.

```bash
git clone https://github.com/MohamedChallou/ml-from-scratch.git
cd ml-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[dev,experiments]"

pytest

python experiments/random_forest.py    # about 2 minutes on 4 cores
python experiments/ionosphere.py       # about 1 minute, downloads 75 KB
python experiments/training.py         # about 1 minute
python experiments/regularization.py   # about 1 minute
```

```python
from ml_from_scratch.forest import RandomForest

forest = RandomForest(n_trees=100, seed=0).fit(X_train, y_train)
predictions = forest.predict(X_test)
```

## From coursework to this repository

This repository builds on exercises for the courses *Machine Learning* and *Deep Learning* in my
master's programme at Heinrich Heine University Düsseldorf (winter semester 2026/27). Momentum and
AdaGrad do not come from my own solutions; Claude wrote them for this repository. The course notebooks also contained given code, such as the network's forward and backward
pass. Neither the notebooks nor the exercise texts are included here; the code was rewritten as a
package. The revision changed:

| | Exercises | This repository |
|---|---|---|
| Random forest | one split: 96.9 %, scikit-learn 97.6 % | ten splits: 96.97 % against 96.89 % |
| Kernel logistic regression | one split: 97.1 % against 91.4 % for the linear model | 20 splits: 95.2 % against 87.3 % |
| He initialisation | wrong fan-in from the second layer on, weights too large | fan-in of each layer, covered by a test |
| Dropout, L1 and L2 | unfinished, training stopped with an error | working and verified with numerical gradients |
| Network | fixed at four layers | any depth |

## Limitations

- The code is written to be read, not for speed. scikit-learn is much faster.
- Kernel logistic regression stores an N × N matrix and is therefore limited to small data sets.
- The spirals and the moons are synthetic. Results 3 and 4 do not transfer automatically to real
  data.
- In experiment 4 the best dropout rate (0.7) lies at the edge of the values tried.

## Use of AI

Apart from momentum and AdaGrad, the original exercise solutions are mine, and so are the passages
marked "My analysis from the exercise" (shortened, spelling corrected) and many of the explanatory code comments (translated and
adapted). The revision was done with Claude (Anthropic): it rewrote
the code as this package, corrected the errors listed above, wrote the tests, ran the experiments
and drafted the rest of this README.

## Data and references

- Digits and moons: [scikit-learn](https://scikit-learn.org/stable/datasets.html)
- Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989).
  [Ionosphere](https://doi.org/10.24432/C5W01B). UCI Machine Learning Repository, CC BY 4.0.
  Downloaded by the script, not included here.
- Breiman (2001), *Random Forests*; Shalev-Shwartz et al. (2007), *Pegasos*; He et al. (2015),
  *Delving Deep into Rectifiers*; Mishkin and Matas (2015),
  [*All you need is a good init*](https://arxiv.org/abs/1511.06422); Kingma and Ba (2014), *Adam*
