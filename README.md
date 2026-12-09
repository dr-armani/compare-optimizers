# compare-optimizers
Comparing different optimization algorithms to train a neural network.

Ten optimizers train the same network from the same initial weights on the same data, so differences in loss and time come from the optimizer alone.

## Setup

- **Data:** 100,000 simulated samples with 10 inputs (Gaussian, uniform, beta, gamma, Student's t, logistic and Poisson features, some correlated or nonlinearly dependent) and 3 nonlinear outputs (periodic, conditional, interaction and cubic terms) plus Gaussian noise. Seed 2025.
- **Model:** a feed-forward network, 10 → 64 → 64 → 3 with ReLU, trained full-batch on MSE loss.
- **Optimizers:** SGD with momentum, Adam, AdamW, NAdam, RAdam, Lion, Adagrad, Adadelta, RMSprop and L-BFGS, with common default learning rates.
- **Stopping:** up to 10,000 epochs, early stopping after 20 epochs without improvement.

## Results

One run on a Colab GPU (`SGD_Comparison.ipynb`):

| Optimizer | Final MSE | Epochs | Time (s) |
|---|---|---|---|
| L-BFGS | **7.12** | 882 | 269.5 |
| NAdam | 22.98 | 6,224 | 24.7 |
| RMSprop | 23.00 | 4,540 | 18.1 |
| Adam | 24.25 | 4,818 | 18.7 |
| Lion | 25.51 | 6,910 | 28.1 |
| AdamW | 25.64 | 4,706 | 18.3 |
| RAdam | 32.63 | 4,780 | 19.4 |
| Adagrad | 79.34 | 10,000 (no early stop) | 40.1 |
| Adadelta | 82.42 | 374 | 1.5 |
| SGD (momentum) | 468.56 | 121 | 1.0 |

- **L-BFGS reaches the lowest loss by far** (a third of the best first-order method) but takes 10× longer. On a full-batch problem of this size, a quasi-Newton method is worth the time.
- **NAdam, RMSprop and Adam are the best first-order choices:** within 6% of each other, in under 25 seconds.
- **SGD with momentum learns nothing useful:** it stops after 121 epochs at 468.6, about the MSE of predicting each output's mean (≈ 470). Adagrad's shrinking step size keeps it improving slowly until the epoch cap; Adadelta stops early at a high loss.

The charts below leave out SGD and L-BFGS so the other eight stay readable.

![Training loss by epoch](figures/training_loss.png)
![Final training loss](figures/final_loss.png)
![Training time](figures/training_time.png)
![Time vs. final loss](figures/time_vs_loss.png)

## Caveats

- The loss is the **training** loss; there is no hold-out set, so the comparison is about optimization speed, not generalization.
- Each optimizer runs once with one learning rate. Tuning learning rates, or averaging over seeds, could change the ranking among the close ones.
- The third output (with a cubic term, standard deviation 37) dominates the MSE.

## Run

```bash
pip install -r requirements.txt
python sgd_comparison.py
```

Runs on CUDA if available, otherwise CPU (much slower).
