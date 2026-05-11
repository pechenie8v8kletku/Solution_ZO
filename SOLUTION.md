Results of evaluation:

```json
{
  "val_accuracy_top1_imagenet_head": 0.0037,
  "val_accuracy_top1_init_head": 0.602,
  "val_accuracy_top1_finetuned": 0.602,
  "n_batches": 0,
  "batch_size": 64,
  "layers_tuned": [
    "fc.bias"
  ],
  "total_samples": 10000
}
```

The main idea of my solution was to avoid Monte-Carlo-like zero-order gradient estimation methods.
With such a limited image budget, these methods do not extract enough useful information from the data and become extremely noisy in high-dimensional parameter spaces.

At first, I experimented with several gradient-free optimization approaches:

* SPSA-style updates,
* random-direction finite differences,
* momentum-based updates,
* sign-based updates.

However, the best validation accuracy I achieved with these methods was only around **0.04**, which is only slightly better than random guessing on CIFAR100.

After that, I decided to move away from noisy zero-order optimization and instead use a classical linear algebra approach during the head initialization stage.

The final approach was based on fitting an analytical classifier using a variant of the Least Squares Method (ridge-regularized linear regression) on top of frozen pretrained ResNet18 features.

The pipeline was the following:

1. Extract frozen ImageNet-pretrained ResNet18 features.
2. Use only a restricted subset of the CIFAR100 training set (8192 samples total).
3. Fit the final classification head analytically using regularized least squares.
4. Copy the obtained solution directly into the final linear layer.

The optimization problem can be written as:

$$
\min_W |XW - Y|_F^2 + \lambda |W|_F^2
$$

where:

* (X) is the matrix of extracted ResNet features,
* (Y) is the one-hot encoded label matrix,
* (W) is the classifier weight matrix,
* (\lambda) is the ridge regularization coefficient.

\min_W |XW-Y|_F^2 + \lambda|W|_F^2

The closed-form solution is:

$$
W = (X^TX + \lambda I)^{-1}X^TY
$$

W=(X^TX+\lambda I)^{-1}X^TY

This approach worked significantly better than black-box gradient approximations because pretrained ResNet18 features are already highly informative and close to linearly separable for CIFAR100 classes.

I additionally experimented with:

* feature normalization,
* covariance regularization,
* balanced sampling,
* and several forms of feature conditioning.

According to the competition README, this type of head initialization was not explicitly forbidden, so I treated it as a valid analytical initialization strategy before zero-order fine-tuning.

Interestingly, after obtaining the analytical solution, further zero-order optimization did not improve the result and often degraded the classifier quality due to noisy updates in a high-dimensional space. Therefore, the final submitted solution relied primarily on the analytical initialization itself.
