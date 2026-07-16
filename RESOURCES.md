# tinygrad MNIST Autoencoder Resources

## Knowledge

- [tinygrad documentation](https://docs.tinygrad.org/)
  Primary reference for tensors, lazy execution, devices, neural-network helpers, and JIT behavior.
- [tinygrad MNIST tutorial](https://docs.tinygrad.org/mnist/)
  Canonical tinygrad training-loop example. Use for dataset loading, `Context`, `TinyJit`, and evaluation patterns.
- [tinygrad environment variables](https://docs.tinygrad.org/env_vars/)
  Source of truth for `DEV` backend selection, renderer targets, and debug controls.
- [Hinton & Salakhutdinov, “Reducing the Dimensionality of Data with Neural Networks”](https://pubmed.ncbi.nlm.nih.gov/16873662/)
  Foundational autoencoder representation-learning paper. Use for bottlenecks and nonlinear dimensionality reduction.
- [Vincent et al., “Stacked Denoising Autoencoders”](https://jmlr.org/papers/v11/vincent10a.html)
  Primary denoising-autoencoder reference. Use for the corrupted-input, clean-target objective.
- [Kingma & Welling, “Auto-Encoding Variational Bayes”](https://arxiv.org/abs/1312.6114)
  Primary VAE reference. Use only to explain why a VAE latent space is sampleable in a way an ordinary AE is not.
- Local: `/home/user/Documents/TUM/2023_WS/I2DL/slides/4.Optimization_and_Backprop.pdf`
  Use for computational graphs, chain rule, gradient descent, and regularization background.
- Local: `/home/user/Documents/TUM/2023_WS/I2DL/slides/5.Scaling_Optimization.pdf`
  Use for minibatches, SGD, momentum, RMSProp, and Adam.
- Local: `/home/user/Documents/TUM/2023_WS/I2DL/slides/6.TrainingNN.pdf`
  Use for learning curves, hyperparameter tuning, debugging, and common training mistakes.
- Local: `/home/user/Documents/TUM/2023_WS/I2DL/slides/8.Autoencoder.pdf`
  Use for the linear autoencoder and 300-label transfer-learning exercise.
- Local: `/home/user/Documents/TUM/2023_WS/I2DL/slides/9.CNN-1.pdf`
  Use for convolutions, pooling, receptive fields, and parameter sharing.

## Wisdom (Communities)

- [tinygrad Discord](https://discord.gg/ZjZadyC7PK)
  Use the learning channels to compare backend behavior, debug unsupported devices, and test explanations with practitioners.
- [tinygrad GitHub discussions and issues](https://github.com/tinygrad/tinygrad)
  Use for current backend limitations and reproducible framework-level bug reports.
