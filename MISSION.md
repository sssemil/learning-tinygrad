# Mission: Train and Understand MNIST Autoencoders with tinygrad

## Why
Build enough practical deep-learning intuition to independently design, train, debug, and reuse an autoencoder in tinygrad instead of treating a framework training loop as magic.

## Success looks like
- Derive the reconstruction objective and follow gradients through a small network.
- Train and diagnose MLP, denoising, and convolutional autoencoders on MNIST.
- Explain tinygrad's tensors, lazy execution, autograd, optimizers, JIT, devices, and checkpoints.
- Demonstrate that an unlabeled pretrained encoder can help a classifier with only 300 labels.

## Constraints
- Assume basic Python, but no prior deep-learning framework experience.
- Use formulas and code together, with guided TODOs and immediate checks.
- Run on any selected tinygrad backend; use float32 and backend-neutral operations.
- Keep the nested tinygrad checkout pinned and unmodified.

## Out of scope
- Production deployment, distributed training, and tinygrad kernel development.
- Implementing a variational autoencoder, GAN, or diffusion model in this course.
- Claiming identical speed across hardware backends.
