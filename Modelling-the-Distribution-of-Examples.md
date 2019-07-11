This post describes my attempt to model the distribution of inputs to a neural network. This is primarily
motivated by adversarial detection, so most of the post is framed in this respect. The idea is incomplete and partially tested, as I am still struggling aspects of the algorithm. 

I have outlined my thoughts on the adversarial problem here: [The Adversarial Problem](https://github.com/laurenjack/NN_Theory_Tester/wiki/The-Adversarial-Problem)

To reiterate, adversarial examples satisfy the three following properties:

1. The network has classified the example incorrectly.

2. That misclassification is highly confident (relative to correct validation examples)

3. The example lies off the networks generalisation manifold (see link above).

If we approximate the generalisation manifold, or at least come up with an algorithm that detects when an example is off the generalisation manifold, we can thwart adversarial examples.

### Modelling the Distribution of Examples ###
Neural Networks are applied to complex problem domains, and are employed precisely because they are the only tool that solves the problem to a reasonable degree of accuracy. I will focus on image classification in this post, but the hope is the ideas can be extended.

Modelling the distribution of images is a perilous task, particularly for photo based data sets such as CIFAR10 or ImageNet. In the context of existing distribution estimation techniques, one major problem is the invariance of class under translation and scaling. That is, an image is the same class at many positions and many scales. Put more generally, image classification is about how the pixels relate to each other rather than absolute positions in pixel/input space. Unfortunately, most distribution estimation techniques are conceived in the latter framework. Applying say, Gaussian Mixture Models, or Kernel Density Estimation directly to the pixel-space is infeasible due to the innumerable locations and scales of the images we wish to model.

Rather than constructing a distribution estimation algorithm from the ground up, we know that a trained convolutional neural net (with high accuracy) implicitly models the distribution of images. The goal is to glean
this distribution explicitly from the network itself.

### Deriving that Distribution from the Network ###
At this point we are delving into the realm of untested conjecture. I will present empirical results where they are available, yet some of this theory will only be tested once this algorithm is complete.



 

