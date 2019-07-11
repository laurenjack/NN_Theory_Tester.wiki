This post describes my attempt to model the distribution of inputs to a neural network. This is primarily
motivated by adversarial detection, so most of the post is framed in this respect. The idea is incomplete and partially tested, as I am still struggling aspects of the algorithm. 

I have outlined my thoughts on the adversarial problem here: [The Adversarial Problem](https://github.com/laurenjack/NN_Theory_Tester/wiki/The-Adversarial-Problem)

To reiterate, adversarial examples satisfy the three following properties:

1. The network has classified the example incorrectly.

2. That misclassification is highly confident (relative to correct validation examples)

3. The example lies off the networks generalisation manifold (see link above).

If we approximate the generalisation manifold, or at least come up with an algorithm that detects when an example is off the generalisation manifold, we can thwart adversarial examples.

