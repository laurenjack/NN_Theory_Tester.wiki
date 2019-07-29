### Adversarial Examples - The First Conception ###
In the context of Neural Networks, the adversarial problem was originally described as a small and imperceptible change to a correctly classified image, that resulted in a new highly confident misclassification (Szgedy et. al, 2013)<sup>1</sup>. That is, an adversarial example was defined as a modified image (that was correctly classified initially), that satisfied the following properties:

**1. Incorrect** - The new classification by the network had to be incorrect.

**2. Highly Confident** - The probability given by the softmax had to be high relative to the probability given for correct predictions (otherwise, we could exclude the adversary using a simple confidence threshold).

**3. Small** - according to some distance metric in pixel space (e.g. euclidan distance).

**4. Imperceptible** - To a human, in the sense that a human is unable to tell the difference between the original and the modified image.

(I've filled in the blanks here, the authors didn't provide a strict definition but I believe they would agree they held this loose conception).

For any definition of the adversarial problem, 1 or 2 must hold, otherwise we wouldn’t have a problem. However the community is beginning to acknowledge that 3 and 4 aren’t important for an adversarial definition (Brown, 2018)<sup>2</sup>. There is no use in limiting ourselves to small and imperceptible modifications. A neural network at inference time has no human helper, so it's just as screwed by large perceptible changes. More generally, why should we characterise this problem in terms of a change to existing images? This, won’t help us during inference time and it doesn’t cut to the heart of the problem.

In that case, do we simply define an adversarial example as any example with a highly confident misclassification? I think we need more than just 1.  and 2. I outline a motivation for why below, proposing a loose definition.

### Softmax “Probabilities” you Reckon? ###

There is nothing about the process of minimising the cross-entropy loss function (maximising the log of the MLE) that suggest that empirically valid probabilities should be produced by the softmax during inference time. In fact, when a neural network is trained under a typical hyper-parameter configuration, the probabilities given for predictions are usually all far too close to 1.

However, interpreting the softmax output as a relative confidence metric (rather than absolute) works remarkably well. Plot an ROC curve over the validation set for any neural network (which obtains 90%+ accuracy on a given validation set), and you’ll find that the area under that ROC curve is remarkably close to 1. Perhaps this seems intuitive, but again its not clear apriori, that the cross-entropy softmax + training formulation should produce confidence estimates that are valid in a **relaitve/ordinal** sense. 

Futhermore, (Guo, 2017)<sup>3</sup> has shown it is possible to calibrate these softmax probabilities using a single scalar parameter T, to give valid probabilities, for the validation / test set. That is, for all the examples where the calibrated network outputs 0.7 - 0.75 as it's softmax probability, 70 - 75% of such examples are correct.

If that wasn't good enough already, take an image of uniform random pixels (so no correct class). With such an image, a confident (mis)classification is highly unlikely. In fact, if we consider all possible images in the pixel space, we can reject the classification of nearly all of these images. This is perhaps part of the reason why researchers such as (Goodfellow, 2019)<sup>4</sup>, now conceive adversaries as a security problem rather than a natural world phenomenon. The question is, are distributions encountered in the wild are likely to generate natural adversaries? I still think this is an open question, work like (Engstrom, 2018)<sup>5</sup> suggests it might be possible. Consider figure 7 from (Engstrom, 2018)<sup>5</sup>. While the angle-space is non-convex in terms of generating an adversary, large rotations (30 degrees) produce adversaries at a high rate. It is not inconceivable something like this could happen in the wild.

So adversaries cover a small part of the input-space, and are possibly only a problem under a deliberate attack. We still haven’t extended the definition beyond 1. and 2., but we’ll get to this below.

### Domains and PreImages - Whole Networks and Individual ReLUs ###

The fact that a network successfully trains on the training set, and is able to produce the correct outputs for a validation set, leads us to conclude the network can generalise (obviously). When we say generalise, we mean the network produces the correct output (most of the time), for  the **union of a set of contiguous regions** in the input space (network domain), i.e. over a **particular (unknown) pre-image**.

Let us call this pre-image the **generalisation manifold** of the network. The definition I have for this is very loose and based on conjecture. We will define this manifold with respect to the "genuine rules" the network has learned. Specifically, **the generalisation manifold is the pre-image in the input space where these "genuine rules" apply**. These genuine rules are the approximation learned sequential and parallel application of ReLU's. To unpack this opaque statement, we need to go to the ReLU level (any weighted sum activation would do though).

Consider an individual ReLU that plays a part in this generalisation. What should be clear, is that each ReLU can’t possibly generalise across it’s entire input space. That is to say, whatever rule the ReLU learned, it is highly unlikely that rule **was exactly an unbounded linear function where wz > 0**. Rather, the ReLU is **only valid for a particular pre-image** of it’s input space, as determined indirectly by the training data it encountered. (Goodfellow, 2014)<sup>6</sup> discuss this issue more specifically, pointing to the unbounded linearity of ReLU’s as ripe for adversarial abuse.

Now let us take the conjunction of RELU pre-images. Not all ReLU's but the ones that are relevant in forming the class prediction. It is this conjunction that forms the **generalisation manifold**. That is to say, only points in the input space which generate subsequent inputs inside the pre-image of each relevant ReLU, are within the generalisation manifold. (In reality, it's highly unlikely the generalisation manifold is formed from an exact conjunction. In trying to model it, you would express the probability a point is within it, rather than using a strict set).

Here is a simple example to drive the point home. Consider a ReLU with 2 inputs. Suppose one of the required rules of the program the network learns is that "two inputs need to be present then fire, otherwise don't fire". The network encounters the data shown in figure 1 below. The blue and black points are from training examples (fed from the previous layer). You can se the network is able to learn this rule with a single ReLU (and let's suppose it does). The ReLU boundary wz = 0 is given by the diagonal line, whereas the thick blue arrow indicates where wz > 0. 

The exact pre-image for which this ReLU generalises for is an open problem, perhaps it is a single contiguous region containing all black and blue inputs, or a a union of a few regions. At any rate, whatever pre-image captured the rule, it would not contain the adversarial red point. The point abuses the linearity of the ReLU, making a single input large. 

This underscores the heart of what makes an adversarial example. It is an example that **abuses the structure of the model**. That structure being, a series of weighted sums with a kink at zero, which only approximates for a particular set of rules, i.e. the ReLU's **are not the set of rules**.

Figure 1:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Advesrial_2D.png)

We see this problem across all of machine learning. Take a logistic regression, a simple technique used in production around the world for predicting the probability of a particularly outcome. Pick any single input variable to this regression, and simply drive it up or down. You'll always be able to abuse the unbounded weighted sum to change the prediction.

Flipping this around, what do do non-adversaries that are incorrect and highly confident look like? We call these pathological examples, examples on the generalisation manifold that a incorrect and highly confident. Figure 2 reverts to our simple example, showing the misclassified point in red once again.

Figure 2

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Pathological_2D.png)

In this case, it's not that the structure of the model is being abused, but rather the **model's rules are flat out wrong**. That is to say, the rule cannot be "both inputs present - then fire" as was inferred during training. We'll call such an example a **pathological example**. One could always state the generalisation manifold was tighter and call this an adversary too. However, the fact that these models generalise on the validation set, suggests that there is a limit to how tight this manifold can be. Furthermore, I hypothesis the difference is pragmatic, in that adversaries are much easier to detect.

After all, consider MNIST and an adversarial 3 turned 7. There are many attacks such as (Carlini, 2016)<sup>7</sup> that will reliably fool a network into thinking a 3 is a 7 (unless explicitly defended against). Yet there must be some manifold of 7's (union of regions), that the network generalises for, for which the perturbed 3 is very far away from. Whatever the size of the perturbation, unless it really turns the 3 into a 7.

On the other hand, do pathological exist? I hypothesise the following example from (Ribeiro, 2016)<sup>8</sup> may be termed pathological. (Ribeiro, 2016)<sup>8</sup> present a model where wolves are incorrectly classified based upon the rule of snow being present. Consequently an image of just snow leads to a confident wolf misclassification. It isn't that the model is being abused outside it's rules but rather the rules it has are incorrect.

So is the image of just snow inside the networks generalisation manifold? In terms of the rules formed by the network, in making the classification, the model clearly doesn't pay attention to dog pixels, so the "just snow pic" **does** lie within the generalisation manifold. However it's not inconceivable that someone could develop a manifold finding algorithm that would reject anything without a big blob of wolf pixels. 

That said, there are pathological examples that would be impossible to detect, mis labelled test data being an obvious case. Another case of pathological examples is model where a spurious proxy variable is involved. Consider the original Philips curve (Phillips, 1958)<sup>9</sup>. This curve depicted the **empirical**, positive relationship between employment and inflation (or rather inverse relationship between unemployment and inflation). In the 1960's and early 1970's central banks around the globe were confident of they could exploit this relationship, feeling they could obtain low unemployment for moderate to high inflation. This relationship broke down in the 1970's, a pathological example appeared on the generalisation manifold. Amongst the other high inflation data points, there was now a example with high unemployment. (The input space is just the inflation rate, whereas the output is the rate of unemployment).

Dealing with pathological examples, asks us to to grapple with bigger problems such as the problem of induction. However, I believe adversaries are within our immediate reach.

To conclude, adversarial examples are examples which are:

 **1. Incorrect** - The new classification by the network has to be incorrect.

**2. Highly Confident** - The probability given by the softmax hs to be high relative to the probability given for a correct prediction (otherwise, we could exclude the adversary using a simple confidence threshold)

**3. Lie Outside the Generalisation Manifold** - As defined by the approximate rules learned by the composition of relevant ReLU's in the network.

1. Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow, Rob Fergus - 2013 - Intriguing properties of neural networks: https://arxiv.org/abs/1312.6199

2. Tom B. Brown, Nicholas Carlini, Chiyuan Zhang, Catherine Olsson, Paul Christiano, Ian Goodfellow - 2018 - Unrestricted Adversarial Examples: https://arxiv.org/abs/1809.08352

3. Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger - 2017 - On Calibration of Modern Neural Networks - https://arxiv.org/abs/1706.04599

4. Ian Goodfellow, Lex Friedman - 2019 - Generative Adversarial Networks (GANs) | MIT Artificial Intelligence (AI) Podcast: https://www.youtube.com/watch?v=Z6rxFNMGdn0

5. Logan Engstrom, Brandon Tran, Dimitris Tsipras, Ludwig Schmidt, Aleksander Madry - 2018 - A Rotation and a Translation Suffice: Fooling CNNs with Simple Transformations: https://arxiv.org/abs/1712.02779

6. Ian J. Goodfellow, Jonathon Shlens, Christian Szegedy - 2014 - Explaining and Harnessing Adversarial Examples: https://arxiv.org/abs/1412.6572

7. Nicholas Carlini, David Wagner - 2016 - Towards Evaluating the Robustness of Neural Networks

8. Marco Tulio Ribeiro, Sameer Singh, Carlos Guestrin - 2016 - "Why Should I Trust You?": Explaining the Predictions of Any Classifier - https://arxiv.org/abs/1602.04938

9. William Phillips - 1958 - The Relation between Unemployment and the Rate of Change of Money Wage Rates in the United Kingdom 1861–1957