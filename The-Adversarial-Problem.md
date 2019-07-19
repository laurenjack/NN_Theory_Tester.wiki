### Adversarial Examples - The First Conception ###
In the context of Neural Networks, the adversarial problem was originally described as a small and imperceptible change to a correctly classified image, that resulted in a new highly confident misclassification (Szgedy et. al, 2013)<sup>1</sup>. That is, an adversarial example was defined as a modified image (that was correctly classified initially), that satisfied the following properties:

**1. Incorrect** - The new classification by the network had to be incorrect.

**2. Highly Confident** - The probability given by the softmax had to be high relative to the probability given for a correct prediction (otherwise, we could exclude the adversary using a simple confidence threshold)

**3. Small** - according to some distance metric in pixel space (e.g. euclidan distance)

**4. Imperceptible** - To a human, in the sense that a human is unable to tell the difference between the original and the modified image.

(I've filled in the blanks here, the authors didn't provide a strict definition but I believe they would agree they held this loose conception).

For any definition of the adversarial problem, 1 or 2 must hold, otherwise we wouldn’t have a problem. However the community is beginning to acknowledge that 3 and 4 aren’t important for an adversarial definition (Brown, 2018)<sup>2</sup>. There is no use in limiting ourselves to small and imperceptible modifications. A neural network at inference time has no human helper, so it's just as screwed by large perceptible changes. More generally, why should we characterise this problem in terms of a change to existing images? This, won’t help us during inference time and it doesn’t cut to the heart of the problem.

In that case, do we simply define an adversarial example as any example with a highly confident misclassification? I think we need more than just 1.  and 2. I outline a motivation for why below, proposing a loose definition.

### Softmax “Probabilities” you Reckon? ###

There is nothing about the process of minimising the cross-entropy loss function (maximising the log of the MLE) that suggest that empirically valid probabilities should be produced by the softmax during inference time. In fact, when a neural network is trained under a typical hyper-parameter configuration, the probabilities are usually all far too close to 1.

However, interpreting the softmax output as a relative confidence metric (rather than absolute) works remarkably well. Plot an ROC curve over the validation set for any neural network (which obtains 90%+ accuracy on a given validation set), and you’ll find that the area under that ROC curve is remarkably close to 1. Perhaps this seems intuitive, but again its not clear apriori, that the cross-entropy softmax + training formulation should produce confidence estimates that are valid in a **relaitve/ordinal** sense. 

Futhermore, (Guo, 2017)<sup>3</sup> has shown it is possible to calibrate these softmax probabilities using a single scalar parameter T, to give valid probabilities, for the validation / test set. That is, for all the examples where the calibrated network outputs 0.7 - 0.75 as it's softmax probability, 70 - 75% of such examples are correct.

If that wasn't good enough already, take an image of uniform random pixels (so no correct class). With such an image, a confident (mis)classification is highly unlikely[]. In fact, if we consider all possible images in the pixel space, we can reject the classification of nearly all of these images. This is perhaps part of the reason why researchers such as (Goodfellow, 2019)<sup>4</sup>, now conceive adversaries as a security problem [] rather than a natural world phenomenon. The question is, are distributions encountered in the wild are likely to generate natural adversaries? I still think this is an open question, work like (Engstrom, 2018)<sup>5</sup> suggests it might be possible. Consider figure 7 from (Engstrom, 2018)<sup>5</sup>. While the angle-space is non-convex in terms of generating an adversary, large rotations (30 degrees) produce adversaries at a high rate. It is not inconceivable something like this could happen in the wild.

So adversaries cover a small part of the input-space, and are possibly only a problem under a deliberate attack. We still haven’t extended the definition beyond 1. and 2., but we’ll get to this below.

### Domains and PreImages - Whole Networks and Individual ReLUs ###

The fact that a network successfully trains on the training set, and is able to produce the correct outputs for a validation set, leads us to conclude the network can generalise (obviously). When we say generalise, we mean the network produces the correct output, for  the **union of a set of contiguous regions** in the input space (network domain), i.e. over a **particular (unknown) pre-image**.

Let us call this pre-image the **generalisation manifold** of the network. The definition I have for this is very loose and based on conjecture. We will define it as the manifold for which the "genuine rules" the network has learned cover. These genuine rules are the sequential and parallel application of ReLU's. To unpack this opaque statement, we need to go to the ReLU level (any weighted sum activation would do though).

Consider an individual ReLU that plays a part in this generalisation. What should be clear, is that each ReLU can’t possibly generalise across it’s entire input space. That is to say, whatever rule the ReLU learned, it is highly unlikely that rule **was exactly an unbounded linear function where wz > 0**. Rather, the ReLU is **only valid for a particular pre-image** of it’s input space, as determined indirectly by the training data it encountered. (Goodfellow, 2014)<sup>6</sup> discuss this issue more specifically, pointing to the unbounded linearity of ReLU’s as ripe for adversarial abuse.

Now let us take the conjunction of RELU pre-images. Not all ReLU's but the ones that are relevant in forming the class prediction. Call this conjunction the **generalisation manifold**. That is to say, only points in the input space which generate subsequent inputs inside the pre-image of each relevant ReLU, are within the generalisation manifold. (In practical terms, if one was to try estimate a generalisation manifold an exact conjunction could be too strict).

Here is a simple example to drive the point home. Consider a ReLU with 2 inputs. Suppose one of the required rules of the program the network learns is that "two inputs need to be present then fire, otherwise don't fire". The network encounters the data shown in figure 1 below. The blue and black points are from training examples (fed from the previous layer). You can se the network is able to learn this rule with a single ReLU (and let's suppose it does). The ReLU boundary wz = 0 is given by the diagonal line, whereas the thick blue arrow indicates where wz > 0. 

The exact pre-image for which this ReLU generalises for is an open problem, perhaps it is a single contiguous region containing all black and blue inputs, or a a union of a few regions. At any rate, whatever pre-image captured the rule, it would not contain the adversarial red point. The point abuses the linearity of the ReLU, making a single input large. 

This underscores the heart of what makes an adversarial example. It is an example that **abuses the structure of the model**. That structure being, a series of weighted sums with a kink at zero, which only approximates for a particular set of rules, i.e. the ReLU's **are not the set of rule**.

We see this problem across all of machine learning. Take a logistic regression, a simple technique used in production around the world for predicting the probability of a particularly outcome. Pick any input to this regression, and simply drive it up or down. You'll always be able to abuse the unbounded weighted sum to change the prediction.

Figure 1:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Advesrial_2D.png)

Flipping this around, what do do non-adversaries that are incorrect and highly confident look like? We call these pathological examples, examples on the generalisation manifold that a incorrect and highly confident. Figure 2 reverts to our simple example, showing the misclassified point in red once again. In this case, it's not that the structure of the model is being abused, but rather the **model's rules are flat out wrong**. That is to say, the rule cannot be "both inputs present - then fire" as was inferred during training. We'll call such an example a **pathological example**. One can always draw a tighter generalisation manifold and call this an adversary too. However, I hypothesise that having distinction is pragmatic, that nearly all model abuses can be detected with some generalisation manifold estimation.

After all, consider MNIST and an adversarial 3 turned 7. There are many attacks such as (Carlini, 2016)<sup>7</sup> that will reliably fool a network into thinking a 3 is a 7 (unless explicitly defended against). Yet there must be (I think) some tight manifold of 7's (union of regions), that the network generalises for, for which the perturbed 3 is very far away from. Whatever the size of the perturbation, unless it really turns the 3 into a 7.

Figure 2

On the other hand, do pathological exist? I hypothesise the following example from (Ribeiro, 2016)<sup>8</sup> may be termed pathological. (Ribeiro, 2016)<sup>8</sup> present a model where wolves are incorrectly classified based upon the rule of snow being present. Consequently an image of just snow leads to a confident wolf misclassification. It isn't that the model is being abused outside it's rules but rather the rules it has are incorrect.

So is the image of just snow inside the networks generalisation manifold? In terms of the rules formed by the network, in making the classification, the model clearly doesn't pay attention to dog pixels, so yes (according to the way I have defined it above) the "just snow pic" **does** lie within the generalisation manifold. However it's not inconceivable that someone could develop a manifold finding algorithm that would reject anything without a big blob of wolf pixels. 

That said, there are pathological examples that would be impossible to detect, mis labelled test data being an obvious case. Another case of pathological examples is model where a spurious proxy variable is involved. Consider the original Philips curve (Phillips, 1958)<sup>9</sup>. This curve depicted the **empirical**, positive relationship between employment and inflation (or rather inverse relationship between unemployment and inflation). In the 1960's and early 1970's central banks around the globe were confident of they could exploit this relationship, feeling they could obtain low unemployment for moderate to high inflation. This relationship broke down in the 1970's, a pathological example appeared on the generalisation manifold. Amongst the other high inflation data points, there was now a example with high unemployment. (The input space is the range of inflation rates, as this is a regression problem).

Dealing with pathological examples, asks us to to grapple with bigger problems such as the problem of induction. However, I believe adversaries are within our immediate reach.

To conclude, adversarial examples are examples which are

 **1. Incorrect** - The new classification by the network had to be incorrect.

**2. Highly Confident** - The probability given by the softmax had to be high relative to the probability given for a correct prediction (otherwise, we could exclude the adversary using a simple confidence threshold)

**3. Lie Outside the Generalisation Manifold** - As defined by the approximate rules learned by the composition of relevant ReLU's in the network.



2) I would conjecture that 

These particular pre-images taken together define the actual model the neural network has learned. Examples that generate ReLU inputs widely outside this pre-image should be thought of as outside the predictive pre-image of the entire network.

I would define an adversarial example, as a highly confident misclassification where the inputs to each ReLU is outside it’s well outside it’s corresponding pre-image.  Let me put it this way. There is a particular predictive pre-image, where the network has learnt a model. It is the examples that lie outside that pre-image, i.e. outside the model, which exploits (deliberately or naturally) the ReLU’s structure to produce highly confident misclassifications.

This definition is terribly fuzzy. For starters, each ReLU. Does this mean all of them? What about ReLU’s that are irrelevant to the final classification? Is it a certain number of ReLU’s that need to have input’s outside their pre-image? Secondly, what defines this pre-image? All I’ve done is loosely connect it to the training data, and said it generalises to the validation data. We need these concepts to be well defined.

However I hope you can see the motivation, we must be able to define a region of the input space which the model accepts, which it is willing to predict for. We are missing a way to define that pre-image, but finding it would solve the adversarial problem.
So is the network correct for all that pre-image? I would think there still exists example which are in the pre-image, confident and incorrect. An adversary is distinguished by the the fact that it can be ideintified as widely outside the pre-image of the model. Consider the following scenario, a network is trained to classify wolves, but in the training set wolves are present if and only if snow is present. Futhermore, when the network is confronted with a picture of only snow (no wolves) at test time, it confidently classifies the image as wolves. This scenario is outlined here []. I hypothesise such an example would not be an adversary, but rather in the pre-image, i.e. a genuine flaw in the model.

We acknowledge that this pre-image is a tiny subset of the input space, i.e. nearly all random images will not be classified correctly. However we also note that this isn’t a problem, as the efficacy of the softmax output as relative confidence metric, can allow us to use a threshold give a non-prediction for nearly all random images, because their softmax outpt isn’t that high.

As mentioned before adversaries are an exception. If we were to stop at 1 and 2, we would conclude that an adversarial example is any example not in this pre-image


image was    the change was made to be humanly impercetible and small (given some distance metric in pixel space, e.g. euclidian distance). Note the difference, an image can be shifted to the right be 1 pixel (an impercetible change, particularly w.r.t the correct the class), but a large shift in the euclidian distance.

Today we acknowledge that the change being small is not so important, or rather it is worth worrying about the large class which are at least humanly impercetable. Even then, what good would it do to focus on the humanly imperceptable? None of these systems have human checkers after all, there must be wider class still that fools the network with high confidence, including weird examples that humans may easily spot but the network cannot. Just adversarially train a blank image to any given class and see for yourself!

So where are we with adverseries then? Are they simply any example which leads to a highly confident mis-prediction. To get at the heart of the problem, I am going to argue this definition is no good,and that we will need a more nuanced definition. The rest of this section goes on to lay the foundations for that definition.


The Pre-Image and the Domain of (many) Machine Learning Models
Consider a single ReLU, each relu learns some part of the program that classifies an image. (Goodfellow 2014) pointed out the issue with ReLU’s with respect to adversarial examples, in that their unbounded linearity is ripe for adversarial abuse. Any weighted-sum activation is susceptible to this problem, drive up the value of any input and you’ll dominate the output. This is why single pixel attacks are so effective.

The fundamental problem is that with weight-sum based activations there are no bounds on the input (at least for half of it). The ReLU learns based on a particular preimage, and fits according to that. In other words for the active part of the ReLU, it is only linear for certain parts of the domain. Suppose we specified bounds on the inputs to the ReLU, that encompassed it’s training preimage. How many bounds, we leave undefined for now, but the set would be wider than the individual points in the training set, but smaller than the domain. Furthermore, we would not expect these bounds to be hard, with millions of ReLU’s there’s likely to be oddities that do not affect the output.

We then define an adversarial example, as one which lies markedly outside these bounds. What is the value in doing this? Essentially, the model is only valid for the particular pre-image specified by our bounds, the network has used the ReLU’s to learn functions that are not linear for their entire domain. The true model it has formed must lie within these bounds, we cannot hope for it to do any better. So we think of an adversary as outside the model, the realm of which the network does not know about the world, which is both incorrect and high confidence.


What about incorrect examples within the bounds of the ReLU’s. I argue that we should view these in a different light. These are examples that aren’t due to an absurd use of the inputs of a ReLU but rather an incoherent model. Let us call such examples pathological examples, in model predictions that are incorrect. I would hypothesise that the spurious wolf categorised by snow would fall into this category.

The goal is to identify a way to find these bounds. Having identified them, we should be able to thwart all adversarial examples.

1. Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow, Rob Fergus - 2013 - Intriguing properties of neural networks: https://arxiv.org/abs/1312.6199

2. Tom B. Brown, Nicholas Carlini, Chiyuan Zhang, Catherine Olsson, Paul Christiano, Ian Goodfellow - 2018 - Unrestricted Adversarial Examples: https://arxiv.org/abs/1809.08352

3. Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger - 2017 - On Calibration of Modern Neural Networks - https://arxiv.org/abs/1706.04599

4. Ian Goodfellow, Lex Friedman - 2019 - Generative Adversarial Networks (GANs) | MIT Artificial Intelligence (AI) Podcast: https://www.youtube.com/watch?v=Z6rxFNMGdn0

5. Logan Engstrom, Brandon Tran, Dimitris Tsipras, Ludwig Schmidt, Aleksander Madry - 2018 - A Rotation and a Translation Suffice: Fooling CNNs with Simple Transformations: https://arxiv.org/abs/1712.02779

6. Ian J. Goodfellow, Jonathon Shlens, Christian Szegedy - 2014 - Explaining and Harnessing Adversarial Examples: https://arxiv.org/abs/1412.6572

7. Nicholas Carlini, David Wagner - 2016 - Towards Evaluating the Robustness of Neural Networks

8. Marco Tulio Ribeiro, Sameer Singh, Carlos Guestrin - 2016 - "Why Should I Trust You?": Explaining the Predictions of Any Classifier - https://arxiv.org/abs/1602.04938

9. William Phillips - 1958 - The Relation between Unemployment and the Rate of Change of Money Wage Rates in the United Kingdom 1861–1957