At a high level, this post describes an algorithm I invented for bandwidth optimisation in Kernel Density Estimation. I'm tackling this problem as part of a wider goal to model the distribution of activations within a neural network, particularly for the purpose adversarial detection. The algorithm is fairly general, assuming very little about the probability distribution being modelled. The code for this project can be found [here](https://github.com/laurenjack/NN_Theory_Tester/tree/master/src/distribution_estimation).

### My Contribution

Specifically, I have developed a learning algorithm where the expected value of the bandwidth ![h] post training is imperceptibly different from the known optimal ![h], across a broad range of distributions:

![Eh_approx_h_optimal]

We validate this empirically, and show that ![h] reaches this optimal with low variance. **This is a definitive improvement on existing algorithms** which are worse as they frequently over or under smooth.

This post focuses on the univariate case ![d1]. I have also developed a novel multivariate kernel density estimator, but I'm yet to post the formulation here. The code is written to handle both cases, I've had success modelling low-dimensional distributions ![d5] or ![d10], but I'm currently grappling with the challenges of Kernel Density Estimation at higher dimensions (I'll add my thoughts on this later). 

This post assumes familiarity with Kernel Density Estimation. If you are unfamiliar, I highly recommend Silverman's book on the subject (Silverman, 1986)<sup>1</sup>. However if you're short on time, a quick Wikipedia 
 refresher should suffice, I'll outline the crucial theory that's not covered on Wikipedia (see [Kernel Density Estimation](https://en.wikipedia.org/wiki/Kernel_density_estimation) and [Kernels](https://en.wikipedia.org/wiki/Kernel_(statistics)#In_non-parametric_statistics)).

### 1 Introduction ###

Section 2 sets up the problem of optimising the bandwidth for a Kernel Density Estimator. Section 3 describes the bias-variance trade of in the context of Kernel Density Estimation, which is essential for deriving a useful training algorithm. Section 4 describes existing methods for bandwidth optimisation and why they are unsatisfactory. Section 5 describes a training procedure for minimising the bandwidth, _if we knew the underlying distribution_. This will help us get in the right frame of mind to consider a solution when the distribution is _unknown_.  Section 6 introduces my bandwidth optimisation algorithm, and describes why it is generally optimal. Section 7 empirically validates this optimality on a range of distributions.

### 2 Optimising the bandwidth h ###

Kernel Density Estimation is appealing as a probability density estimation technique for the following (overlapping) reasons:

1. Non-Parameterised and very general - Can deal with a wide class of distributions.

2. Handles unanticipated features of the distribution, e.g. asymmetric tails, additional modes

3. Fits multi-modal data seamlessly, relative to other distribution estimation techniques. For example, to use a Gaussian Mixture Model, one has to determine the number of modes with a human (or clustering algorithm).

However, all of these attractive features are predicated on one thing, a well selected bandwidth. That is, a bandwidth parameter ![h] which minimises the difference between the actual distribution ![px] (unknown) and the estimated distribution ![fx]. More formally, we would like to chose an ![h], such that the following is minimised:

![e1]    (1)

![fx] is the kernel density estimator, a function of ![h]:

![e2]    (2)

With a set of ![r] _reference points_, each denoted by ![xj]. These reference points are drawn from the underlying distribution, the expectation operator is across this set (wherever we draw take an expectation over a _different_ random variable, we shall make it explicit with a subscript). ![K] is any kernel function, but we stick to Kernel functions with the following properties:

1. ![to1] Integrates to 1, - So ![n] Kernels divided by ![n] gives a pdf

2. ![symmetric] - Symmetric

3. ![decreasing_from_centre] - Decreasing from the centre ![xj]

4. ![diff] for all ![h0]

For our Kernel density estimator we use Gaussian kernels, equation 2 then becomes:

![e3]    (3)

Github struggles with nested powers, but the exponent should read: ![exponent].

We cannot minimise equation 1 directly. We introduce the empirical loss function ![Ep]:

![e4]    (4)

Over a set of ![m] _training points_, each denoted by ![xi]. Notice that ![px] is still present. Obviously we don't know what ![px] is so this equation can't be used for estimation, but bear with me. It will be useful to keep ![px] in the equation for now, as it will simplify the discussion of the training procedure and provide a nice stepping stone to the final loss function ![E].

### 3 The Bias Variance Trade-Off ###

We come now to the crux of the difficulty with bandwidth optimisation, the bias-variance tradeoff. I'll introduce this trade-off in the context of Kernel Density estimation, demonstrating the concept both visually and mathematically.

Consider a standard Normal Distribution, in particular I'd like you to think about the black point ![x0.5].

Figure 1:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Figure%201%20-%20Standard%20Normal%20Distribution.png)

Looking at figure 2, the standard normal ![px] (in blue) can be modelled by a Kernel Density Estimate ![fx] (in red). We've construct ![fx] with a 1000 reference points, i.e. ![r1000] and we've choose the analytically optimal h for a standard normal distribution. This was derived by (Silverman, 1986)<sup>1</sup>:

![h_equation]

Figure 2:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Figure%202%20-%20KDE%20with%20Optimal%20h.png)

As you can see in figure 2, ![fx] is a very good approximation of ![px]. The exact shape depends on the particular set of reference examples, but ![h_optimal] will minimise the **expected** error.

What if  we set ![h_greater] ? Let ![h0.8], this will generate a kernel density estimate with low variance,
but **high bias**.

Figure 3:

![](https://github.com/laurenjack/NN_Theory_Tester/blob/master/chart_images/Figure%203%20-%20KDE%20with%20High%20Bias%20h.png)

Given the number of samples (![r1000]), ![h0.8] makes each kernel very wide. Too many Kernels have a small impact on ![f-0.5]. Therefore, for nearly all reference sets, ![f-0.5] is lower than ![p-0.5]. That is:

![biased_below]

In general: 

![biased_general]

We will get to the mathematical justification for why this is below. But first let's look at the case where ![h_less]. Let ![h0.08], such a Kernel Density Estimate has low bias but **high variance**. To demonstrate the point, we need both figure 4 and 5. Each was taken from a different reference set where ![r1000], drawn from the standard normal.

Figure 4:

![](https://github.com/laurenjack/NN_Theory_Tester/blob/master/chart_images/Figure%204%20-%20KDE%20with%20High%20Variance%20h%20-%20over%20.png)

Figure 5:

![](https://github.com/laurenjack/NN_Theory_Tester/blob/master/chart_images/Figure%205%20-%20KDE%20with%20High%20Variance%20h%20-%20under%20.png)

Figure 4 shows ![f_greater], while figure 5 shows ![f_lesser]. I picked these reference draws deliberately to illustrate a point, but in general ![f-0.5] oscillates wildly about ![p-0.5]. That is to say the variance in ![f-0.5] is high, but the bias is low: ![low_bias].

### Why the trade-off? ###

First we demonstrate the bias variance trade-off in the context of equation 1:

![e1]

The argument to be made is the same for each ![x], so we may remove the integral for now and focus on equation 5 (think of ![x0.5] if it helps):

![e5.1] (5)

![e5.2]    


![fx] is a random variable, recall that: ![var]. Rearranging we have: ![var_rearrange]
Subbing in to the RHS of equation 5, we have:

![e5.3]

![e5.4] - p(x) is a constant, so it's expectation is just itself.

![e5.5] - Factorising

![e5.6]

Notice that the bias is not dependent on the number of reference points. Now we have separated bias and variance, let's see how ![h] influences the bias. By Theorem 1 in (Parzen, 1962)<sup>3</sup>:

![e6]

We illustrate equation 6 in figures 6 and 7, for ![h0.8] and ![h0.08].

Figure 6:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Figure%206%20-%20Single%20Kernel%20high%20bias.png)

![Ef-0.5] is the integral of the product of the red and blue curve. ![K0.5-x] weights each point ![px]'s contribution to ![f-0.5]. Visually, ![Ef-0.5] is too heavily weighted by by the relative likelihood's in the left tail of the distribution, therefore its biased from below:

![biased_below]

In general, the trouble with ![fxi] is that it is has a wide set of weights ![Kxi-x] across ![px]. The ![px] values that are unlike ![pxi] weigh in too heavily on the kernel density estimate ![fxi] so:

![biased_generali]

Figure 7:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Figure%207%20-%20Single%20Kernel%20high%20variance.png)

For small ![h], ![fxi] is also a weighted sum of ![px] values, but the weights ![Kxi-x] only apply to points much closer to ![xi]. In figure 7, one can see that ![f-0.5] is weighted primarily by ![px] values very close to ![x0.5]. Therefore:

![low_bias]

Recall the first three properties we specified for our choice of Kernel at the start of this chapter. Given those (particularly 3.), as we scale h down the weights become more pronounced for points closer to ![x0.5] and less pronounced further away. It follows that as ![h_infty], ![bias_equal]. 

**So bias is increasing in ![h] for all ![h]**. For this argument to hold, we have made the subtle assumption that ![px] becomes more like ![pxi] as ![x] approaches ![xi]. 

We can easily consider an individual ![xi] on some multimodal pdf where the argument doesn't hold. Suppose that ![h] was large, such that each kernel spans across multiple modes of the pdf. If we picked ![xi] such that is was the low point of one of the central valley's in ![px], this argument does not hold. Reducing ![h] in this instance would increase the bias at ![xi]. However this is for an individual point, I cannot come up with a contradictory example (nor prove) this proposition when integrating across all ![x]. So it's an open question as to whether the integral over the bias squared is increasing in ![h], for any continuous pdf ![px]. At any rate, Parzen's<sup>3</sup> proof discussed below demonstrates this is proposition is true under some weak assumptions (see Formalising sub section).

Conversely, the variance is decreasing in ![h]. When ![h] is large (like in figure 6), the kernels of most of the reference points overlap with ![xi] **and** the kernels are relatively flat so the influence of each is not so pronounced. The consequence is that from reference set to reference set, we largely get the same kernel density estimator ![fx], so:

![var_approx0]

However as ![h] decreases further, the kernels become narrower relative to the size of the reference set **and** more pronounced (as in figure 7). This explains the oscillation seen in figure 4 and 5, where the choice of reference set has a heavy influence on the kernel density estimator.

**So variance is decreasing in ![h] for all ![h]** (again see below for a proof under weak assumptions). If both these statements hold about bias and variance (and one becomes smaller when the other becomes larger) then ![h] **is convex in the mean integrated square error**.


### Formalising ### 

Here is a more formal argument which is somewhat similar to the one made above. It was initially made by (Parzen, 1962)<sup>3</sup> in section 4A, but is detailed more clearly in Silverman's book (Silverman, 1986)<sup>. We must assume the following (all true for Gaussian kernels):

1. ![to1]

2. ![xdx]

3. ![x2dx] 

Let us return to equation 5:

![e5.7]

The Bias is given by:

![bias_proof]

![bias_proof1]

![bias_proof2]

Let us now apply a change of variables, ![change_of_variables]

![bias_proof3]

Now we can express ![px] using a taylor series expansion. We will assume that all higher order terms are approximately zero, which is a reasonable assumption for small h, unless we have a underlying pdf ![px] with very high nth order derivatives:

![taylor_series]

Subbing into the expression for the bias, ![px] cancels and we can remove the first order term due to the symmetry of the Gaussian kernel:

![bias_proof4] 

![bias_proof5]

![bias_proof6]

![bias_proof7]

Where ![k2] is a constant (equal to 1 with Gaussian kernels). We can see that the bias is increasing in h, independent of the size of the reference set !r.

We can perform a similar line of analysis, to derive an expression for the variance. Provided ![h] is small and ![r] is large we have:

![var_proof]

Demonstrating that h is decreasing in the variance.

Taking these expressions for bias and variance, and substitute them back into the loss function (now the Asymptotic Mean Integrated Square Error). one can now differentiate with respect to h and find a closed form expression. ![h_AMISE] is the unique solution to that equation:

![h_AMISE_eq]

To recap, we have demonstrated that for large ![r], small ![h] (unless the higher order on ![px] are very large). That the bias is decreasing in ![h], the variance is increasing in ![h] and equation 1 is convex in ![h]. With the essential core of bandwidth optimisation explained, we turn to existing methods.

[bias_proof]: https://chart.apis.google.com/chart?cht=tx&chl=Bias(f(x))=p(x)-Ef(x)
[bias_proof1]: https://chart.apis.google.com/chart?cht=tx&chl==p(x)-\frac{1}{h}\int^{{\infty}}_{-{\infty}}p(y)K(\frac{x-y}{h})dy
[bias_proof2]: https://chart.apis.google.com/chart?cht=tx&chl==\int^{{\infty}}_{-{\infty}}(p(x)-\frac{1}{h}p(y)K(\frac{x-y}{h}))dy
[change_of_variables]: https://chart.apis.google.com/chart?cht=tx&chl=y=x-ht
[bias_proof3]: https://chart.apis.google.com/chart?cht=tx&chl=Bias(f(x))=\int^{{\infty}}_{-{\infty}}p(x)-p(x-ht)K(t)dt
[taylor_series]: https://chart.apis.google.com/chart?cht=tx&chl=p(x)-p'(x)ht%2Bp''(x)h^2t^2
[bias_proof4]: https://chart.apis.google.com/chart?cht=tx&chl=Bias(f(x)){\approx}\int^{{\infty}}_{-{\infty}}p(x)-(p(x)-p'(x)ht%2Bp''(x)h^2t^2)K(t)dt

[bias_proof5]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}\int^{{\infty}}_{-{\infty}}p''(x)h^2t^2K(t)dt

[bias_proof6]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}p''(x)h^2\int^{{\infty}}_{-{\infty}}t^2K(t)dt

[bias_proof7]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}p''(x)h^2k_2

[k2]: https://chart.apis.google.com/chart?cht=tx&chl=k_2

[var_proof]: https://chart.apis.google.com/chart?cht=tx&chl=Var(f(x)){\approx}\frac{1}{nh}p(x){\int}^{\infty}_{-{\infty}}K(t)^2dt

[h_AMISE_eq]: https://chart.apis.google.com/chart?cht=tx&chl=h_{AMISE}=\frac{{\int}^{\infty}_{-{\infty}}K(t)^2dt}{rk_2^2{\int}^{\infty}_{-{\infty}}p''(x)^2dx}

### 4 Survey of existing methods ###

The literature pertaining to kernel density estimation developed primarily in the 80's and 90's but has since become relatively stagnant. (Sheater, 2004)<sup>4</sup> provides a high level summary, particularly with respect to bandwidth optimisation. There are two main classes of bandwidth optimisation algorithm. We shall describe each briefly, and point out the issues with each.

**Least Squares Cross Validation (LSCV)**

LSCV is an intuitive idea first proposed by (Rudemo, 1982)<sup>5</sup> Let us minimise the integrated square error:

![e12]

![e12.1]

As ![px] is a constant and f(x) is always positive, it is easy to see this is the same as minimising:

![e12.2]

The only unknown is ![px], but we can convert this equation to a known empirical form, where we take ![n] samples of ![fx] to emulate ![px].

![e12.3]

Where ![fx-i] is the leave one one Kernel Density Estimate, i.e. the point ![xi] is left out (otherwise ![xi] would use itself as a reference). ![Loss_2] is then minimised, to find ![h_LSCV].

The bandwidth's found under Least Squares cross validation are often too small, see the standard Gaussian in figure 2 of (Sheater, 2004)<sup>4</sup> for an example, or for a more thorough analysis see (Simonoff, 1996)<sup>6</sup> (page 76). I suspect this is because each ![xi] slightly overfits against all other reference points. Biased cross validation reduces the problem somewhat (Scott, 1987)<sup>7</sup>, but we still can't conclude ![Eh_approx_h_optimal]. Furthermore, the integral becomes tricky as we scale to higher dimensions. 

**Plug in Methods** 

Plug in methods opt to plug in estimate into the expression for ![h_AMISE] derived in section 3 and compute ![h] directly, the most widely used being (Sheater, 1991)<sup>8</sup> While they tend to converge faster than LSVC, I did not spend much time considering these, as plug-in estimators are require more specific assumption, tend to favour smoothness, the integrals are more complicated and again there is no argument that ![Eh_approx_h_optimal].

### 5 The training procedure - minimising ![Ep] ###

In this section, we consider a fitting ![fx] directly to ![px]. While this is useless in the wild, it will set up the context for developing an algorithm where ![px] is unknown.

Suppose we draw n points from an i.i.d random variable ![capitalX], where ![capitalX] is distributed by a pdf ![px]. We would like to model ![px] using a Kernel Density estimate, based on a set of ![r] reference points. The choice of ![r] must stay the same during and post training, because optimal ![h] is always a function ![r] (add more points to the reference set and variance is reduced, so we can reduce ![h] to bring down the marginal loss from the bias).

We optimise equation 4 using stochastic gradient descent, with a mini-batch of size ![m]. Each epoch, the ![n] examples are shuffled, and the reference sets and mini-batches are drawn sequentially until there is not enough examples for both. (That is, we don't use partial batch sizes).

Given the exponentials used in the Kernel, the average magnitude of the gradient can vary widely as ![h] changes. In the d-dimensional case, we weight the gradient of the bandwidth matrix by the average absolute value of it's gradients (the 1-norm). In the 1 dimensional case this amounts to signed-gradient descent. To obtain a tighter convergence, we decrease the learning rate by a constant factor at multiple point during the training (i.e. in staircase fashion).

For small ![h_optimal], large r and our Gaussian kernels, equation 1 is convex in ![h]. Therefore in such cases, the training procedure described above is reliable way of reaching the global minimum for equation 4. Empirically, this training procedure reliably reaches the global minimum on all distributions I have have tried (see section 7 for examples).

### 6 Designing an algorithm - Removing p(x) from the loss function ###

We know that for a sufficiently small ![h=h*], ![low_bias]. Let ![f*x] be a kernel density estimator with such an ![h]. Furthermore, let ![h*] be fixed. We can approximate ![px] in equation 4 with the expected value of ![f*x]:

![e7]    (7)

![f*x] is constructed from a second reference set, we denote the expectation over this reference set with a subscript 2 for clarity. Now equation 7 still isn't that helpful because we do not know ![Ef*x], but we can use ![f*x] as an estimate:

![e8]    (8)

![e8.1]

![e8.2]

At first glance, this seems ridiculous. We know ![f*x] has high variance, therefore ![one_shot] in most cases. In particular, the term ![deviation] in equation 8 is non-negligible with high variance. Furthermore, this equation will just train to fit ![f*x] i.e. ![h] will train until ![h=h*]. However at each training step, let us construct ![f*x] from a different reference set. I will demonstrate that in doing so, we minimise equation 8 in each training step, but effectively minimise equation 7 over the course of training.

I will prove the above statement by taking the gradient of equation 8. We shall show that under expectation across the second reference set, the expected gradient is akin to the gradient of equation 7.

![e9]    (9)

Under expectation over the second reference set:

![Edeviation=0] 

That is, across multiple training runs the term is simply unbiased random noise. However, we cannot forget about the term ![derivative_fx]. This is a random variable, derived from the reference set for ![fx]. As long as the reference set ![f*x] is independent of that for ![fx], then under expectation equation 9 becomes:

![e10]    (10)

![e10.1]

![e10.2] -- by the independence described above

![e10.3]

![e10.4] -- As this term is not dependent on the reference set of ![f*x]

It is easy to see that under expectation, the gradient of equation 8 is the same as that of equation 7. Therefore, over multiple training runs ![fx] will come to fit ![Ef*x], which we know is a good approximation for ![px]. It follows that minimising equation is, is approximately the same as minimising equation 4 (where ![px] is known).

### Choosing h star ###

The question is what is an appropriate low bias choice of ![h*]. Too high and it's biased, too low and the variance is too high for training (mostly 0's peppered by the occasional massive gradient). Answering this question for an unknown distribution is prohibitively difficult (especially once we extend to multiple dimension). Instead of choosing an ![h*] manually, at the start of each training step set ![hc] such that ![c_bounds].

Back the truck up, did I just make ![h*] (which is supposed to be constant) dependent on h. Yes, but instead of optimising w.r.t to ![h*] we instead treat it as an _exogenous_ parameter. That is, we insert it into the model as _if it were constant_. To put it in tensorflow terms, we **do not** express ![hc] in the graph for minimising equation 8. Rather ![h*] is a placeholder, we compute the value of ![hc] **outside** the graph and feed it to the placeholder. Note that from training step to training step, ![Edeviation=0] still because varying ![h]* star only influences the magnitude of ![deviation].

Why does this work?

We have demonstrated that by minimising equation 8 each training step, we minimise equation 7. Just like equation 4, equation 7 may be cast in terms of Bias and variance:

![e11]    (11)

![e11.1]

![e11.2]

 ![bias*], as I am referring to the bias of ![fx] w.r.t. to ![Ef*x] rather than ![px]. As we train h, we trade-off minimisation of variance and ![bias*]. Consider the following scenarios:

**1. Very large ![h], ![h_greater] and even ![h*_greater]**

In this case, even ![f*x] is a biased estimator. However it must be less biased than ![fx]. As long as c is not too close to 1, ![Efx_not_equal_Ef*x] and the difference between them is larger than the negligible variance of ![fx]. So the algorithm works to reduce ![h] until we have case 2.

**2. ![h_greater] but ![h*_less]**

As above, ![Efx_not_equal_Ef*x] initially, but as h decreases they become more similar. As ![h] approaches ![h_optimal] the variance in equation 11 becomes more of a factor. The algorithm oscillates around the ![h] where the gradient for reducing ![bias*] is equal to that of increasing variance (just like if we optimised equation 4 directly). The only difference being that ![bias*] (w.r.t. to ![Ef*x]) is not the same as bias w.r.t ![px]. However at this point ![h*] is so small that ![px_approx_Ef*x], so ![bias*_approx_bias]. So the ![h] post-training will certainly be biased, but I hypothesise this bias will be negligible: ![Eh_approx_h_optimal] (expectation across the batch and both reference sets)

**3. Very small ![h], ![h*_less] and even ![h_less]**

Just like if we were minimising equation 4 directly and ![h_less], the variance comes to dominate the loss. There is a negligible level of ![bias*]. ![h] increases to reach the oscillation described in case 2. A word of caution that I alluded to above, it is critical that c is not so small as to blow out the Variance in ![f*x]. We have already shown this variance is random noise (disappears under expectation over the second reference set). However for small c, and consequently small ![h] we are dealing with steep exponentials. Therefore variance is very high, the gradients come from a fat tailed distribution. With such an ![h*] the algorithm mostly does nothing, but will overflow with a small probability.

I recommend ![c=], and ![c=d] in the d-dimensional extension of this algorithm. This ensures that the bias delta in case one isn't too small, but the gradients in case 3 are not too large. Empirically, with this set up, there is a wide range of initial ![h] values such that ![h] converges to [h_approx_h_optimal]

### Empirical Validation ###

While I think the reasoning laid out above is sound, there could be mistakes, I haven't applied the same level of rigor a mathematician would. Here I will select 2 distributions to demonstrate of this algorithm. A standard Gaussian distribution, and a mixture of Gaussians, with varying standard deviations (I have confirmed its efficacy on non-Gaussian distributions too, but I'm yet to post formal experiments). In the first case, we have an analytical optimum, so we'll perform a hypothesis test asking if ![h] after training is different from ![h_optimal]. In the second case, we don't have an analytical optimum. However, we can compare ![h] trained directly on ![px] and ![h] trained by our algorithm.

In all our experiments, we use the exact same hyper-parameter configuration. The only difference to the [DensityConfiguration](https://github.com/laurenjack/NN_Theory_Tester/blob/master/src/distribution_estimation/distribution_configuration.py) are the changes made to change the data generated. Each run we train for 100 epochs using merely the sign the gradient of h, scaling the learning rate down in a staircase fashion. We draw 10,000 examples per run, the size of each reference set is set to ![r1000], and we use 100 examples per batch (see the training process above for a refresher). We repeat this process for 30 runs, and average over these 30 runs to obtain the sample mean and variance of h.

### Modelling a Standard Normal Gaussian ###

We run our algorithm - fitting to ![f*x], and then compute the standard error from the sample variance of ![h]. We then use this standard error to compare the sample mean of ![h] to ![h_optimal]. You can see the code for the experiment [here](https://github.com/laurenjack/NN_Theory_Tester/blob/master/src/experiment/estimate_standard_gaussian.py). The results from running this experiment are:

Sample E(h) 0.263767869274

Sample Var(h) [[ 0.00013883]]

StandardError [[ 0.00215123]]

The z_score - sample ![Eh] - ![h_optimal] over the standard error is about 1. While we can't conclude the estimates are the same, we can't conclude they are different either. The negligible difference shows that our algorithm can optimise the bandwidth, to within a good approximation of ![h_optimal]

### Modelling a Mixture ###

We generate a Gaussian mixture with means at -1.0, 0.0, 1.5 and 4.0, and a standard deviation for each of 0.5. Such a spacing of means produces ![px] in figure 8. We run our algorithm - fitting to ![f*x], then we fit directly to ![px]. We calculate the difference of sample means, and the standard error for this difference of means. You can see the code for the experiment [here](https://github.com/laurenjack/NN_Theory_Tester/blob/master/src/experiment/estimate_gaussian_mixture.py). The results from running this experiment are:

mean f(x) - mean p(x): 0.00944282710552

Standard Error for difference [[ 0.00413042]] 

The z_score, (mean f(x) - mean p(x) over the standard error) is less than 0.5. While we can't conclude the estimates are the same, we can't conclude they are different either. The negligible difference shows that our algorithm can optimise the bandwidth and model ![px], just as well minimising equation 4 directly.

Figure 8:

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/Figure%208%20-%20fitting%20with%20algorithm.png)

Figure 9: 

![](https://raw.githubusercontent.com/laurenjack/NN_Theory_Tester/master/chart_images/figure%209%20-%20fitting%20directly%20to%20px.png)

Both figure 8 and figure 9 show ![px] for the gaussian mixture (thin blue line) and the kernel density estimate (blue dots). The only difference being figure 8 was constructed from an ![h] trained by our algorithm, and figure 9 was constructed from an ![h] trained directly on ![px]. The main difference in these pictures isn't due to the algorithm, it's actually due to the difference in the 1000 reference set examples. (With hindsight I should have used the same reference set to graph each). Nevertheless, we can see they are both fine approximations given the size of the reference set.

[h]: https://chart.apis.google.com/chart?cht=tx&chl=h
[h_optimal]: https://chart.apis.google.com/chart?cht=tx&chl=h_{optimal}
[h_AMISE]: https://chart.apis.google.com/chart?cht=tx&chl=h_{AMISE}
[h_LSCV]: https://chart.apis.google.com/chart?cht=tx&chl=h_{LSCV}
[h_approx_h_optimal]: https://chart.apis.google.com/chart?cht=tx&chl=h{\approx}h_{optimal}
[Eh]: https://chart.apis.google.com/chart?cht=tx&chl=Eh
[Eh_approx_h_optimal]: https://chart.apis.google.com/chart?cht=tx&chl=Eh{\approx}h_{optimal}
[h_equation]: https://chart.apis.google.com/chart?cht=tx&chl=h_{optimal}=(\frac{4}{3*r})^{\frac{1}{5}}=0.266065
[h_greater]: https://chart.apis.google.com/chart?cht=tx&chl=h>h_{optimal}
[h*_greater]: https://chart.apis.google.com/chart?cht=tx&chl=h^*>h_{optimal}
[h_less]: https://chart.apis.google.com/chart?cht=tx&chl=h<h_{optimal}
[h*_less]: https://chart.apis.google.com/chart?cht=tx&chl=h^*<h_{optimal}
[h*]: https://chart.apis.google.com/chart?cht=tx&chl=h^*
[hc]: https://chart.apis.google.com/chart?cht=tx&chl=h^*=ch
[c_bounds]: https://chart.apis.google.com/chart?cht=tx&chl=0<c<1
[c=]: https://chart.apis.google.com/chart?cht=tx&chl=c=0.3
[c=d]: https://chart.apis.google.com/chart?cht=tx&chl=c=\sqrt[d]{0.3}
[h=h*]: https://chart.apis.google.com/chart?cht=tx&chl=h=h^*
[h0.8]: https://chart.apis.google.com/chart?cht=tx&chl=h=0.8
[h0.08]: https://chart.apis.google.com/chart?cht=tx&chl=h=0.08
[h_infty]: https://chart.apis.google.com/chart?cht=tx&chl=h{\to}{\infty}
[n]: https://chart.apis.google.com/chart?cht=tx&chl=n
[m]: https://chart.apis.google.com/chart?cht=tx&chl=m
[r]: https://chart.apis.google.com/chart?cht=tx&chl=r
[r1000]: https://chart.apis.google.com/chart?cht=tx&chl=r=1000
[d]: https://chart.apis.google.com/chart?cht=tx&chl=d
[d1]: https://chart.apis.google.com/chart?cht=tx&chl=d=1
[d5]: https://chart.apis.google.com/chart?cht=tx&chl=d=5
[d10]: https://chart.apis.google.com/chart?cht=tx&chl=d=10
[x]: https://chart.apis.google.com/chart?cht=tx&chl=x
[x0.5]: https://chart.apis.google.com/chart?cht=tx&chl=x=-0.5
[capitalX]: https://chart.apis.google.com/chart?cht=tx&chl=X
[xi]: https://chart.apis.google.com/chart?cht=tx&chl=x_i
[xj]: https://chart.apis.google.com/chart?cht=tx&chl=x_j
[fx]: https://chart.apis.google.com/chart?cht=tx&chl=f(x)
[f-0.5]: https://chart.apis.google.com/chart?cht=tx&chl=f(-0.5)
[fxi]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)
[f*x]: https://chart.apis.google.com/chart?cht=tx&chl=f^{*}(x)
[fx-i]: https://chart.apis.google.com/chart?cht=tx&chl=f_{-i}(x)
[Efx]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(x)
[Ef*x]: https://chart.apis.google.com/chart?cht=tx&chl=E_2f^{*}(x)
[Efx_not_equal_Ef*x]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(x)!=Ef^{*}(x)
[px_approx_Ef*x]: https://chart.apis.google.com/chart?cht=tx&chl=p(x){\approx}Ef^{*}(x)
[p-0.5]: https://chart.apis.google.com/chart?cht=tx&chl=p(-0.5)
[px]: https://chart.apis.google.com/chart?cht=tx&chl=p(x)
[pxi]: https://chart.apis.google.com/chart?cht=tx&chl=p(x_i)
[X]: https://chart.apis.google.com/chart?cht=tx&chl=X
[K]: https://chart.apis.google.com/chart?cht=tx&chl=K(.)
[E]: https://chart.apis.google.com/chart?cht=tx&chl=J
[Ep]: https://chart.apis.google.com/chart?cht=tx&chl=J_p
[exponent]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{(x_i-x_j)^2}{h^2}
[to1]: https://chart.apis.google.com/chart?cht=tx&chl=\int_{-{\infty}}^{\infty}f(x)dx=1
[xdx]: https://chart.apis.google.com/chart?cht=tx&chl=\int_{-{\infty}}^{\infty}xK(x)dx=0
[x2dx]: https://chart.apis.google.com/chart?cht=tx&chl=\int_{-{\infty}}^{\infty}x^2K(x)dx=k_2{\neq}0
[symmetric]: https://chart.apis.google.com/chart?cht=tx&chl=K(y)=K(-y)
[diff]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{df(x)}{dh}
[h0]: https://chart.apis.google.com/chart?cht=tx&chl=h>0
[Ef-0.5]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(-0.5)
[K0.5-x]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{1}{h}K(\frac{0.5-x}{h})
[Kxi-x]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{1}{h}K(\frac{x_i-x}{h})
[decreasing_from_centre]: https://chart.apis.google.com/chart?cht=tx&chl={\forall}_{x_{i1},x_{i2}}:|x_{i1}-x_j|>|x_{i2}-x_j|{\Rightarrow}f(x_{i1})<f(x_{i2})
[derivative_J]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{{\partial}J}{{\partial}h}
[derivative_fx]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{{\partial}f(x)}{{\partial}h}

[f_greater]: https://chart.apis.google.com/chart?cht=tx&chl=f(-0.5){>}p(-0.5)
[f_lesser]: https://chart.apis.google.com/chart?cht=tx&chl=f(-0.5){<}p(-0.5)
[biased_below]: https://chart.apis.google.com/chart?cht=tx&chl=E(f(-0.5))<p(-0.5)
[biased_general]: https://chart.apis.google.com/chart?cht=tx&chl=E(f(x))!=p(x)
[biased_generali]: https://chart.apis.google.com/chart?cht=tx&chl=E(f(x_i))!=p(x_i)
[one_shot]: https://chart.apis.google.com/chart?cht=tx&chl=E_2f^{*}(x)!=f^{*}(x)
[low_bias]: https://chart.apis.google.com/chart?cht=tx&chl=E(f(x)){\approx}p(x)
[bias_equal]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(x)=p(x)
[var]: https://chart.apis.google.com/chart?cht=tx&chl=Var(f(x))=Ef(x)^2-(Ef(x))^2
[var_approx0]: https://chart.apis.google.com/chart?cht=tx&chl=Var(f(x)){\approx}0
[var_rearrange]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(x)^2=(Ef(x))^2%2BVar(f(x))
[bias_term]: https://chart.apis.google.com/chart?cht=tx&chl=Var(f(x))=Ef^*(x)-Ef(x)
[variance_term]: https://chart.apis.google.com/chart?cht=tx&chl=Var(f(x))=f(x)-Ef(x)
[bias*]: https://chart.apis.google.com/chart?cht=tx&chl=Bias^{*}(f(x))
[bias*_approx_bias]: https://chart.apis.google.com/chart?cht=tx&chl=Bias^{*}(f(x)){\approx}Bias(f(x))

[e1]: https://chart.apis.google.com/chart?cht=tx&chl=Loss=E\int_{-{\infty}}^{\infty}(p(x)-f(x))^2dx
[e2]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)=\frac{1}{rh}\sum_{j=1}^{r}K(\frac{x_i-x_j}{h})
[e3]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)=\frac{1}{\sqrt{2\pi}rh}\sum_{j=1}^{r}e^{\frac{(x_i-x_j)^2}{h^{2}}}
[e4]: https://chart.apis.google.com/chart?cht=tx&chl=J_p=\frac{1}{2}\sum_{i=0}^{m}(p(x_i)-f(x_i))^2
[e5.1]: https://chart.apis.google.com/chart?cht=tx&chl=Loss=E(p(x)-f(x))^2
[e5.2]: https://chart.apis.google.com/chart?cht=tx&chl==Ep(x)^2-2Ep(x)f(x)%2BEf(x)^2
[e5.3]: https://chart.apis.google.com/chart?cht=tx&chl==Ep(x)^2-2Ep(x)f(x)%2B(Ef(x))^2%2BVar(f(x))
[e5.4]: https://chart.apis.google.com/chart?cht=tx&chl==p(x)^2-2p(x)Ef(x)%2B(Ef(x))^2%2BVar(f(x))
[e5.5]: https://chart.apis.google.com/chart?cht=tx&chl==(p(x)-Ef(x))^2%2BVar(f(x))
[e5.6]: https://chart.apis.google.com/chart?cht=tx&chl==Bias(f(x))^2%2BVar(f(x))
[e5.7]: https://chart.apis.google.com/chart?cht=tx&chl=Loss=Bias(f(x))^2%2BVar(f(x))
[e6]: https://chart.apis.google.com/chart?cht=tx&chl=Ef(x_i)=\frac{1}{h}\int^{{\infty}}_{-{\infty}}p(x)K(\frac{x_i-x}{h})dx
[e7]: https://chart.apis.google.com/chart?cht=tx&chl=J_p=\frac{1}{2}\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i))^2
[e8]: https://chart.apis.google.com/chart?cht=tx&chl=J=\frac{1}{2}\sum_{i=0}^{m}(f^{*}(x_i)-f(x_i))^2
[e8.1]: https://chart.apis.google.com/chart?cht=tx&chl==\frac{1}{2}\sum_{i=0}^{m}(E_2f^{*}(x_i)%2B(f^{*}(x_i)-E_2f^{*}(x_i))-f(x_i))^2
[e8.2]: https://chart.apis.google.com/chart?cht=tx&chl==\frac{1}{2}\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i)%2B(f^{*}(x_i)-E_2f^{*}(x_i)))^2
[deviation]:  https://chart.apis.google.com/chart?cht=tx&chl=f^{*}(x_i)-E_2f^{*}(x_i)
[Edeviation=0]:  https://chart.apis.google.com/chart?cht=tx&chl=E_2(f^{*}(x_i)-E_2f^{*}(x_i))=0
[e9]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{{\partial}J}{{\partial}h}=\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i){\quad}%2B(f^{*}(x_i)-E_2f^{*}(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e9.1]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i){\quad}%2B(f^{*}(x_i)-E_2f^{*}(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e10]: https://chart.apis.google.com/chart?cht=tx&chl=E_{2}\frac{{\partial}J}{{\partial}h}=E_{2}\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i){\quad}%2B(f^{*}(x_i)-E_2f^{*}(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e10.1]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}E_{2}(E_2f^{*}(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}{\quad}%2B\sum_{i=0}^{m}E_{2}(f^{*}(x_i)-E_2f^{*}(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e10.2]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}E_{2}(E_2f^{*}(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}{\quad}%2B\sum_{i=0}^{m}E_{2}(f^{*}(x_i)-E_2f^{*}(x_i))E_{2}\frac{{\partial}f(x_i)}{{\partial}h}
[e10.3]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}E_{2}(E_2f^{*}(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}{\quad}%2B\sum_{i=0}^{m}0*E_{2}\frac{{\partial}f(x_i)}{{\partial}h}
[e10.4]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}(E_2f^{*}(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e11]: https://chart.apis.google.com/chart?cht=tx&chl=EJ=\frac{1}{2}\sum_{i=0}^{m}E(E_2f^{*}(x_i)-f(x_i))^2
[e11.1]: https://chart.apis.google.com/chart?cht=tx&chl==\frac{1}{2}\sum_{i=0}^{m}(E_2f^*(x)-Ef(x))^2%2BVar(f(x))
[e11.2]: https://chart.apis.google.com/chart?cht=tx&chl==\frac{1}{2}\sum_{i=0}^{m}Bias^{*}(f(x))^2%2BVar(f(x))


[e110.5]: https://chart.apis.google.com/chart?cht=tx&chl=E_{2}\frac{{\partial}J}{{\partial}h}=\sum_{i=0}^{m}(Ef^{*}(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e110.6]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}(Ef^{*}(x_i)-Ef(x_i)%2BEf(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}
[e110.7]: https://chart.apis.google.com/chart?cht=tx&chl==\sum_{i=0}^{m}(Ef^{*}(x_i)-Ef(x_i))\frac{{\partial}f(x_i)}{{\partial}h}%2BE(f(x_i)-f(x_i))\frac{{\partial}f(x_i)}{{\partial}h}

[e12]: https://chart.apis.google.com/chart?cht=tx&chl=Loss=\int_{-{\infty}}^{\infty}(p(x)-f(x))^2dx
[e12.1]: https://chart.apis.google.com/chart?cht=tx&chl==\int_{-{\infty}}^{\infty}(p(x)^2-2p(x)f(x)%2Bf(x)^2)dx
[e12.2]: https://chart.apis.google.com/chart?cht=tx&chl=Loss_1=\int_{-{\infty}}^{\infty}(f(x)^2-2\int_{-{\infty}}^{\infty}p(x)f(x))dx
[e12.3]: https://chart.apis.google.com/chart?cht=tx&chl=Loss_2=\int_{-{\infty}}^{\infty}(f_{-i}(x)^2-\frac{2}{n}\sum^{n}_{i=1}f_{-i}(x_i))dx
[Loss_2]: https://chart.apis.google.com/chart?cht=tx&chl=Loss_2

[bias_proof5]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}\int^{{\infty}}_{-{\infty}}p''(x)h^2t^2)K(t)dt
[bias_proof6]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}p''(x)h^2\int^{{\infty}}_{-{\infty}}t^2)K(t)dt
[bias_proof7]: https://chart.apis.google.com/chart?cht=tx&chl={\approx}p''(x)h^2k_2
[k2]: https://chart.apis.google.com/chart?cht=k_2

1: Bernard W. Silverman 1986 - Density Estimation for Statistics and Data Analytics

2: Murray Rosenblatt 1956 - Remarks on Some Nonparametric Estimates of a Density Function

3: Emanuel Parzen 1962 - On estimation of Probability Density Function and Mode - https://projecteuclid.org/euclid.aoms/1177704472

4. Simon J Sheather 2004 - Density Estimation - https://projecteuclid.org/euclid.aoms/1177704472

5. Mats Rudemo 1982 - Empirical Choice of Histograms and Kernel Density Estimators - https://www.jstor.org/stable/4615859?seq=1#page_scan_tab_contents

6. Jeffrey S. Simonoff - Smoothing Methods in Statistics - https://www.springer.com/gp/book/9780387947167

7. David W. Scott and George R. Terrell 1987 - Biased and Unbiased Cross-Validation in Density Estimation - https://www.researchgate.net/publication/224817408_Biased_and_Unbiased_Cross-Validation_in_Density_Estimation

8. 4. Simon J Sheather and Chris Jones 1991 - A reliable data-based bandwidth selection method for kernel density estimation - http://oro.open.ac.uk/28316/ 

Using Mean integrated square error to measure the accuracy of ![h] was first proposed by (Rosenblatt, 1956)^2