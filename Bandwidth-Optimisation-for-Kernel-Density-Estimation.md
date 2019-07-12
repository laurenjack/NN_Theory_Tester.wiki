Kernel Density Estimation is appealing as a probability density estimation technique for the following (overlapping) reasons:

1. Non-Parameterised and very general - Can deal with a wide class of distributions.

2. Handles unanticipated features of the distribution, e.g. asymmetric tails, additional modes

3. Fits multi-modal data seamlessly, relative to other distribution estimation techniques. (For example, one has to determine the number of modes for a Gaussian Mixture model with a human).

However, all of these attractive features are predicated on one thing, a well selected bandwidth. That is, a bandwidth function which minimises the difference between the actual distribution ![px] (unknown) and the estimated distribution ![fx]. More formally, we would like to chose the bandwidth parameter ![h], such that the following is minimised:

![e1]    (1)

Note that ![fx] is a function of ![h]:

![e2]    (2)

With a set of ![r] _reference points_, each denoted by ![xj]. The need for a distinct set of reference points will become apparent below. ![K] is any kernel function.

For our Kernel density estimator we use Gaussian kernels, equation 2 then becomes:

![e3]    (3)

Github struggles with nested powers, but the exponent should read: ![exponent].

We cannot minimise equation 1 directly. We introduce the empirical loss function ![Ep]:

![e4]    (4)

Over a set of ![m] _training points_, each denoted by ![xi]. Notice that ![px] is still present. Obviously we don't know what ![px] is so this equation can't be used for estimation, but bear with me. It will be useful to keep ![px] in the equation for now, as it will simplify the discussion of the training procedure and provide a nice stepping stone to the final loss function ![E].

### The training procedure - minimising ![Ep] ###

Suppose we draw n points from some distribution ![Xpx]. 

[h]: https://chart.apis.google.com/chart?cht=tx&chl=h
[n]: https://chart.apis.google.com/chart?cht=tx&chl=n
[m]: https://chart.apis.google.com/chart?cht=tx&chl=m
[r]: https://chart.apis.google.com/chart?cht=tx&chl=r
[d]: https://chart.apis.google.com/chart?cht=tx&chl=d
[x]: https://chart.apis.google.com/chart?cht=tx&chl=x
[X]: https://chart.apis.google.com/chart?cht=tx&chl=X
[xi]: https://chart.apis.google.com/chart?cht=tx&chl=x_i
[xj]: https://chart.apis.google.com/chart?cht=tx&chl=x_j
[fx]: https://chart.apis.google.com/chart?cht=tx&chl=f(x)
[fxi]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)
[px]: https://chart.apis.google.com/chart?cht=tx&chl=p(x)
[Xpx]: https://chart.apis.google.com/chart?cht=tx&chl=X~p(x)
[K]: https://chart.apis.google.com/chart?cht=tx&chl=K(.)
[E]: https://chart.apis.google.com/chart?cht=tx&chl=J
[Ep]: https://chart.apis.google.com/chart?cht=tx&chl=J_p
[exponent]: https://chart.apis.google.com/chart?cht=tx&chl=\frac{(x_i-x_j)^2}{h^2}

[e1]: https://chart.apis.google.com/chart?cht=tx&chl=Loss=E\int_{-inf}^{inf}(p(x)-f(x))^2dx
[e2]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)=\frac{1}{rh}\sum_{j=1}^{r}K(\frac{x_i-x_j}{h})
[e3]: https://chart.apis.google.com/chart?cht=tx&chl=f(x_i)=\frac{1}{\sqrt{2\pi}rh}\sum_{j=1}^{r}e^{\frac{(x_i-x_j)^2}{h^{2}}}
[e4]: https://chart.apis.google.com/chart?cht=tx&chl=J_p=\frac{1}{2}\sum_{i=0}^{m}(p(x_i)-f(x_i))^2

Where m is a set of _training points_

**Old**
The development of this algorithm is motivated by the need to model the distribution of ReLU inputs for neural networks. That said, I hypothesise it is broadly applicable for distribution estimation.