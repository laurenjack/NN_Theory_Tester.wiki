Kernel Density Estimation is appealing as a probability density estimation technique for the following (overlapping) reasons:

1. Non-Parameterised and very general - Can deal with a wide class of distributions.

2. Handles unanticipated features of the distribution, e.g. asymmetric tails, additional modes

3. Fits multi-modal data seamlessly, relative to other distribution estimation techniques. (For example, one has to determine the number of modes for a Gaussian Mixture model with a human).

However, all of these attractive features are predicated on one thing, a well selected bandwidth. That is, a bandwidth function which minimises the difference between the actual distribution (unknown) and the estimated distribution f(x). More formally:

![e1]

[e1]: http://chart.apis.google.com/chart?cht=txt&chl=m=E_k^2-m_0c^2




**Old**
The development of this algorithm is motivated by the need to model the distribution of ReLU inputs for neural networks. That said, I hypothesise it is broadly applicable for distribution estimation.