# CBC estimation and diagnostics

## Choice probabilities

For respondent $h$, task $t$ and alternative $j$, the logit probability is

$$
P_{htj} = \frac{\exp(x_{htj}^T \beta_h)}{\sum_k \exp(x_{htk}^T \beta_h)}.
$$

Each categorical attribute contributes $K-1$ coefficients. An ordinary level
selects one coefficient. The last level contributes their negative sum. A None
row sets all attribute columns to zero and the None indicator to one.

## Linear attributes

A linear attribute contributes one coefficient. Let $w_1,\dots,w_K$ be the
numeric values of its levels. The design value of level $k$ is

$$
x_k = \frac{w_k - \bar{w}}{(\max w - \min w)/2}, \quad \bar{w} = \frac{1}{K}\sum_k w_k.
$$

The mean is taken over the levels, not over the rows of the data. Evenly spaced
levels run from -1 to 1. The utility of level $k$ is the coefficient times
$x_k$, so the level utilities sum to zero as in the categorical case.
Zero-centered diffs and importances use these level utilities. Shares for a
value between two levels use the same formula with that value in place of $w_k$.

## Hierarchy and sampler

Let $p$ be the number of coefficients, $d$ the degrees-of-freedom offset,
$v$ the variance setting and $c$ the mean prior variance multiplier.
The prior covariance target $P$ is block diagonal. Each categorical attribute
block is $v(I-\mathbf{1}\mathbf{1}^T/K)$ of dimension $K-1$. A linear coefficient
and None each have a scalar block $v$.
For example, four levels and $v=4$ give diagonal 3 and off-diagonal -1.
The implied reference utility also has variance 3.

$$
\Sigma \sim IW(p+d,(d-1)P), \quad
\mu \mid \Sigma \sim N(0,c\Sigma), \quad
\beta_h \mid \mu,\Sigma \sim N(\mu,\Sigma).
$$

Each iteration proposes a random walk with covariance $s_h^2\Sigma$ for
each respondent. The Metropolis ratio uses the choice likelihood and the
conditional normal prior. Step sizes adapt every 100 warm-up iterations.

With $n$ respondents and $q=n+1/c$, sample the population mean from
$N(\sum_h \beta_h/q,\Sigma/q)$. Then update the covariance from an inverse
Wishart with $p+d+n+1$ degrees of freedom and scale

$$
(d-1)P+\sum_h(\beta_h-\mu)(\beta_h-\mu)^T+\mu\mu^T/c+10^{-6}I.
$$

The final term stabilizes the matrix numerically. All post-warm-up draws
contribute to individual posterior means. Thinning affects stored population
draws only. Finite runs can vary with level ordering and software versions.

## Fit and convergence

For each person, root likelihood (RLH) is the geometric mean of the
probabilities assigned to the observed choices across that person's tasks.
The reported value averages this quantity over posterior draws 1, 11, 21,
and so on across chains. The chance baseline uses the reciprocal of each
task's alternative count. Both summaries weight respondents equally.
RLH measures in-sample fit. Acceptance includes warm-up.

For each population mean and unique covariance element, the package reports
rank-normalized split R-hat (maximum of bulk and folded) and bulk effective
sample size using an initial positive sequence, capped at the split draw count.
The summary takes maxima for R-hat and minima for effective sample size.
These diagnostics describe population parameters. They do not establish
convergence for every individual utility.

See the [README](../README.md) for output scales, example code and references.
