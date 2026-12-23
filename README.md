# Change Point Localization in Regression Models

## Problem

Suppose we observe independent pairs $(X_i,Y_i)$, $i=1,\ldots,n$, where $X_i\in\mathbb{R}^p$ and $Y_i\in\mathbb{R}$. Assume that the conditional distribution of $Y_i$ given $X_i$ changes at an unknown time $\eta$. More precisely, we have

```math
Y_i\mid X_i\sim
\begin{cases}
P_1(\cdot\mid X_i), & 1\leq i\leq\eta,\\
P_2(\cdot\mid X_i), & \eta < i\leq n,
\end{cases}
```

where $P_1$ and $P_2$ are two distinct conditional distributions. The goal is to estimate $\eta$.

## Simulation settings

We consider four settings. In all four settings, we set $n=1000$, $p=100$ and $\eta=600$. We generate $X_i\sim N(0,I_p)$ and let $Y_i$ given $X_i$ follow a normal distribution. Let $X_{ij}$ denote the $j\text{th}$ coordinate of $X_i$. The following table gives the conditional mean and variance of $Y_i$ given $X_i$ before and after the change.

| Setting | Mean before | Mean after | Variance before | Variance after |
| --- | --- | --- | --- | --- |
| 1 | $X_{i1}+X_{i2}$ | $X_{i1}+X_{i2}+0.4X_{i3}$ | $1$ | $1$ |
| 2 | $X_{i1}+X_{i2}$ | $X_{i1}+X_{i2}+0.4X_{i3}$ | $1+X_{i3}^2$ | $1+1.4X_{i3}^2$ |
| 3 | $0$ | $0$ | $X_{i3}^2$ | $1.4X_{i3}^2$ |
| 4 | $X_{i1}+X_{i2}$ | $X_{i1}+X_{i2}+0.4X_{i3}X_{i4}$ | $1$ | $1$ |

The code for generating the data is in [generate_data.py](generate_data.py).

## Methods

We provide two methods for estimating $\eta$. Both methods consider every integer in $\mathcal{T}=\lbrace 100,101,\ldots,900\rbrace$ as a candidate change point.

**[CUSUM](cusum.py).** Let $\bar Y_{a:b}$ denote the sample mean of $Y_a,\ldots,Y_b$. The CUSUM estimator is given by

```math
\widehat\eta_{\mathrm{CUSUM}}
=\arg\max_{t\in\mathcal{T}}
\sqrt{\frac{t(n-t)}{n}}
\left|\bar Y_{1:t}-\bar Y_{t+1:n}\right|.
```

**[Ordinary least squares (OLS)](linear_regression.py).** For integers $1\leq a\leq b\leq n$, define the residual sum of squares on the segment from $a$ through $b$ by

```math
\mathrm{RSS}(a,b)
=\min_{\alpha\in\mathbb{R},\,\beta\in\mathbb{R}^p}
\sum_{i=a}^{b}(Y_i-\alpha-X_i^\top\beta)^2.
```

For each candidate change point $t$, we estimate the intercept and regression coefficients separately on the two segments $1,\ldots,t$ and $t+1,\ldots,n$. The OLS estimator is given by

```math
\widehat\eta_{\mathrm{OLS}}
=\arg\min_{t\in\mathcal{T}}
\left\lbrace \mathrm{RSS}(1,t)+\mathrm{RSS}(t+1,n)\right\rbrace.
```

To run the simulations, install NumPy and scikit-learn and run [main.py](main.py) from the directory containing the four Python files.

```bash
python -m pip install numpy scikit-learn
python main.py
```

For each setting and each method, the program reports the mean and median of the absolute localization error $|\widehat\eta-\eta|$ over 100 repetitions.

## Task

Find a method that is more robust than CUSUM and OLS. Run the simulations under all four settings and write a report.

You are welcome to use AI tools.
