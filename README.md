# Change Point Localization in Regression Models

## Problem

Suppose we observe independent pairs $(X_i,Y_i)$, $i=1,\ldots,n$, where $X_i\in\mathbb{R}^p$ and $Y_i\in\mathbb{R}$. Assume that the conditional distribution of $Y_i$ given $X_i$ changes at an unknown time $\eta$. More precisely, we have

$$
Y_i\mid X_i\sim
\begin{cases}
P_1(\cdot\mid X_i), & 1\leq i\leq\eta,\\
P_2(\cdot\mid X_i), & \eta<i\leq n,
\end{cases}
$$

where $P_1$ and $P_2$ are two distinct conditional distributions. The goal is to estimate $\eta$.

## Simulation settings

We consider four settings. In all four settings, we set $n=1000$, $p=100$ and $\eta=600$. We generate $X_i\sim N(0,I_p)$ and let $Y_i$ given $X_i$ follow a normal distribution. Let $X_{ij}$ denote the $j$th coordinate of $X_i$ and let $m_i=X_{i1}+X_{i2}$. The following table gives the conditional mean and variance of $Y_i$ given $X_i$ before and after the change.

| Setting | Mean before | Mean after | Variance before | Variance after |
| --- | --- | --- | --- | --- |
| 1 | $m_i$ | $m_i+0.4X_{i3}$ | $1$ | $1$ |
| 2 | $m_i$ | $m_i+0.1X_{i3}$ | $1$ | $3$ |
| 3 | $0$ | $0$ | $X_{i3}^2$ | $1.4X_{i3}^2$ |
| 4 | $m_i$ | $m_i+0.4X_{i3}X_{i4}$ | $1$ | $1$ |

The code for generating the data is in [generate_data.py](generate_data.py).

## Methods

We provide two methods for estimating $\eta$. Both methods consider candidate change points in $\mathcal{T}=\{100,110,\ldots,900\}$.

**[CUSUM](cusum.py).** Let $\bar Y_{a:b}$ denote the sample mean of $Y_a,\ldots,Y_b$. The CUSUM estimator is given by

$$
\widehat\eta_{\mathrm{CUSUM}}
=\arg\max_{t\in\mathcal{T}}
\sqrt{\frac{t(n-t)}{n}}
\left|\bar Y_{1:t}-\bar Y_{t+1:n}\right|.
$$

**[Ordinary least squares (OLS)](linear_regression.py).** For each candidate change point $t$, we fit a separate linear regression model with an intercept on each side of $t$. Let $\mathrm{RSS}(a,b)$ denote the residual sum of squares from regressing $Y_i$ on $X_i$ for $i=a,\ldots,b$. The OLS estimator is given by

$$
\widehat\eta_{\mathrm{OLS}}
=\arg\min_{t\in\mathcal{T}}
\left\{\mathrm{RSS}(1,t)+\mathrm{RSS}(t+1,n)\right\}.
$$

To run the simulations, install NumPy and scikit-learn and run [main.py](main.py) from the directory containing the four Python files.

```bash
python -m pip install numpy scikit-learn
python main.py
```

For each setting and each method, the program reports the mean and median of the absolute localization error $|\widehat\eta-\eta|$ over 100 repetitions.

## Your task

Develop a method that performs better than CUSUM and OLS. Implement your method and compare it with CUSUM and OLS under all four simulation settings. Use the same simulated data for all three methods in each repetition.

You are welcome to use AI tools.

## Report

Please send me your code and a short report. In your report, please do the following.

1. Explain the limitations of CUSUM and OLS in the four settings.
2. Describe your method and explain why you expect it to work.
3. Report the mean and median absolute localization errors for all three methods in each setting. Discuss the results.
4. Discuss the limitations of your method and how you would further improve it.
