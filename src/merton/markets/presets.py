"""Named market configurations used throughout the experiments.

Parameter values are stylized but in a realistic range for annualized equity
data (risk premia of a few percent, volatilities of 10-30%).
"""

from __future__ import annotations

import math

import numpy as np

from merton.markets.kim_omberg import KimOmbergMarket
from merton.markets.merton import MertonMarket

RISK_FREE_RATE = 0.02


def single_asset(mu: float = 0.08, sigma: float = 0.20, r: float = RISK_FREE_RATE) -> MertonMarket:
    """One risky asset with expected return ``mu`` and volatility ``sigma``."""
    return MertonMarket.single_asset(mu=mu, sigma=sigma, r=r)


def default_single_asset() -> MertonMarket:
    """One stock index: 6% risk premium, 20% volatility (Sharpe ratio 0.3)."""
    return single_asset()


def short_sale_pair() -> MertonMarket:
    """Two highly correlated assets, both with a *positive* risk premium.

    The second asset is a noisier copy of the first with a lower premium, so the
    optimal portfolio buys the first and *shorts* the second to hedge it:
    with gamma = 2 the Merton weights are approximately (1.58, -0.92).
    """
    return MertonMarket.from_vols(
        mu=[0.08, 0.06],
        vols=[0.20, 0.20],
        corr=[[1.0, 0.9], [0.9, 1.0]],
        r=RISK_FREE_RATE,
    )


def factor_market(
    n_assets: int,
    seed: int = 0,
    *,
    factor_vol: float = 0.16,
    factor_premium: float = 0.05,
    alpha_scale: float = 0.005,
) -> MertonMarket:
    """Random one-factor (CAPM-like) market with ``n_assets`` correlated stocks.

    excess return_i = beta_i * factor_premium + alpha_i
    cov             = factor_vol^2 * beta beta' + diag(idiosyncratic variances)

    Small alphas make the optimal portfolio deviate from pure factor exposure,
    so the agent has to learn genuinely asset-specific weights.
    """
    rng = np.random.default_rng(seed)
    betas = rng.uniform(0.6, 1.4, size=n_assets)
    idio_vols = rng.uniform(0.10, 0.25, size=n_assets)
    alphas = rng.normal(0.0, alpha_scale, size=n_assets)

    excess = betas * factor_premium + alphas
    cov = factor_vol**2 * np.outer(betas, betas) + np.diag(idio_vols**2)
    return MertonMarket(r=RISK_FREE_RATE, mu=RISK_FREE_RATE + excess, cov=cov)


def predictable_returns(correlation: float = -0.93) -> KimOmbergMarket:
    """US stock market with a mean-reverting Sharpe ratio (Kim and Omberg, 1996).

    Monthly estimates based on the dividend-price ratio (Barberis, 2000; Campbell and
    Viceira, 1999), as reported in footnote 3 of the working-paper version of Wachter
    (2002) (NYU Stern FIN-00-027, 2000), annualized: r = 0.0036, X_bar = 0.0965,
    sigma = 0.0436, sigma_X = 0.0404 and lambda = 0.0423 per month. That is a 4.3% risk-free rate,
    15% volatility, a long-run Sharpe ratio of 0.33 with a stationary standard
    deviation of 0.48, and a half-life of shocks of 1.4 years. Barberis estimates a
    correlation of -0.93 between stock returns and Sharpe-ratio shocks.
    """
    months = 12.0
    return KimOmbergMarket(
        r=0.0036 * months,
        sigma=0.0436 * math.sqrt(months),
        sharpe_mean=0.0965 * math.sqrt(months),
        mean_reversion=0.0423 * months,
        sharpe_vol=0.0404 * months,
        correlation=correlation,
    )
