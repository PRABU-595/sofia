import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm


class ExclusionCorrelationAnalysis:
    def __init__(self, n_permutations: int = 1000, n_degree_strata: int = 5, seed: int = 42):
        self.n_permutations = n_permutations
        self.n_degree_strata = n_degree_strata
        self.seed = seed

    @staticmethod
    def _fit_ols_hc3(y: np.ndarray, X_df: pd.DataFrame):
        """Fit OLS with HC3 heteroskedasticity-robust standard errors."""
        X_const = sm.add_constant(X_df, has_constant='add')
        return sm.OLS(y, X_const).fit(cov_type='HC3')

    @staticmethod
    def _assign_degree_strata(degree_series: pd.Series, n_strata: int) -> pd.Series:
        try:
            return pd.qcut(degree_series.rank(method='first'), q=n_strata, labels=False)
        except ValueError:
            return pd.Series(np.zeros(len(degree_series), dtype=int), index=degree_series.index)

    @staticmethod
    def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
        """Compute Cliff's delta effect size P(x > y) - P(x < y)."""
        if len(x) == 0 or len(y) == 0:
            return np.nan
        # Vectorized via broadcasting when moderate size, chunked if huge
        diff = x[:, None] - y[None, :]
        return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

    def _degree_matched_subpopulation_test(self, clean_df: pd.DataFrame) -> dict:
        """
        Compare SOFIA-Index between high vs low influential-exclusion nodes
        matched within degree strata (top vs bottom tercile per stratum).
        """
        strata = self._assign_degree_strata(clean_df['degree'], self.n_degree_strata)
        high_vals = []
        low_vals = []

        for s in strata.unique():
            sub = clean_df[strata == s]
            if len(sub) < 6:
                continue
            q_low = sub['influential_exclusion_score'].quantile(1.0 / 3.0)
            q_high = sub['influential_exclusion_score'].quantile(2.0 / 3.0)
            if q_high > q_low:
                hi = sub[sub['influential_exclusion_score'] >= q_high]['sofia_index'].values
                lo = sub[sub['influential_exclusion_score'] <= q_low]['sofia_index'].values
            else:
                med = sub['influential_exclusion_score'].median()
                hi = sub[sub['influential_exclusion_score'] > med]['sofia_index'].values
                lo = sub[sub['influential_exclusion_score'] <= med]['sofia_index'].values
            if len(hi) > 0 and len(lo) > 0:
                high_vals.append(hi)
                low_vals.append(lo)

        if not high_vals or not low_vals:
            return {
                'subpop_n_high': 0,
                'subpop_n_low': 0,
                'subpop_median_high': np.nan,
                'subpop_median_low': np.nan,
                'subpop_median_diff': np.nan,
                'subpop_mean_diff': np.nan,
                'subpop_cliffs_delta': np.nan,
                'subpop_mannwhitney_p': np.nan,
            }

        hi_all = np.concatenate(high_vals)
        lo_all = np.concatenate(low_vals)
        _, mw_p = stats.mannwhitneyu(hi_all, lo_all, alternative='two-sided')
        cliffs = self._cliffs_delta(hi_all, lo_all)

        return {
            'subpop_n_high': int(len(hi_all)),
            'subpop_n_low': int(len(lo_all)),
            'subpop_median_high': float(np.median(hi_all)),
            'subpop_median_low': float(np.median(lo_all)),
            'subpop_median_diff': float(np.median(hi_all) - np.median(lo_all)),
            'subpop_mean_diff': float(np.mean(hi_all) - np.mean(lo_all)),
            'subpop_cliffs_delta': cliffs,
            'subpop_mannwhitney_p': float(mw_p),
        }

    def _degree_stratified_permutation_test(self, clean_df: pd.DataFrame, obs_beta: float) -> dict:
        """
        Permute influential_exclusion_score within degree strata to build a null
        distribution of beta_exclusion that accounts for degree structure.
        """
        if np.isnan(obs_beta) or self.n_permutations <= 0:
            return {'perm_p_value_exclusion': np.nan, 'perm_null_mean': np.nan, 'perm_null_std': np.nan}

        rng = np.random.default_rng(self.seed)
        strata = self._assign_degree_strata(clean_df['degree'], self.n_degree_strata).values
        strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]

        y = clean_df['sofia_index'].values
        excl_orig = clean_df['influential_exclusion_score'].values
        deg = clean_df['degree'].values
        hom = clean_df['homophily'].values
        ones = np.ones(len(clean_df))

        null_betas = np.empty(self.n_permutations, dtype=float)
        for i in range(self.n_permutations):
            excl_perm = excl_orig.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    excl_perm[idxs] = rng.permutation(excl_perm[idxs])
            X_perm = np.column_stack((ones, excl_perm, deg, hom))
            coef, _, _, _ = np.linalg.lstsq(X_perm, y, rcond=None)
            null_betas[i] = coef[1]

        p_perm = (1.0 + np.sum(np.abs(null_betas) >= abs(obs_beta))) / (self.n_permutations + 1.0)
        return {
            'perm_p_value_exclusion': float(p_perm),
            'perm_null_mean': float(np.mean(null_betas)),
            'perm_null_std': float(np.std(null_betas)),
        }

    def analyze(self, df: pd.DataFrame) -> dict:
        base_empty = {
            'n_obs': 0,
            'sofia_mean': np.nan,
            'sofia_std': np.nan,
            'sofia_median': np.nan,
            'sofia_p25': np.nan,
            'sofia_p75': np.nan,
            'sofia_p90': np.nan,
            'sofia_p95': np.nan,
            'univariate_r': np.nan,
            'univariate_p_value': np.nan,
            'multivariate_coef_exclusion': np.nan,
            'multivariate_se_hc3_exclusion': np.nan,
            'multivariate_p_value_exclusion': np.nan,
            'multivariate_ci_low_exclusion': np.nan,
            'multivariate_ci_high_exclusion': np.nan,
            'multivariate_partial_r2_exclusion': np.nan,
            'perm_p_value_exclusion': np.nan,
            'perm_null_mean': np.nan,
            'perm_null_std': np.nan,
            'multivariate_binary_coef_exclusion': np.nan,
            'multivariate_binary_se_hc3_exclusion': np.nan,
            'multivariate_binary_p_value_exclusion': np.nan,
            'multivariate_binary_ci_low_exclusion': np.nan,
            'multivariate_binary_ci_high_exclusion': np.nan,
            'interaction_coef_excl_x_hom': np.nan,
            'interaction_se_hc3': np.nan,
            'interaction_p_value': np.nan,
            'interaction_ci_low': np.nan,
            'interaction_ci_high': np.nan,
            'subpop_n_high': 0,
            'subpop_n_low': 0,
            'subpop_median_high': np.nan,
            'subpop_median_low': np.nan,
            'subpop_median_diff': np.nan,
            'subpop_mean_diff': np.nan,
            'subpop_cliffs_delta': np.nan,
            'subpop_mannwhitney_p': np.nan,
        }
        if df.empty:
            return base_empty

        clean_df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[
            'sofia_index', 'influential_exclusion_score', 'degree', 'homophily'
        ]).copy()

        n = len(clean_df)
        if n < 6:
            base_empty['n_obs'] = n
            return base_empty

        y = clean_df['sofia_index'].values
        dist_stats = {
            'sofia_mean': float(np.mean(y)),
            'sofia_std': float(np.std(y)),
            'sofia_median': float(np.median(y)),
            'sofia_p25': float(np.percentile(y, 25)),
            'sofia_p75': float(np.percentile(y, 75)),
            'sofia_p90': float(np.percentile(y, 90)),
            'sofia_p95': float(np.percentile(y, 95)),
        }

        x_univ = clean_df['influential_exclusion_score'].values
        if np.std(x_univ) > 0 and np.std(y) > 0:
            _, _, r_value_univ, p_value_univ, _ = stats.linregress(x_univ, y)
        else:
            r_value_univ, p_value_univ = 0.0, np.nan

        try:
            X_multi = clean_df[['influential_exclusion_score', 'degree', 'homophily']]
            ols_full = self._fit_ols_hc3(y, X_multi)
            coef_excl = float(ols_full.params['influential_exclusion_score'])
            se_excl = float(ols_full.bse['influential_exclusion_score'])
            p_excl = float(ols_full.pvalues['influential_exclusion_score'])
            ci = ols_full.conf_int()
            ci_low = float(ci.loc['influential_exclusion_score', 0])
            ci_high = float(ci.loc['influential_exclusion_score', 1])

            X_reduced = clean_df[['degree', 'homophily']]
            ols_reduced = self._fit_ols_hc3(y, X_reduced)
            rss_full = float(np.sum(ols_full.resid ** 2))
            rss_reduced = float(np.sum(ols_reduced.resid ** 2))
            partial_r2_exclusion = (rss_reduced - rss_full) / rss_reduced if rss_reduced > 0 else 0.0
        except Exception:
            coef_excl = se_excl = p_excl = ci_low = ci_high = partial_r2_exclusion = np.nan

        perm_stats = self._degree_stratified_permutation_test(clean_df, coef_excl)
        subpop_stats = self._degree_matched_subpopulation_test(clean_df)

        # Within-graph interaction test: SOFIA ~ exclusion * homophily + degree
        try:
            excl_c = clean_df['influential_exclusion_score'] - clean_df['influential_exclusion_score'].mean()
            hom_c = clean_df['homophily'] - clean_df['homophily'].mean()
            X_int = pd.DataFrame({
                'excl_c': excl_c,
                'hom_c': hom_c,
                'excl_x_hom': excl_c * hom_c,
                'degree': clean_df['degree'],
            })
            ols_int = self._fit_ols_hc3(y, X_int)
            int_coef = float(ols_int.params['excl_x_hom'])
            int_se = float(ols_int.bse['excl_x_hom'])
            int_p = float(ols_int.pvalues['excl_x_hom'])
            ci_int = ols_int.conf_int()
            int_ci_low = float(ci_int.loc['excl_x_hom', 0])
            int_ci_high = float(ci_int.loc['excl_x_hom', 1])
        except Exception:
            int_coef = int_se = int_p = int_ci_low = int_ci_high = np.nan

        median_exclusion = clean_df['influential_exclusion_score'].median()
        if median_exclusion == 0.0:
            median_exclusion = 0.5
        clean_df['lost_top_k_neighbor'] = (clean_df['influential_exclusion_score'] > median_exclusion).astype(float)

        if clean_df['lost_top_k_neighbor'].nunique() < 2:
            bin_coef = 0.0
            bin_se = bin_p = bin_ci_low = bin_ci_high = np.nan
        else:
            try:
                X_bin = clean_df[['lost_top_k_neighbor', 'degree', 'homophily']]
                ols_bin = self._fit_ols_hc3(y, X_bin)
                bin_coef = float(ols_bin.params['lost_top_k_neighbor'])
                bin_se = float(ols_bin.bse['lost_top_k_neighbor'])
                bin_p = float(ols_bin.pvalues['lost_top_k_neighbor'])
                ci_bin = ols_bin.conf_int()
                bin_ci_low = float(ci_bin.loc['lost_top_k_neighbor', 0])
                bin_ci_high = float(ci_bin.loc['lost_top_k_neighbor', 1])
            except Exception:
                bin_coef = bin_se = bin_p = bin_ci_low = bin_ci_high = np.nan

        out = {
            'n_obs': int(n),
            **dist_stats,
            'univariate_r': float(r_value_univ),
            'univariate_p_value': float(p_value_univ) if not np.isnan(p_value_univ) else np.nan,
            'multivariate_coef_exclusion': coef_excl,
            'multivariate_se_hc3_exclusion': se_excl,
            'multivariate_p_value_exclusion': p_excl,
            'multivariate_ci_low_exclusion': ci_low,
            'multivariate_ci_high_exclusion': ci_high,
            'multivariate_partial_r2_exclusion': partial_r2_exclusion,
            **perm_stats,
            'multivariate_binary_coef_exclusion': bin_coef,
            'multivariate_binary_se_hc3_exclusion': bin_se,
            'multivariate_binary_p_value_exclusion': bin_p,
            'multivariate_binary_ci_low_exclusion': bin_ci_low,
            'multivariate_binary_ci_high_exclusion': bin_ci_high,
            'interaction_coef_excl_x_hom': int_coef,
            'interaction_se_hc3': int_se,
            'interaction_p_value': int_p,
            'interaction_ci_low': int_ci_low,
            'interaction_ci_high': int_ci_high,
            **subpop_stats,
        }
        return out
