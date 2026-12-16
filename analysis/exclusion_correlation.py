import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm


class ExclusionCorrelationAnalysis:
    def __init__(self, n_permutations: int = 10000, n_degree_strata: int = 5, seed: int = 42):
        self.n_permutations = n_permutations
        self.n_degree_strata = n_degree_strata
        self.seed = seed

    @staticmethod
    def _fit_ols_hc3(y: np.ndarray, X_df: pd.DataFrame):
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
        if len(x) == 0 or len(y) == 0:
            return np.nan
        diff = x[:, None] - y[None, :]
        return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

    @staticmethod
    def _compute_subpop_diff(y: np.ndarray, excl: np.ndarray, strata_indices: list):
        high_vals, low_vals = [], []
        for idxs in strata_indices:
            if len(idxs) < 6:
                continue
            sub_e = excl[idxs]
            sub_y = y[idxs]
            q_low = np.quantile(sub_e, 1.0 / 3.0)
            q_high = np.quantile(sub_e, 2.0 / 3.0)
            if q_high > q_low:
                hi = sub_y[sub_e >= q_high]
                lo = sub_y[sub_e <= q_low]
            else:
                med = np.median(sub_e)
                hi = sub_y[sub_e > med]
                lo = sub_y[sub_e <= med]
            if len(hi) > 0 and len(lo) > 0:
                high_vals.append(hi)
                low_vals.append(lo)
        if not high_vals or not low_vals:
            return None, None
        return np.concatenate(high_vals), np.concatenate(low_vals)

    def _degree_matched_subpopulation_test(self, clean_df: pd.DataFrame) -> dict:
        strata = self._assign_degree_strata(clean_df['degree'], self.n_degree_strata).values
        strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]
        y = clean_df['sofia_index'].values
        excl = clean_df['influential_exclusion_score'].values

        hi_all, lo_all = self._compute_subpop_diff(y, excl, strata_indices)
        if hi_all is None:
            return {
                'subpop_n_high': 0, 'subpop_n_low': 0,
                'subpop_median_high': np.nan, 'subpop_median_low': np.nan,
                'subpop_median_diff': np.nan, 'subpop_mean_diff': np.nan,
                'subpop_cliffs_delta': np.nan, 'subpop_mannwhitney_p': np.nan,
                'subpop_perm_p': np.nan,
            }

        _, mw_p = stats.mannwhitneyu(hi_all, lo_all, alternative='two-sided')
        cliffs = self._cliffs_delta(hi_all, lo_all)
        obs_mean_diff = float(np.mean(hi_all) - np.mean(lo_all))

        return {
            'subpop_n_high': int(len(hi_all)),
            'subpop_n_low': int(len(lo_all)),
            'subpop_median_high': float(np.median(hi_all)),
            'subpop_median_low': float(np.median(lo_all)),
            'subpop_median_diff': float(np.median(hi_all) - np.median(lo_all)),
            'subpop_mean_diff': obs_mean_diff,
            'subpop_cliffs_delta': cliffs,
            'subpop_mannwhitney_p': float(mw_p),
            'subpop_perm_p': np.nan,
        }

    def _degree_stratified_permutation_suite(
        self,
        clean_df: pd.DataFrame,
        obs_beta: float,
        obs_int_beta: float,
        obs_subpop_mean_diff: float,
    ) -> dict:
        """
        Runs a unified degree-stratified permutation test (shuffling exclusion within
        degree strata) for:
          1) Main multivariate beta_exclusion (perm_p_value_exclusion)
          2) Within-graph interaction excl_x_hom (interaction_perm_p)
          3) Degree-matched subpopulation mean difference (subpop_perm_p)
        """
        if self.n_permutations <= 0:
            return {
                'perm_p_value_exclusion': np.nan,
                'perm_null_mean': np.nan,
                'perm_null_std': np.nan,
                'interaction_perm_p': np.nan,
                'subpop_perm_p': np.nan,
            }

        rng = np.random.default_rng(self.seed)
        strata = self._assign_degree_strata(clean_df['degree'], self.n_degree_strata).values
        strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]

        y = clean_df['sofia_index'].values
        excl_orig = clean_df['influential_exclusion_score'].values
        deg = clean_df['degree'].values
        hom = clean_df['homophily'].values
        hom_c = hom - np.mean(hom)
        ones = np.ones(len(clean_df))

        null_betas = np.empty(self.n_permutations, dtype=float)
        null_int_betas = np.empty(self.n_permutations, dtype=float)
        null_subpop_diffs = np.empty(self.n_permutations, dtype=float)

        run_beta = not np.isnan(obs_beta)
        run_int = not np.isnan(obs_int_beta)
        run_subpop = not np.isnan(obs_subpop_mean_diff)

        for i in range(self.n_permutations):
            excl_perm = excl_orig.copy()
            for idxs in strata_indices:
                if len(idxs) > 1:
                    excl_perm[idxs] = rng.permutation(excl_perm[idxs])

            if run_beta:
                X_perm = np.column_stack((ones, excl_perm, deg, hom))
                coef, _, _, _ = np.linalg.lstsq(X_perm, y, rcond=None)
                null_betas[i] = coef[1]

            if run_int:
                excl_c_perm = excl_perm - np.mean(excl_perm)
                X_int_perm = np.column_stack((ones, excl_c_perm, hom_c, excl_c_perm * hom_c, deg))
                coef_int, _, _, _ = np.linalg.lstsq(X_int_perm, y, rcond=None)
                null_int_betas[i] = coef_int[3]

            if run_subpop:
                hi_p, lo_p = self._compute_subpop_diff(y, excl_perm, strata_indices)
                null_subpop_diffs[i] = (np.mean(hi_p) - np.mean(lo_p)) if hi_p is not None else 0.0

        p_beta = (
            float((1.0 + np.sum(np.abs(null_betas) >= abs(obs_beta))) / (self.n_permutations + 1.0))
            if run_beta else np.nan
        )
        p_int = (
            float((1.0 + np.sum(np.abs(null_int_betas) >= abs(obs_int_beta))) / (self.n_permutations + 1.0))
            if run_int else np.nan
        )
        p_subpop = (
            float((1.0 + np.sum(np.abs(null_subpop_diffs) >= abs(obs_subpop_mean_diff))) / (self.n_permutations + 1.0))
            if run_subpop else np.nan
        )

        return {
            'perm_p_value_exclusion': p_beta,
            'perm_null_mean': float(np.mean(null_betas)) if run_beta else np.nan,
            'perm_null_std': float(np.std(null_betas)) if run_beta else np.nan,
            'interaction_perm_p': p_int,
            'subpop_perm_p': p_subpop,
        }

    def analyze(self, df: pd.DataFrame) -> dict:
        base_empty = {
            'n_obs': 0, 'sofia_mean': np.nan, 'sofia_std': np.nan, 'sofia_median': np.nan,
            'sofia_p25': np.nan, 'sofia_p75': np.nan, 'sofia_p90': np.nan, 'sofia_p95': np.nan,
            'excl_p10': np.nan, 'excl_p25': np.nan, 'excl_median': np.nan, 'excl_p75': np.nan, 'excl_p90': np.nan,
            'univariate_r': np.nan, 'univariate_p_value': np.nan,
            'multivariate_coef_exclusion': np.nan, 'multivariate_se_hc3_exclusion': np.nan,
            'multivariate_p_value_exclusion': np.nan, 'multivariate_ci_low_exclusion': np.nan,
            'multivariate_ci_high_exclusion': np.nan, 'multivariate_partial_r2_exclusion': np.nan,
            'count_coef_exclusion': np.nan, 'count_se_hc3_exclusion': np.nan,
            'count_p_value_exclusion': np.nan, 'count_partial_r2_exclusion': np.nan,
            'perm_p_value_exclusion': np.nan, 'perm_null_mean': np.nan, 'perm_null_std': np.nan,
            'multivariate_binary_coef_exclusion': np.nan, 'multivariate_binary_se_hc3_exclusion': np.nan,
            'multivariate_binary_p_value_exclusion': np.nan, 'multivariate_binary_ci_low_exclusion': np.nan,
            'multivariate_binary_ci_high_exclusion': np.nan,
            'interaction_coef_excl_x_hom': np.nan, 'interaction_se_hc3': np.nan,
            'interaction_p_value': np.nan, 'interaction_perm_p': np.nan,
            'interaction_ci_low': np.nan, 'interaction_ci_high': np.nan,
            'homophily_p25': np.nan, 'homophily_p75': np.nan,
            'marginal_slope_low_homophily': np.nan, 'marginal_slope_high_homophily': np.nan,
            'subpop_n_high': 0, 'subpop_n_low': 0, 'subpop_median_high': np.nan,
            'subpop_median_low': np.nan, 'subpop_median_diff': np.nan, 'subpop_mean_diff': np.nan,
            'subpop_cliffs_delta': np.nan, 'subpop_mannwhitney_p': np.nan, 'subpop_perm_p': np.nan,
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
        x_excl = clean_df['influential_exclusion_score'].values
        dist_stats = {
            'sofia_mean': float(np.mean(y)), 'sofia_std': float(np.std(y)),
            'sofia_median': float(np.median(y)), 'sofia_p25': float(np.percentile(y, 25)),
            'sofia_p75': float(np.percentile(y, 75)), 'sofia_p90': float(np.percentile(y, 90)),
            'sofia_p95': float(np.percentile(y, 95)),
            'excl_p10': float(np.percentile(x_excl, 10)), 'excl_p25': float(np.percentile(x_excl, 25)),
            'excl_median': float(np.median(x_excl)), 'excl_p75': float(np.percentile(x_excl, 75)),
            'excl_p90': float(np.percentile(x_excl, 90)),
        }

        if np.std(x_excl) > 0 and np.std(y) > 0:
            _, _, r_value_univ, p_value_univ, _ = stats.linregress(x_excl, y)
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

        count_coef = count_se = count_p = count_pr2 = np.nan
        if 'influential_excluded_count' in clean_df.columns and clean_df['influential_excluded_count'].notna().all():
            try:
                X_cnt = clean_df[['influential_excluded_count', 'degree', 'homophily']]
                ols_cnt = self._fit_ols_hc3(y, X_cnt)
                count_coef = float(ols_cnt.params['influential_excluded_count'])
                count_se = float(ols_cnt.bse['influential_excluded_count'])
                count_p = float(ols_cnt.pvalues['influential_excluded_count'])
                rss_cnt = float(np.sum(ols_cnt.resid ** 2))
                count_pr2 = (rss_reduced - rss_cnt) / rss_reduced if rss_reduced > 0 else 0.0
            except Exception:
                pass

        subpop_stats = self._degree_matched_subpopulation_test(clean_df)

        try:
            hom_mean = clean_df['homophily'].mean()
            excl_c = clean_df['influential_exclusion_score'] - clean_df['influential_exclusion_score'].mean()
            hom_c = clean_df['homophily'] - hom_mean
            X_int = pd.DataFrame({
                'excl_c': excl_c, 'hom_c': hom_c,
                'excl_x_hom': excl_c * hom_c, 'degree': clean_df['degree'],
            })
            ols_int = self._fit_ols_hc3(y, X_int)
            int_coef = float(ols_int.params['excl_x_hom'])
            int_se = float(ols_int.bse['excl_x_hom'])
            int_p = float(ols_int.pvalues['excl_x_hom'])
            ci_int = ols_int.conf_int()
            int_ci_low = float(ci_int.loc['excl_x_hom', 0])
            int_ci_high = float(ci_int.loc['excl_x_hom', 1])

            hom_p25 = float(np.percentile(clean_df['homophily'], 25))
            hom_p75 = float(np.percentile(clean_df['homophily'], 75))
            base_excl_slope = float(ols_int.params['excl_c'])
            marginal_low_hom = base_excl_slope + int_coef * (hom_p25 - hom_mean)
            marginal_high_hom = base_excl_slope + int_coef * (hom_p75 - hom_mean)
        except Exception:
            int_coef = int_se = int_p = int_ci_low = int_ci_high = np.nan
            hom_p25 = hom_p75 = marginal_low_hom = marginal_high_hom = np.nan

        perm_stats = self._degree_stratified_permutation_suite(
            clean_df, coef_excl, int_coef, subpop_stats['subpop_mean_diff']
        )
        subpop_stats['subpop_perm_p'] = perm_stats.pop('subpop_perm_p')
        int_perm_p = perm_stats.pop('interaction_perm_p')

        if 'lost_top3_any' in clean_df.columns and clean_df['lost_top3_any'].notna().all():
            clean_df['lost_top3_binary'] = clean_df['lost_top3_any'].astype(float)
        else:
            clean_df['lost_top3_binary'] = (clean_df['influential_exclusion_score'] > 0.5).astype(float)

        if clean_df['lost_top3_binary'].nunique() < 2:
            bin_coef = 0.0
            bin_se = bin_p = bin_ci_low = bin_ci_high = np.nan
        else:
            try:
                X_bin = clean_df[['lost_top3_binary', 'degree', 'homophily']]
                ols_bin = self._fit_ols_hc3(y, X_bin)
                bin_coef = float(ols_bin.params['lost_top3_binary'])
                bin_se = float(ols_bin.bse['lost_top3_binary'])
                bin_p = float(ols_bin.pvalues['lost_top3_binary'])
                ci_bin = ols_bin.conf_int()
                bin_ci_low = float(ci_bin.loc['lost_top3_binary', 0])
                bin_ci_high = float(ci_bin.loc['lost_top3_binary', 1])
            except Exception:
                bin_coef = bin_se = bin_p = bin_ci_low = bin_ci_high = np.nan

        return {
            'n_obs': int(n), **dist_stats,
            'univariate_r': float(r_value_univ),
            'univariate_p_value': float(p_value_univ) if not np.isnan(p_value_univ) else np.nan,
            'multivariate_coef_exclusion': coef_excl, 'multivariate_se_hc3_exclusion': se_excl,
            'multivariate_p_value_exclusion': p_excl, 'multivariate_ci_low_exclusion': ci_low,
            'multivariate_ci_high_exclusion': ci_high, 'multivariate_partial_r2_exclusion': partial_r2_exclusion,
            'count_coef_exclusion': count_coef, 'count_se_hc3_exclusion': count_se,
            'count_p_value_exclusion': count_p, 'count_partial_r2_exclusion': count_pr2,
            **perm_stats,
            'multivariate_binary_coef_exclusion': bin_coef, 'multivariate_binary_se_hc3_exclusion': bin_se,
            'multivariate_binary_p_value_exclusion': bin_p, 'multivariate_binary_ci_low_exclusion': bin_ci_low,
            'multivariate_binary_ci_high_exclusion': bin_ci_high,
            'interaction_coef_excl_x_hom': int_coef, 'interaction_se_hc3': int_se,
            'interaction_p_value': int_p, 'interaction_perm_p': int_perm_p,
            'interaction_ci_low': int_ci_low, 'interaction_ci_high': int_ci_high,
            'homophily_p25': hom_p25, 'homophily_p75': hom_p75,
            'marginal_slope_low_homophily': marginal_low_hom, 'marginal_slope_high_homophily': marginal_high_hom,
            **subpop_stats,
        }
