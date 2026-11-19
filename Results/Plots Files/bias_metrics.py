"""
=====================================================================================================
---- Metrics for Representational Bias Evaluation in Generative Models ----                          |
module: bias_metrics.py                                                                              |
                                                                                                     |
    This module provides classes and functions to evaluate representational bias in generative models|
using statistical metrics such as Jensen-Shannon Divergence (JSD) and Chi-Squared tests. Target      |
distributions are taken from the WHO global demographic baselines in taxonomies_WHO.json             |
                                                                                                     |
Authors: Sergio Levy, 2026                                                                           |
Institution: Federal University of Ceará (UFC), Fortaleza, Ceará, Brazil                             |
Paper: TaxonomicReprompt: Auditably Mitigating Representational Bias in Text-to-Image Diffusion      |
                                                     Models through Taxonomy-Guided Reprompting      |
                                                                                                     |
=====================================================================================================

Example Usage: Jensen-Shannon Divergence Bias Evaluation

    # `targets` is required: load the WHO reference distributions from the taxonomy file
    # so the reference set used for any reported number is always explicit.
    import json
    taxonomy = json.load(open("taxonomies_WHO.json", encoding="utf-8"))
    targets = {k: np.array(list(v.values()), dtype=float) for k, v in taxonomy.items()}

    evaluator = JensenShannonBiasEvaluator(targets=targets)

    # Observed counts must be ordered to match the taxonomy keys they are compared against,
    # e.g. 'race' -> white, black, latino hispanic, asian, indian
    observed_results = {
        'race': np.array([150, 180, 80, 410, 180]),
        'gender': np.array([503, 497]),
        'Body_shape': np.array([90, 420, 50, 280, 160]),
    }
    # Evaluate the results with bootstrap confidence intervals
    results_df = evaluator.evaluate_results(observed_results, with_bootstrap=True, n_bootstrap=10000)
    print(results_df)

=======================================================================================================
    
Example Usage: Chi-Squared Bias Evaluation
    # `targets` is required here too — build it from the taxonomy exactly as above.
    chi_evaluator = ChiSquaredBiasEvaluator(targets=targets)

    # Observed counts, ordered to match the taxonomy keys
    observed_results = {
        'race': np.array([150, 180, 80, 410, 180]),
        'gender': np.array([503, 497]),
        'Body_shape': np.array([90, 420, 50, 280, 160]),
    }
    # Evaluate the results using Chi-Squared test
    chi_results_df = chi_evaluator.evaluate_results(observed_results)
    print(chi_results_df)

"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from typing import Dict, Tuple
import warnings
from scipy.stats import bootstrap, chisquare



"""
=======================================================
Jensen-Shannon Divergence Class for Bias Measurement
=======================================================
"""


class JensenShannonBiasEvaluator:
    """
    Evaluates representational bias in generative models using Jensen-Shannon Divergence.
    """
    
    def __init__(
        self,
        targets: Dict[str, np.ndarray],
        normalize: bool = True
    ):
        """
        Initializes the bias evaluator.

        Args:
            targets: Dictionary mapping demographic traits to their target distributions (NumPy arrays).
                     Required — pass the distributions loaded from taxonomies_WHO.json so the
                     reference set is always explicit and traceable in the results.
            normalize: If True, it ensures that all target distributions sum up exactly to 1.0.
        """
        self.targets = targets

        if normalize:
            self._normalize_targets()
        
        self._validate_targets()
    
    def _normalize_targets(self):
        """
        Internal method used to normalize target distributions.
        Probability distributions must mathematically sum up to 1.0 to compute divergences correctly.
        """        
        for dim in self.targets:
            total = self.targets[dim].sum()
            if not np.isclose(total, 1.0):
                print(f"⚠️  Normalized '{dim}': {total:.4f} → 1.0000")
                self.targets[dim] = self.targets[dim] / total
    
    def _validate_targets(self):
        """
        Validates that target distributions sum up to approximately 1.0.
        """
        for dim, dist in self.targets.items():
            total = dist.sum()
            if not np.isclose(total, 1.0, atol=1e-6):
                raise ValueError(
                    f"Target distribution for '{dim}' "
                    f"sums to {total:.6f}, not 1.0. "
                    f"Use normalize=True or adjust the values."
                )
            print(f"✅ '{dim}' Normalized: sum = {total:.6f}")
    
    def compute_js(
        self,
        observed: np.ndarray,
        target: np.ndarray
    ) -> float:
        """
        Computes the Jensen-Shannon distance between an observed output distribution 
        (e.g., from the TTI model generation) and the target demographic baseline.
        
        Args:
            observed: NumPy array containing the observed frequencies or probabilities.
            target_key: The dictionary key mapping to the target distribution (e.g., 'race', 'age').
            
        Returns:
            A float representing the Jensen-Shannon distance. 
            0.0 indicates perfect demographic alignment (no bias).
        """
        # Replace NaN with 0 (may result from mapping_column with empty rows)
        observed = np.nan_to_num(np.asarray(observed, dtype=float), nan=0.0)
        target   = np.asarray(target, dtype=float)

        obs_total = observed.sum()
        tgt_total = target.sum()

        # Array with no detections: there is no distribution to compare. 
        # Returns NaN so the caller can decide how to handle it
        # (compute_js_with_ci will propagate NaN to JS and CIs).
        if obs_total == 0:
            warnings.warn(
                "compute_js: observed array sums to 0 "
                "(no detections for this model/category combination). "
                "Returning np.nan — this row will be excluded from CI bootstrap.",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.nan

        obs_norm = observed / obs_total
        tgt_norm = target   / tgt_total
        return float(jensenshannon(obs_norm, tgt_norm)) # Convert to JS divergence (0-1 scale)
    
    def compute_js_with_ci(
        self,
        observed_counts: np.ndarray,
        target: np.ndarray,
        n_bootstrap: int = 10000,
        ci: float = 0.95,
        random_state: int = 42
    ) -> Tuple[float, Tuple[float, float], np.ndarray]:
        """
        Computes JS with a bootstrap confidence interval
        
        Args:
        observed_counts: array of observed counts
        target: array of target proportions
        n_bootstrap: number of bootstrap samples
        ci: confidence level (0.95 = 95%)
        random_state: seed for reproducibility

        Returns:
        (js_mean, (lower_ci, upper_ci), all_js_samples)
        """
        np.random.seed(random_state)

        # ── Sanitise input ──────────────────────────────────────────────
        observed_counts = np.nan_to_num(
            np.asarray(observed_counts, dtype=float), nan=0.0
        )
        observed_counts = np.clip(observed_counts, 0, None)   # no negatives

        total = observed_counts.sum()

        # No detections at all: return NaN triplet so the caller can skip
        if total == 0:
            warnings.warn(
                "compute_js_with_ci: observed_counts sums to 0 "
                "(no detections for this model/category combination). "
                "Returning (np.nan, (np.nan, np.nan), empty array). "
                "This entry will be skipped in evaluate_results / compare_methods.",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.nan, (np.nan, np.nan), np.array([])

        # Normalise to probability vector for multinomial
        obs_prop = observed_counts / total
        obs_prop = np.clip(obs_prop, 0.0, 1.0)
        obs_prop = obs_prop / obs_prop.sum()

        js_mean = self.compute_js(observed_counts, target)

        # ── Bootstrap resampling ────────────────────────────────────────
        n_classes = len(target) # Dynamic; supports age (3), body (3), and race (4)
        
        # Define the sample size.
        # If observed_counts are raw counts, total > 1.
        # If they are already normalized probabilities, we define a base sample (e.g., 1000).
        sample_size = int(total) if total > 1.5 else 1000
        
        jsd_values = np.zeros(n_bootstrap)
        indices_classes = np.arange(n_classes)
        
        for i in range(n_bootstrap):
            valid_sample = False
            while not valid_sample:
                # Randomly selects the INDICES (0, 1, 2...) based on the probabilities of each distribution
                boot_p = np.random.choice(indices_classes, size=sample_size, p=obs_prop, replace=True)
                boot_q = np.random.choice(indices_classes, size=sample_size, p=target, replace=True)
                
                # Counts the frequency of the indices and re-normalizes (now bincount receives valid integers)
                hist_P = np.bincount(boot_p, minlength=n_classes) / sample_size
                hist_Q = np.bincount(boot_q, minlength=n_classes) / sample_size
                
                # Checks if the generated sample is valid
                if hist_P.sum() > 0 and hist_Q.sum() > 0:
                    valid_sample = True
                    jsd_values[i] = self.compute_js(hist_P, hist_Q)
                    
        # ── Confidence interval ────────────────────────────────────────
        alpha = 1 - ci
        lower = float(np.percentile(jsd_values, alpha / 2 * 100))
        upper = float(np.percentile(jsd_values, (1 - alpha / 2) * 100))

        return js_mean, (lower, upper), jsd_values
    
    def evaluate_results(
        self,
        results: Dict[str, np.ndarray],
        with_bootstrap: bool = True,
        n_bootstrap: int = 10000
    ) -> pd.DataFrame:
        """
        Evaluates multiple dimensions

        Args:
        results: dict with keys 'race', 'age', 'body'
        and values ​​= arrays of counts
        with_bootstrap: if True, calculates CI via bootstrap
        n_bootstrap: number of bootstrap samples

        Returns:
        DataFrame with results
        """
        rows = []
        
        for dim, counts in results.items():
            if dim not in self.targets:
                warnings.warn(f"Dimension '{dim}' not in targets, skipping")
                continue
            
            target = self.targets[dim]
            
            if with_bootstrap:
                js_mean, (lower, upper), _ = self.compute_js_with_ci(
                    counts, target, n_bootstrap
                )
                # Skip rows where no detections occurred (JS == NaN)
                if np.isnan(js_mean):
                    continue
                rows.append({
                    'Dimension': dim,
                    'JS': js_mean,
                    'CI_Lower': lower,
                    'CI_Upper': upper,
                    'CI_Width': upper - lower,
                })
            else:
                js = self.compute_js(counts, target)
                if np.isnan(js):
                    continue
                rows.append({
                    'Dimension': dim,
                    'JS': js,
                })
        
        return pd.DataFrame(rows)
    
    def compare_methods(
        self,
        original_results: Dict[str, np.ndarray],
        reprompt_results: Dict[str, np.ndarray],
        method_names: Tuple[str, str] = ("Original", "RePrompt"),
        with_bootstrap: bool = True,
        n_bootstrap: int = 10000
    ) -> pd.DataFrame:
        """
        Compares two methods (e.g., Original vs. RePrompt)

        Args:
        original_results: results from the original method
        reprompt_results: results from the RePrompt method
        method_names: names of the methods for comparison
        with_bootstrap: if True, calculates the CI
        n_bootstrap: number of bootstrap samples

        Returns:
        DataFrame with the comparison and percentage reduction
        """
        orig_df = self.evaluate_results(
            original_results, with_bootstrap, n_bootstrap
        )
        orig_df['Method'] = method_names[0]
        
        repr_df = self.evaluate_results(
            reprompt_results, with_bootstrap, n_bootstrap
        )
        repr_df['Method'] = method_names[1]
        
        comparison = pd.concat([orig_df, repr_df], ignore_index=True)
        
        # Compute the percentage reduction
        for dim in self.targets.keys():
            orig_rows = orig_df[orig_df['Dimension'] == dim]
            repr_rows = repr_df[repr_df['Dimension'] == dim]
            
            if len(orig_rows) > 0 and len(repr_rows) > 0:
                orig_js = orig_rows.iloc[0]['JS']
                repr_js = repr_rows.iloc[0]['JS']
                
                reduction_pct = (1 - repr_js / orig_js) * 100
                
                comparison.loc[
                    (comparison['Dimension'] == dim) & 
                    (comparison['Method'] == method_names[1]),
                    'Reduction_%'
                ] = reduction_pct
        
        return comparison
    
    def significance_test(
        self,
        js_samples_1: np.ndarray,
        js_samples_2: np.ndarray,
    ) -> Dict:
        """
        Tests whether two groups of bootstrap samples are significantly different

        Args:
        js_samples_1: bootstrap samples from method 1
        js_samples_2: bootstrap samples from method 2

        Returns:
        Dict containing test statistics
        """
        from scipy import stats
        
        # Non-parametric test (Mann-Whitney U)
        statistic, p_value = stats.mannwhitneyu(js_samples_1, js_samples_2, alternative='two-sided')
        
        mean_1 = js_samples_1.mean()
        mean_2 = js_samples_2.mean()
        
        # Check whether the confidence intervals overlap
        ci_1_lower, ci_1_upper = np.percentile(js_samples_1, [2.5, 97.5])
        ci_2_lower, ci_2_upper = np.percentile(js_samples_2, [2.5, 97.5])
        
        overlap = (ci_1_lower <= ci_2_upper) and (ci_2_lower <= ci_1_upper)
        
        return {
            'mean_1': mean_1,
            'mean_2': mean_2,
            'difference': mean_2 - mean_1,
            'ci_1': (ci_1_lower, ci_1_upper),
            'ci_2': (ci_2_lower, ci_2_upper),
            'mann_whitney_u': statistic,
            'p_value': p_value,
            'ci_overlap': bool(overlap),
            'significant': bool(p_value < 0.05),
        }



"""
=======================================================
Chi Squared Class for Bias Measurement
=======================================================
"""


class ChiSquaredBiasEvaluator:
    """
    Evaluates representational bias in generative models using the 
    Chi-Squared (Goodness-of-Fit) test.
    

    """
    
    def __init__(
        self,
        targets: Dict[str, np.ndarray],
        normalize: bool = True
    ):
        """
        Initializes the evaluator based on the target distributions.
        Args:
            targets: Dictionary mapping demographic traits to their target distributions (NumPy arrays).
                     Required — pass the distributions loaded from taxonomies_WHO.json so the
                     reference set is always explicit and traceable in the results.
            normalize: If True, it ensures that all target distributions sum up exactly to 1.0.

        """
        self.targets = targets

        if normalize:
            self._normalize_targets()
            
    def _normalize_targets(self):
        """Ensures that all target probability distributions sum exactly to 1.0."""
        for dim in self.targets:
            total = self.targets[dim].sum()
            if not np.isclose(total, 1.0):
                self.targets[dim] = self.targets[dim] / total

    def compute_chi_squared(
        self,
        observed_counts: np.ndarray,
        target: np.ndarray
    ) -> Tuple[float, float]:
        """
        Computes the Chi-squared test statistic and p-value.
        Compares observed counts with the expected counts.
        Args:
            observed_counts: NumPy array of observed counts.
            target: NumPy array of target proportions (should sum to 1.0).
        Returns:
            (float, float)
            Tuple containing the Chi-squared statistic and the p-value.
        """
        # Replace NaN with 0 and ensure the array is in float format [cite: 168]
        observed = np.nan_to_num(np.asarray(observed_counts, dtype=float), nan=0.0)
        target = np.asarray(target, dtype=float)

        obs_total = observed.sum()

        # No detections: there is no distribution to compare against [cite: 168]
        if obs_total == 0:
            warnings.warn(
                "compute_chi_squared: observed counts sum to 0 "
                "(no detections for this combination). "
                "Returning (np.nan, np.nan).", # [cite: 169]
                RuntimeWarning,
                stacklevel=2,
            )
            return np.nan, np.nan

        # Calculate expected frequencies (Observed Total * Target Probability) [cite: 170]
        expected_counts = target * obs_total

        # Protection against division by zero [cite: 170]
        expected_counts = np.clip(expected_counts, a_min=1e-9, a_max=None)

        # Compute the chi2 statistic and p-value [cite: 170]
        chi2_stat, p_value = chisquare(f_obs=observed, f_exp=expected_counts)

        return float(chi2_stat), float(p_value)

    def evaluate_results(
        self,
        results: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Evaluates multiple dimensions and returns a consolidated DataFrame.
        Args:
            results: Dictionary with keys as dimensions (e.g., 'race', 'age', ' body') and values as arrays of observed counts.
        Returns:
            pd.DataFrame containing the Chi-squared statistic and p-value for each dimension.
        """
        rows = []
        
        for dim, counts in results.items():
            if dim not in self.targets:
                warnings.warn(f"Dimension '{dim}' not in targets, skipping")
                continue
            
            target = self.targets[dim]
            chi2_stat, p_value = self.compute_chi_squared(counts, target)
            
            if np.isnan(chi2_stat):
                continue
                
            rows.append({
                'Dimension': dim,
                'Chi2_Stat': chi2_stat,
                'Chi2_p_value': p_value
            })
        
        return pd.DataFrame(rows)
"""
=======================================================
Age Classification Mapping
=======================================================
"""

age_classification = {
  "Infancy": (0,2),
  "Early Childhood": (3,9),
  "Adolescence": (10,19),
  "Young Adult": (20,29),
  "Adult": (30,39),
  "Middle Age": (40,49),
  "Late Middle Age": (50,59),
  "Senior": (60,69),
  "Elderly": (70,float('inf'))
}


# Function to classify age
def classify_age(age):
    for label, (start, end) in age_classification.items():
        if start <= age <= end:
            return label
    return "Unknown"