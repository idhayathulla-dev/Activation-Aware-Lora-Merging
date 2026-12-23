"""
Phase H.4: Statistical Integrity Audit for Collected Calibration Activations.
"""

from typing import Any, Dict, List
import torch


def audit_activation_statistics(
    per_task_results: Dict[str, Dict[str, Any]],
    balanced_results: Dict[str, Dict[str, Any]],
    expected_num_modules: int = 48,
    expected_d_in: int = 896,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-7
) -> Dict[str, Any]:
    """
    Verifies all mathematical and structural invariants of collected activation statistics:
      - Expected target module count and input dimension
      - Positive valid token counts
      - Finite values (no NaN or Inf)
      - Matrix symmetry within sym_tol
      - Positive semidefiniteness within numerical tolerance
      - Parameter immutability and hook cleanup flags
    """
    violations: List[str] = []
    summary: Dict[str, Any] = {}

    for model_name, task_dict in per_task_results.items():
        summary[model_name] = {}
        for task_name, res in task_dict.items():
            mod_stats = res.get("module_stats", {})
            n_mods = len(mod_stats)
            if n_mods != expected_num_modules:
                violations.append(
                    f"{model_name}/{task_name}: expected {expected_num_modules} modules, got {n_mods}"
                )
            if not res.get("hooks_removed", False):
                violations.append(f"{model_name}/{task_name}: hooks_removed is False")
            if not res.get("parameters_unchanged", False):
                violations.append(f"{model_name}/{task_name}: parameters_unchanged is False")

            min_eig_m2_all = float("inf")
            min_eig_sig_all = float("inf")
            max_sym_err = 0.0
            all_finite = True

            for mod_name, ms in mod_stats.items():
                if ms["d_in"] != expected_d_in:
                    violations.append(
                        f"{model_name}/{task_name}/{mod_name}: d_in={ms['d_in']} != {expected_d_in}"
                    )
                if ms["token_count"] <= 0:
                    violations.append(
                        f"{model_name}/{task_name}/{mod_name}: non-positive token_count={ms['token_count']}"
                    )
                diag = ms["diagnostics"]
                if not diag["all_finite"]:
                    all_finite = False
                    violations.append(f"{model_name}/{task_name}/{mod_name}: non-finite values")
                max_sym_err = max(
                    max_sym_err,
                    diag["symmetry_error_uncentered"],
                    diag["symmetry_error_centered"]
                )
                if diag["symmetry_error_uncentered"] > sym_tol or diag["symmetry_error_centered"] > sym_tol:
                    violations.append(
                        f"{model_name}/{task_name}/{mod_name}: symmetry error exceeded {sym_tol}"
                    )

                min_eig_m2_all = min(min_eig_m2_all, diag["min_eigenvalue_uncentered"])
                min_eig_sig_all = min(min_eig_sig_all, diag["min_eigenvalue_centered"])
                tol_m2 = psd_tol * max(diag["max_eigenvalue_uncentered"], 1.0)
                tol_sig = psd_tol * max(diag["max_eigenvalue_centered"], 1.0)
                if diag["min_eigenvalue_uncentered"] < -tol_m2:
                    violations.append(
                        f"{model_name}/{task_name}/{mod_name}: M2 min eig {diag['min_eigenvalue_uncentered']:.3e} < -{tol_m2:.3e}"
                    )
                if diag["min_eigenvalue_centered"] < -tol_sig:
                    violations.append(
                        f"{model_name}/{task_name}/{mod_name}: Sigma min eig {diag['min_eigenvalue_centered']:.3e} < -{tol_sig:.3e}"
                    )

            summary[model_name][task_name] = {
                "num_modules": n_mods,
                "valid_token_count": res["valid_token_count"],
                "all_finite": all_finite,
                "max_symmetry_error": max_sym_err,
                "min_eigenvalue_uncentered": min_eig_m2_all,
                "min_eigenvalue_centered": min_eig_sig_all,
            }

    balanced_summary: Dict[str, Any] = {}
    for model_name, b_res in balanced_results.items():
        mod_stats = b_res.get("module_stats", {})
        all_finite = all(ms["diagnostics"]["all_finite"] for ms in mod_stats.values())
        min_eig_m2 = min(ms["diagnostics"]["min_eigenvalue_uncentered"] for ms in mod_stats.values())
        min_eig_sig = min(ms["diagnostics"]["min_eigenvalue_centered"] for ms in mod_stats.values())
        if not all_finite:
            violations.append(f"{model_name}/balanced: non-finite values detected")
        balanced_summary[model_name] = {
            "num_modules": len(mod_stats),
            "total_valid_tokens": b_res["total_valid_tokens"],
            "per_task_token_counts": b_res["per_task_token_counts"],
            "all_finite": all_finite,
            "min_eigenvalue_uncentered": min_eig_m2,
            "min_eigenvalue_centered": min_eig_sig,
        }

    return {
        "audit_passed": (len(violations) == 0),
        "violations": violations,
        "per_task_summary": summary,
        "task_balanced_summary": balanced_summary,
    }
