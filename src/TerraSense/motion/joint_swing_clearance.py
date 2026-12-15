"""Solve the workbench swing-height spline with simultaneous active constraints."""
from __future__ import annotations

import numpy as np


LIMIT = 50_000
DUAL_LIMIT = 1e-8


def _check_solution(normal, rhs, a, h, allowed, x, dual, tol):
    """Read back every row and repeat the original projected multiplier sweep."""
    inv_a = np.linalg.solve(normal, a.T).T
    diag = np.einsum("ij,ij->i", a, inv_a)
    use = diag > 1e-11
    residual = h - a @ x
    failed = (residual - allowed) > tol
    change = 0.
    trial = x.copy()
    for j in np.flatnonzero(use & ((residual > -1e-5) | (dual > 0))):
        step = max(-dual[j], (h[j]-a[j] @ trial)/diag[j])
        trial += step*inv_a[j]
        change = max(change, abs(step))
    stationarity = np.max(abs(normal @ x - rhs - a.T @ dual), initial=0.)
    complementarity = np.max(abs(residual * dual), initial=0.)
    valid = (np.all(np.isfinite(x)) and np.all(dual >= 0) and not np.any(failed)
             and np.max(residual[use], initial=0.) <= tol
             and np.max((h-a@trial)[use], initial=0.) <= tol
             and change <= DUAL_LIMIT and stationarity <= DUAL_LIMIT
             and complementarity <= DUAL_LIMIT)
    return dict(feasible=bool(valid), converged=bool(valid), rows=len(h),
                failing_row_count=int(failed.sum()), failed_indices=np.flatnonzero(failed).tolist(),
                max_raw_residual_m=float(np.max(residual, initial=0.)),
                max_residual_beyond_allowance_m=float(np.max(residual-allowed, initial=0.)),
                residual_tolerance_m=tol, maximum_dual_change=float(change),
                dual_change_limit=DUAL_LIMIT, stationarity_inf=float(stationarity),
                complementarity_inf=float(complementarity), min_multiplier=float(np.min(dual, initial=0.)),
                objective=float(.5*x @ normal @ x - rhs @ x))


def solve_joint_clearance(normal, rhs, constraints, heights, *, row_metadata=None,
                          allowed_residual_m=None, tolerance_m=1e-6):
    """Solve the unmodified spline objective subject to the original lower bounds.

    Work on the dual with nonnegative multipliers. Each iteration adds the worst
    violated row and jointly solves the independent active equalities. Drop a
    multiplier only when the line from the current dual hits its zero bound.
    Recheck all constraints after each change. Singular systems fail closed.
    """
    a, h = np.asarray(constraints, float), np.asarray(heights, float)
    allowed = np.zeros_like(h) if allowed_residual_m is None else np.asarray(allowed_residual_m, float)
    if (a.ndim != 2 or h.shape != (len(a),) or allowed.shape != h.shape
            or np.any(allowed < 0.) or tolerance_m < 0 or not np.isfinite(tolerance_m)
            or any(not np.all(np.isfinite(t)) for t in (normal, rhs, a, h, allowed))):
        raise ValueError("invalid geometry or clearance bounds")
    meta = [{} for _ in h] if row_metadata is None else list(row_metadata)
    if len(meta) != len(h):
        raise ValueError("constraint metadata length mismatch")
    x0 = np.linalg.solve(normal, rhs)
    v = np.linalg.solve(normal, a.T).T
    free = np.einsum("ij,ij->i", a, v) > 1e-11
    d = h - a @ x0
    fixed_bad = ~free & (d-allowed > tolerance_m)
    dual = np.zeros(len(h))
    x = x0.copy()
    selected = []
    history = []
    failure = None
    n = 0
    if fixed_bad.any():
        failure = "fixed zero-degree-of-freedom conflict"
    while failure is None and free.any():
        violation = np.where(free, h-a@x, -np.inf)
        i = int(np.argmax(violation))
        if violation[i] <= min(tolerance_m, 1e-12):
            break
        if i in selected:
            failure = "active equality residual"
            break
        selected.append(i)
        history.append({"add": i})
        while True:
            if n >= LIMIT - 1:
                failure = "joint iteration budget reached"
                break
            n += 1
            try:
                multipliers = np.linalg.solve(a[selected] @ v[selected].T, d[selected])
            except np.linalg.LinAlgError:
                failure = "dependent active rows"
                break
            if not np.all(np.isfinite(multipliers)):
                failure = "non-finite joint solution"
                break
            if np.all(multipliers > 0):
                dual[selected] = multipliers
                x = x0 + v[selected].T @ multipliers
                break
            current = dual[selected]
            neg = np.flatnonzero(multipliers <= 0)
            denom = current[neg]-multipliers[neg]
            ratios = np.divide(current[neg], denom, out=np.zeros_like(denom), where=denom>0)
            pivot = int(np.argmin(ratios))
            alpha = float(ratios[pivot])
            dual[selected] = np.maximum(0., current + alpha*(multipliers-current))
            drop = selected.pop(int(neg[pivot]))
            dual[drop] = 0.
            history.append({"drop": drop, "alpha": alpha})
            if drop == i or not selected:
                failure = "active constraint degeneracy"
                break
        if failure is not None:
            break
    check = _check_solution(normal, rhs, a, h, allowed, x, dual, tolerance_m)
    if not check["feasible"] and failure is None:
        failure = "original projected sweep or optimality check failed"
    def describe(j):
        return dict(meta[j], row=int(j), required_correction_m=float(h[j]),
                    unmet_requirement_m=float(h[j]-a[j]@x), allowed_residual_m=float(allowed[j]))
    check.update(iteration_limit=LIMIT, iterations=n+1, joint_solves=n, active_rows=selected,
                 zero_dof_row_count=int((~free).sum()), zero_dof_conflict_count=int(fixed_bad.sum()),
                 zero_dof_rows=[describe(j) for j in np.flatnonzero(~free)],
                 failing_rows=[describe(j) for j in check["failed_indices"]], working_set_history=history)
    if failure is not None:
        check.update(feasible=False, converged=False, failure=failure)
    return x, dual, check


def solve_swing_clearance_qp(normal, rhs, constraints, heights, *, row_metadata=None,
                             allowed_residual_m=None, tolerance_m=1e-6):
    """Return the spline coefficients and diagnostics in the course-spline format."""
    coefficients, _, report = solve_joint_clearance(
        normal, rhs, constraints, heights, row_metadata=row_metadata,
        allowed_residual_m=allowed_residual_m, tolerance_m=tolerance_m,
    )
    return coefficients, report
