"""Fixed-branch, participant-role counterfactuals under the original panel budget."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize

from core.host_server import HostServer
from experiments.baselines.paired_benchmark.search import BudgetExhausted, PanelOracle, run_search


GEOMETRY_TOL = 1e-8
IDENTITY_TOL = 1e-10
ROLES = ("anchor", "model", "joint")


class UnusableArm(ValueError):
    """A defined intervention lacks feasible inputs for an observed role score."""


@dataclass
class SearchDomain:
    origin: np.ndarray
    basis: np.ndarray

    @classmethod
    def from_anchors(cls, anchors, engine):
        if engine not in ("coefficient", "custom"):
            raise ValueError(f"Unsupported fixed branch: {engine}")
        if len(anchors) == 0:
            raise UnusableArm("empty_reduced_anchors")
        origin = anchors.mean(0) if engine == "custom" else np.zeros(anchors.shape[1])
        # The difference matrix gives a translation-independent affine rank.
        matrix = anchors[1:] - anchors[0] if engine == "custom" else anchors
        _, singular, vectors = np.linalg.svd(matrix, full_matrices=False)
        threshold = max(matrix.shape) * singular[0] * np.finfo(float).eps if len(singular) else 0
        return cls(origin, vectors[singular > threshold].T)

    def span_projection(self, point):
        return self.origin + self.basis @ (self.basis.T @ (point - self.origin))

    def residual(self, point):
        return float(np.linalg.norm(point - self.span_projection(point), ord=np.inf))

    def nearest_in_box(self, point):
        if box_feasible(point) and self.residual(point) <= IDENTITY_TOL:
            return point.copy(), "unchanged", 0.0
        orthogonal = self.span_projection(point)
        if box_feasible(orthogonal):
            return orthogonal, "orthogonal", 0.0
        if not self.basis.shape[1]:
            raise UnusableArm("infeasible_singleton_domain")
        coords = self.basis.T @ (point - self.origin)
        lower, upper = -1 - self.origin, 1 - self.origin
        result = minimize(lambda z: .5*np.dot(z-coords, z-coords),
                          np.zeros_like(coords), jac=lambda z: z-coords, method="SLSQP",
                          constraints=[LinearConstraint(self.basis, lower, upper)],
                          options={"ftol": 1e-12, "maxiter": 200})
        projected = self.origin + self.basis @ result.x
        if not result.success or not np.isfinite(projected).all() or max(abs(projected)) > 1 + GEOMETRY_TOL:
            raise UnusableArm("projection_failed")
        # First-order condition for the strictly convex projection: find the
        # largest possible gain in the linearization over the feasible domain.
        gradient = result.x - coords
        check = linprog(gradient, A_ub=np.r_[self.basis, -self.basis], b_ub=np.r_[upper, -lower],
                        bounds=[(None, None)] * len(coords), method="highs")
        gap = max(0.0, float(gradient @ result.x - check.fun)) if check.success else np.inf
        if gap > GEOMETRY_TOL:
            raise UnusableArm("projection_certificate_failed")
        return projected, "box_projection", gap


def box_feasible(point):
    return np.isfinite(point).all() and np.max(np.abs(point), initial=0) <= 1


def restricted_weights(weights, mask):
    retained = weights[mask]
    total = retained.sum()
    if not total > 0:
        raise UnusableArm("zero_retained_weight")
    return retained / total


def warm_start(anchors, original_start, engine, project, coefficients_original=None):
    domain = SearchDomain.from_anchors(anchors, engine)
    if project:
        requested, projection_kind, gap = domain.nearest_in_box(original_start)
    else:
        requested, projection_kind, gap = original_start.copy(), "unchanged", 0.0
    supplied = requested.copy()
    coefficients = None
    represented = supplied
    repaired = False
    for trial in range(2):
        if engine == "coefficient":
            coefficients = (np.linalg.lstsq(anchors.T, supplied, rcond=None)[0] if project
                            else (np.asarray(coefficients_original) if coefficients_original is not None
                                  else np.full(len(anchors), 1 / len(anchors))))
            represented = coefficients @ anchors
        if box_feasible(represented):
            break
        if (trial or not project or not np.isfinite(represented).all()
                or max(abs(represented)) > 1 + GEOMETRY_TOL):
            raise UnusableArm("warm_start_outside_box")
        supplied += 1e-10 * (domain.origin - supplied)
        represented = supplied
        repaired = True
    if (domain.residual(represented) > GEOMETRY_TOL
            or np.linalg.norm(represented - requested, ord=np.inf) > GEOMETRY_TOL):
        raise UnusableArm("warm_start_representation_mismatch")
    displacement = float(np.linalg.norm(requested-original_start))
    return domain, dict(original=original_start.tolist(), projection=requested.tolist(), supplied=supplied.tolist(),
                        represented=represented.tolist(), coefficients=None if coefficients is None else coefficients.tolist(),
                        projection_kind=projection_kind, projection_gap=gap, moved=displacement > IDENTITY_TOL,
                        projection_distance=displacement, numerical_repair=repaired,
                        rank=domain.basis.shape[1])


def make_server(target, dimension, agents, anchors, weights):
    server = HostServer(target, dimension, constraint_mode="box_constrained", coefficient_eps=1e-5)
    server.trusted_agents = agents
    server.I_list = np.asarray(anchors, dtype=float)
    server.alphas = np.asarray(weights, dtype=float)
    return server


def re_solve(server, engine, budget, direction_weights, warm, coefficients=None, trace_states=False):
    started = perf_counter()
    oracle = PanelOracle(server, budget, engine)
    succeeded = False
    reason = "solver_completed"
    message = ""
    states = []

    def observe(point):
        states.append(point.tolist())
        return oracle(point)

    try:
        if engine == "coefficient":
            solution = server._solve_subspace_bfgs(server.I_list, oracle, history_metric=oracle,
                                                  initial_solution=warm, initial_coefficients=coefficients)
        elif engine == "custom":
            solution = server._solve_subspace_custom(server.I_list, oracle, num_iterations=30,
                                                     direction_weights=direction_weights,
                                                     history_metric=observe if trace_states else oracle,
                                                     initial_solution=warm)
        else:
            raise ValueError("Unknown engine")
        succeeded, message = bool(solution["success"]), str(solution["message"])
        if not succeeded:
            reason = "solver_unsuccessful"
    except BudgetExhausted:
        reason = "budget_exhausted"
    except Exception as exc:
        reason, message = "solver_or_model_error", repr(exc)
    return dict(method=engine, X=None if oracle.best is None else oracle.best["X"],
                loss=None if oracle.best is None else oracle.best["loss"],
                optimizer_success=succeeded, stop_reason=reason, message=message,
                panel_evaluations=oracle.panel_evaluations, model_queries=oracle.model_queries,
                events=oracle.events, direction_states=states, seconds=perf_counter()-started)


def check_branch(run, domain, expected_start, weights, target, budget):
    if run["stop_reason"] == "solver_or_model_error":
        return "solver_or_model_error"
    counted = [event for event in run["events"] if event["counted"]]
    if (len(counted) != run["panel_evaluations"] or len(counted) > budget
            or sum(event["model_queries"] for event in counted) != run["model_queries"]):
        return "panel_or_query_count_mismatch"
    if not counted:
        return "no_finite_observed_endpoint"
    if (not run["events"][0]["counted"]
            or np.linalg.norm(np.asarray(counted[0]["X"]) - expected_start, ord=np.inf) > IDENTITY_TOL):
        return "first_panel_start_mismatch"
    normalized = weights / weights.sum()
    for event in counted:
        x = np.asarray(event["X"])
        preds = np.asarray(event["predictions"], dtype=float)
        if (event["loss"] is None or len(preds) != len(weights) or event["model_queries"] != len(weights)
                or not np.isfinite(preds).all()):
            return "incomplete_or_nonfinite_panel"
        if (not box_feasible(x) or domain.residual(x) > GEOMETRY_TOL
                or x.astype(np.float32).tolist() != event["wire_X"]
                or not np.isclose(normalized @ abs(preds-target), event["loss"], rtol=0, atol=1e-12)):
            return "panel_geometry_or_loss_mismatch"
    best = min(counted, key=lambda e: e["loss"])
    if run["X"] != best["X"] or run["loss"] != best["loss"]:
        return "best_observed_point_mismatch"
    return None


def replies(agents, x, target):
    result = []
    for agent in agents:
        error = None
        loss = None
        try:
            value = float(np.asarray(agent.api_predict(np.asarray(x, dtype=np.float32))).reshape(-1)[0])
            if np.isfinite(value):
                loss = abs(value-target)
            else:
                error = "nonfinite_endpoint_prediction"
        except Exception as exc:
            error = repr(exc)
        result.append(dict(agent_id=agent.agent_id, loss=loss, error=error))
    return result


def score_endpoints(original, counterfactual, owner, alpha):
    base = {r["agent_id"]: r["loss"] for r in original}
    alternative = {r["agent_id"]: r["loss"] for r in counterfactual}
    if set(base) != set(alternative) or owner not in base:
        raise ValueError("Endpoint evaluator model sets differ")
    peers = [i for i in base if i != owner]
    if not peers or any(base[i] is None or alternative[i] is None for i in peers):
        return dict(reason="peer_endpoint_invalid", peer_ids=peers, peer_delta=None, full_delta=None)
    peer_before = float(np.mean([base[i] for i in peers]))
    peer_after = float(np.mean([alternative[i] for i in peers]))
    own_delta = None if base[owner] is None or alternative[owner] is None else alternative[owner]-base[owner]
    full_delta = None if own_delta is None else float(sum(w*(alternative[i]-base[i]) for w, i in zip(alpha, base)))
    return dict(reason=None, peer_ids=peers, peer_before=peer_before, peer_after=peer_after,
                peer_delta=peer_after-peer_before, full_delta=full_delta, own_delta=own_delta)


def assess_case(agents, anchors, alpha, target, engine, budget, archived, archived_events, *,
                crossed_start=None, coefficients=None, supplied_replay=None):
    k = len(agents)
    original_start = crossed_start if crossed_start is not None else anchors.mean(0) if k else None
    by_owner = [dict(owner=a.agent_id, roles={}) for a in agents]
    result = dict(replay=None, replay_checks={}, original_evaluation=[], roles=by_owner,
                  status="valid")
    if k == 0:
        result["status"] = "empty_coalition"
        return result
    if k == 1:
        result["status"] = "undefined_singleton_peer"
        for role in ROLES:
            by_owner[0]["roles"][role] = dict(status="missing", reason=result["status"])
        return result

    server = make_server(target, anchors.shape[1], agents, anchors, alpha)
    replay = supplied_replay if supplied_replay is not None else run_search(server, engine, budget)
    result["replay"] = replay
    fields = ("X", "loss", "panel_evaluations", "model_queries", "stop_reason", "success")
    checks = {name: replay[name] == archived[name] for name in fields}
    checks["ordered_trace"] = replay["events"] == archived_events
    domain, init = warm_start(anchors, original_start, engine, project=False, coefficients_original=coefficients)
    replay_error = check_branch(replay, domain, np.asarray(init["represented"]), alpha, target, budget)
    checks["geometry_and_cost"] = replay_error is None
    result.update(replay_checks=checks, original_start=init)

    if not all(checks.values()):
        result.update(status="baseline_replay_mismatch", baseline_error=replay_error)
        for item in by_owner:
            item["roles"] = {role: dict(status="missing", reason=result["status"]) for role in ROLES}
        return result

    endpoint = np.asarray(archived["X"])
    baseline_eval = replies(agents, endpoint, target)
    result["original_evaluation"] = baseline_eval
    original_pred = next(e["predictions"] for e in archived_events
                         if e.get("X") == archived["X"] and e.get("loss") == archived["loss"])
    result["fresh_original_matches_trace"] = all(r["loss"] == abs(value-target)
                                                 for r, value in zip(baseline_eval, original_pred))
    if not result["fresh_original_matches_trace"]:
        result["status"] = "baseline_endpoint_reply_mismatch"
        for item in by_owner:
            item["roles"] = {role: dict(status="missing", reason=result["status"]) for role in ROLES}
        return result

    for i, owner in enumerate(by_owner):
        for role in ROLES:
            arm = solve_role(agents, anchors, alpha, target, engine, budget, original_start,
                             coefficients, i, role, crossed_start is not None)
            if arm["status"] == "searched":
                assess_endpoint(arm, agents, baseline_eval, target, alpha, i)
            owner["roles"][role] = arm
            if arm["status"] != "valid":
                result["status"] = "incomplete_roles"
    return result


def solve_role(agents, anchors, alpha, target, engine, budget, original_start,
               coefficients, index, role, explicit_start=False):
    mask = np.arange(len(agents)) != index
    drop_anchor, drop_model = role != "model", role != "anchor"
    kept_anchors = anchors[mask] if drop_anchor else anchors
    selected_agents = [a for a, keep in zip(agents, mask) if keep] if drop_model else agents
    record = dict(status="missing", panel_cap=budget,
                  anchor_ids=[a.agent_id for j,a in enumerate(agents) if not drop_anchor or j != index],
                  model_ids=[a.agent_id for a in selected_agents])
    try:
        try:
            model_weights = restricted_weights(alpha, mask) if drop_model else alpha
        except UnusableArm as exc:
            raise UnusableArm("zero_retained_model_weight") from exc
        try:
            gamma = (restricted_weights(alpha, mask) if drop_anchor else alpha) if engine == "custom" else None
        except UnusableArm as exc:
            raise UnusableArm("zero_retained_direction_weight") from exc
        started = perf_counter()
        domain, init = warm_start(kept_anchors, original_start, engine, project=drop_anchor,
                                  coefficients_original=coefficients)
        record.update(start=init, setup_seconds=perf_counter()-started, alpha=model_weights.tolist(),
                      gamma=None if gamma is None else gamma.tolist())
        server = make_server(target, anchors.shape[1], selected_agents, kept_anchors, model_weights)
        warm = np.asarray(init["supplied"]) if drop_anchor or explicit_start and engine == "custom" else None
        explicit_beta = coefficients if not drop_anchor and engine == "coefficient" else None
        run = re_solve(server, engine, budget, gamma, warm, explicit_beta)
        record["search"] = run
        fail = check_branch(run, domain, np.asarray(init["represented"]), model_weights, target, budget)
        if fail is not None:
            raise UnusableArm(fail)
        record["status"] = "searched"
    except UnusableArm as exc:
        record["reason"] = str(exc)
    return record


def assess_endpoint(arm, agents, baseline, target, alpha, index):
    started = perf_counter()
    point = arm["search"]["X"]
    peer_responses = replies([a for j,a in enumerate(agents) if j != index], point, target)
    own_response = replies([agents[index]], point, target)
    score = score_endpoints(baseline, peer_responses + own_response, agents[index].agent_id, alpha/alpha.sum())
    arm.update(endpoint_peer=peer_responses, endpoint_owner_diagnostic=own_response,
               scores=score, scoring_seconds=perf_counter()-started)
    arm["status"] = "missing" if score["reason"] else "valid"
    if score["reason"]:
        arm["reason"] = score["reason"]
