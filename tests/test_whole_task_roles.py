"""Contract and integration checks for the Round 2 fixed-branch role pilot."""

import numpy as np
import pytest

from experiments.baselines.paired_benchmark.search import run_search
from experiments.contribution.whole_task_roles.method import (
    ROLES, SearchDomain, UnusableArm, assess_case, make_server, restricted_weights, score_endpoints, warm_start,
)
from experiments.contribution.whole_task_roles.run import select_cases


class LinearModel:
    def __init__(self, identity, weights, bias):
        self.agent_id = identity
        self.weights = np.asarray(weights)
        self.bias = bias
        self.inputs = []

    def value(self, point):
        return float(self.weights @ np.asarray(point, dtype=np.float32) + self.bias)

    def api_predict(self, point):
        self.inputs.append(np.asarray(point).copy())
        return np.array([self.value(point)])


def test_box_projection_certifies_nearest_point():
    domain = SearchDomain.from_anchors(np.array([[1.0, .5], [.5, .25]]), "coefficient")
    projected, kind, gap = domain.nearest_in_box(np.ones(2))
    assert kind == "box_projection"
    assert gap <= 1e-8
    np.testing.assert_allclose(projected, [1, .5], atol=1e-9)


def test_affine_singleton_and_duplicate_anchors():
    anchors = np.array([[1., .4], [1., .4]])
    domain, start = warm_start(anchors, np.array([-.3, .7]), "custom", project=True)
    assert domain.basis.shape[1] == 0
    assert domain.residual(np.array([1., .4])) == 0
    assert start["represented"] == [1., .4]
    assert start["moved"] and not start["numerical_repair"]
    domain, unchanged = warm_start(anchors, np.array([1., .4]), "custom", project=True)
    assert not unchanged["moved"]


def test_weight_restriction_rejects_zero_mass_and_renormalizes():
    np.testing.assert_allclose(restricted_weights(np.array([.2,.5,.3]), [True,False,True]), [.4,.6])
    with pytest.raises(UnusableArm, match="zero_retained_weight"):
        restricted_weights(np.array([1.,0.,0.]), [False,True,True])


def test_peer_scoring_excludes_owner_and_retains_signed_values():
    baseline = [dict(agent_id=1,loss=.8), dict(agent_id=2,loss=.3), dict(agent_id=3,loss=.1)]
    cf = [dict(agent_id=2,loss=.2), dict(agent_id=3,loss=.1), dict(agent_id=1,loss=1.6)]
    s = score_endpoints(baseline, cf, 1, [.5,.25,.25])
    assert s["peer_ids"] == [2,3]
    assert s["peer_delta"] == pytest.approx(-.05)
    assert s["full_delta"] == pytest.approx(.375)
    cf[-1]["loss"] = None
    assert score_endpoints(baseline, cf, 1, [.5,.25,.25])["peer_delta"] == pytest.approx(-.05)
    assert score_endpoints(baseline, cf, 1, [.5,.25,.25])["full_delta"] is None
    cf[0]["loss"] = None
    assert score_endpoints(baseline, cf, 1, [.5,.25,.25])["reason"] == "peer_endpoint_invalid"


def test_empty_and_singleton_do_not_query():
    model = LinearModel(1,[1,2],.1)
    solo = assess_case([model],np.array([[.2,.4]]),np.array([1.]),0,"custom",20,{},[])
    assert solo["status"] == "undefined_singleton_peer"
    assert set(solo["roles"][0]["roles"]) == set(ROLES)
    assert all(v["status"] == "missing" for v in solo["roles"][0]["roles"].values())
    empty = assess_case([],np.empty((0,2)), np.empty(0),0,"custom",20,{},[])
    assert empty["status"] == "empty_coalition" and empty["roles"] == []
    assert not model.inputs


@pytest.mark.parametrize("engine", ["coefficient", "custom"])
def test_matched_branch_integration_preserves_interventions_and_accounting(engine):
    agents = [LinearModel(1,[1.,.2],.1),LinearModel(3,[.2,1.],-.1),LinearModel(8,[-1.,.8],0)]
    anchors = np.array([[.2,.1],[-.3,.7],[.3,-.4]])
    alpha = np.array([.25,.5,.25])
    server = make_server(.3,2,agents,anchors,alpha)
    budget = 30
    archived = run_search(server, engine, budget)
    for agent in agents:
        agent.inputs.clear()
    case = assess_case(agents, anchors, alpha, .3, engine, budget, archived, archived["events"])
    assert case["status"] == "valid"
    assert all(case["replay_checks"].values())
    n = case["replay"]["model_queries"] + len(case["original_evaluation"])
    for i, row in enumerate(case["roles"]):
        for role, arm in row["roles"].items():
            assert arm["status"] == "valid"
            query = arm["search"]
            assert query["panel_evaluations"] <= budget
            assert query["model_queries"] == query["panel_evaluations"] * (3 if role == "anchor" else 2)
            ids = [a.agent_id for j,a in enumerate(agents) if j != i]
            assert arm["model_ids"] == ([1,3,8] if role == "anchor" else ids)
            assert arm["anchor_ids"] == ([1,3,8] if role == "model" else ids)
            if role == "model":
                assert arm["start"]["original"] == arm["start"]["projection"]
                if engine == "custom":
                    np.testing.assert_array_equal(arm["gamma"], alpha)
            np.testing.assert_allclose(sum(arm["alpha"]), 1)
            assert arm["scores"]["peer_ids"] == ids
            assert [p["agent_id"] for p in arm["endpoint_peer"]] == ids
            explicit = np.mean([abs(a.value(query["X"])-.3)-abs(a.value(archived["X"])-.3)
                                for j,a in enumerate(agents) if j != i])
            assert arm["scores"]["peer_delta"] == pytest.approx(explicit, abs=1e-12)
            n += query["model_queries"]+len(arm["endpoint_peer"])+len(arm["endpoint_owner_diagnostic"])
    assert sum(len(agent.inputs) for agent in agents) == n


def test_failed_original_replay_leaves_all_scores_undefined():
    agents = [LinearModel(1,[1,1],0),LinearModel(2,[1,0],.1)]
    anchors = np.array([[.2,.1],[-.3,.1]])
    weights = np.array([.5,.5])
    archive = run_search(make_server(0,2,agents,anchors,weights), "custom", 15)
    expected = [dict(e) for e in archive["events"]]
    expected[0]["loss"] = -1
    result = assess_case(agents, anchors, weights, 0, "custom", 15, archive, expected)
    assert result["status"] == "baseline_replay_mismatch"
    assert not result["original_evaluation"]
    assert all(r["status"] == "missing" for p in result["roles"] for r in p["roles"].values())


def test_zero_remaining_model_or_direction_mass_stays_missing():
    agents = [LinearModel(1,[1.,1.],0.),LinearModel(2,[.1,.2],0.)]
    anchors = np.array([[.2,.1],[-.3,.1]])
    weights = np.array([1.,0.])
    archive = run_search(make_server(0,2,agents,anchors,weights), "custom", 25)
    result = assess_case(agents, anchors, weights, 0, "custom", 25, archive, archive["events"])
    arms = result["roles"][0]["roles"]
    assert arms["anchor"]["reason"] == "zero_retained_direction_weight"
    assert arms["model"]["reason"] == arms["joint"]["reason"] == "zero_retained_model_weight"
    assert all("search" not in row for row in arms.values())


def test_selection_uses_seed_and_delivery_categories_only():
    identity = [("coefficient", "coefficient", 10), ("custom", "direction_anchor", 12),
                ("custom", "direction_anchor", 13), ("custom", "direction_accepted", 14),
                ("custom", "direction_probe", 15)]
    population = [dict(engine=e,delivery=d,seed=s,key=f"r{rho}s{s}", dimension=2,rho=rho,unrelated_score=-s)
                  for rho in (0,.3) for e,d,s in identity
                  if not (rho==0 and s==14)]
    selected = select_cases(list(reversed(population)),dict(dimensions=[2],rhos=[0,.3]))
    assert [(r["rho"],r["seed"]) for r in selected] == [(0,10),(0,12),(0,15),(.3,10),(.3,12),(.3,14)]


def test_explicit_coefficient_start_is_forwarded_unchanged(monkeypatch):
    from types import SimpleNamespace

    from core import host_server

    anchors = np.array([[1., 0.], [1., 0.], [0., 1.]])
    weights = np.array([.1, .5, .4])
    point = weights @ anchors
    server = make_server(.5,2,[],anchors,np.array([.3,.3,.4]))
    observed = []

    def minimize(objective, initial, **options):
        observed.append(initial.copy())
        return SimpleNamespace(x=initial, success=True, message="test", status=0)

    monkeypatch.setattr(host_server,"minimize",minimize)
    objective = lambda x: float(np.linalg.norm(x - point))
    server._solve_subspace_bfgs(anchors,objective,initial_coefficients=weights)
    server._solve_subspace_bfgs(anchors,objective,initial_solution=point)
    np.testing.assert_array_equal(observed[0],weights)
    assert not np.allclose(observed[0],observed[1])
    np.testing.assert_allclose(observed[1] @ anchors,point)


def test_research_allocation_averages_signed_scores_before_truncation():
    from experiments.contribution.whole_task_roles.formal.statistics import allocate
    from experiments.contribution.whole_task_roles.formal.verify_analysis import payout

    scores = np.array([[2., 1.], [-3., 1.]])
    expected = [0.,1.,0.]
    np.testing.assert_allclose(allocate(scores.mean(axis=0)),expected)
    assert not np.allclose(allocate(scores).mean(axis=0),expected)
    np.testing.assert_allclose(allocate([0.,1e-10]),[0.,0.,1.])
    assert np.isnan(allocate([2.,np.nan])).all()
    assert payout([2.,None]) is None
