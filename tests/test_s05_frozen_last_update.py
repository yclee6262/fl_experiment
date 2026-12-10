"""Numerical tests for the frozen last-update adapter, using analytic panels."""

import io

import numpy as np
import pytest

from experiments.contribution.displacement_reassessment.s05 import (
    InvalidArm, Meter, one_update, replay_checks, role_server,
)


class LinearModel:
    def __init__(self, owner, slope=1.):
        self.agent_id, self.slope = owner, slope

    def api_predict(self, point):
        return np.array([self.slope * point[0]-0.8])


def test_last_update_returns_accepted_step_rather_than_anchor_scan_best():
    job = {"target":0.,"dimension":2}
    panel = [LinearModel(1),LinearModel(2)]
    a = np.array([[.8,0.],[-.5,0.]])
    host = role_server(job,panel,a,np.array([.5,.5]))
    result = one_update(host,np.zeros(2),.1,"secant",32)
    assert result["termination"]=="accepted"
    np.testing.assert_allclose(result["endpoint"],[.1,0])
    assert min(p["loss"] for p in result["events"]) < result["loss"]


def test_role_removal_keeps_round_start_outside_reduced_affine_span():
    job={"target":0.,"dimension":2}
    nodes=[LinearModel(1),LinearModel(2),LinearModel(3)]
    a=np.array([[0.,.8],[.8,0.],[-.5,0.]])
    alpha=np.ones(3)/3
    x=np.array([0.,.2])
    A=role_server(job,nodes,a,alpha,0,"A")
    J=role_server(job,nodes,a,alpha,0,"J")
    assert len(A.trusted_agents)==3 and len(A.I_list)==2
    assert len(J.trusted_agents)==len(J.I_list)==2
    reply=one_update(A,x,.1,"dynamic",32)
    assert reply["status"]=="valid"
    np.testing.assert_equal(reply["events"][0]["X"],x)
    assert reply["endpoint"][1]>0


def test_meter_and_replay_fail_without_relaxing_requirements():
    buf=io.StringIO()
    m=Meter({"replay":1},1,buf)
    assert m.query("key","replay",1,"full",LinearModel(1),[0.,0.]) == pytest.approx(-.8)
    with pytest.raises(InvalidArm,match="budget"):
        m.query("key","replay",1,"full",LinearModel(1),[0.,0.])
    assert len(buf.getvalue().strip().splitlines())==1
    actual=dict(endpoint=[.125,0.],loss=.5,before_loss=.55,attempt=2,termination="accepted")
    saved=dict(original_end=[.125,0.],loss_after=.5,loss_before=.55,attempt=1,accepted_panel=4)
    trace=dict(events=[dict(panel_index=4,wire_X=[.125,0.])])
    result=replay_checks(actual,saved,trace,dict(point_inf_atol=1e-8,loss_atol=1e-10))
    assert not result["valid"]
    assert not result["checks"]["same_attempt"]
