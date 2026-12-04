"""Stage-four scope, TV, and contract boundary tests using synthetic inputs."""

import numpy as np
import pytest

from experiments.contribution.whole_task_roles.offline.scale import money, paired_distances, select_scale
from experiments.contribution.whole_task_roles.offline.verify import independent_pairs, scalar_pool
from experiments.contribution.whole_task_roles.offline.weights_cost import crossover


def test_tv_keeps_reserve_and_computes_money():
    vectors=np.array([[.2,.8,0.],[0.,0.,1.],[.2,.8,0.],[np.nan,np.nan,np.nan]])
    distances,released,held,valid=paired_distances(vectors,np.array([0,0,1,1]),np.array([1,2,2,3]))
    np.testing.assert_array_equal(distances,[1.,0.,1.])
    np.testing.assert_array_equal(released,[False,True,False])
    np.testing.assert_array_equal(held,[False,False,False])
    np.testing.assert_array_equal(valid,[True,True,True,False])
    assert money(distances[0],500)==500 and money(1.,0)==0
    with pytest.raises(ValueError):
        money(1.1,500)


def test_missing_is_not_zero_and_economic_thresholds_are_explicit():
    assert scalar_pool([.5,np.nan]) is None
    np.testing.assert_array_equal(scalar_pool([1e-10,-3.]),[0.,0.,1.])
    unchecked=dict(m=1,cost=100,independent_validation=False,validated_excess_upper=.01,validated_tv_tolerances=[.05])
    assert select_scale([unchecked],25,500,.05,200)["role_bonus"]=="reserve"
    assert select_scale([],None,500,None,None)["state"]=="unconfigured"
    assert select_scale([],0,0,.05,100)["state"]=="zero_budget"
    assert select_scale([],None,[0,500],None,None,shared=True)["state"]=="single_positive_pool_required"


def test_second_pool_independent_and_shared_cost_validation():
    candidates=[dict(independent_validation=True,m=m,validated_excess_upper=risk,
                     validated_tv_tolerances=[.1,.1],cost=cost,joint_risk_validated=joint)
                for m,risk,cost,joint in ((1,.09,60,True),(3,.03,140,False),(5,.02,220,True))]
    assert select_scale(candidates,[50,50],[500,500],.05,230,shared=True)["m"]==5
    assert select_scale(candidates,[50,50],[500,500],.05,200,shared=True)["m"] is None
    assert select_scale(candidates,[25,50],[500,500],.05,230,shared=True)["role_bonus"]=="reserve"
    assert select_scale(candidates,[50,50],[500,500],.10,230,shared=True)["m"]==1


def test_crossings_handle_nonpositive_relative_growth():
    assert crossover(0,10,90,0)==(9,"crosses_from_below")
    assert crossover(0,10,90,10)==(None,"no_finite_positive_crossing")
    assert crossover(15,12,21,0)==(1,"already_at_or_above_at_one")


def test_disjoint_pair_counts_and_reference_do_not_create_validation():
    assert [len(independent_pairs(m)[1]) for m in (1,3,5,15)]==[105,50050,378378,0]
    corrupt=dict(m=15,cost=1,independent_validation=True,validated_excess_upper=0.,validated_tv_tolerances=[0.])
    assert select_scale([corrupt],0,500,.02,100)["role_bonus"]=="reserve"
