import pytest
from experiments.contribution.round5_reproduction.run import baselines, evaluate, TAU, valid

def test_cutoff_and_sign_only():
    b=baselines([TAU,2*TAU,1])
    assert b['Uniform-positive']==[0,.5,.5,0]
    assert b['Uniform-all']==[1/3]*3+[0]
    assert b['All-reserve']==[0,0,0,1]
    assert b['U-Pred'][2]>.99
    assert baselines([0,-1])['Uniform-positive']==[0,0,1]

def test_missing_is_not_reserve():
    for x in ([],[float('nan'),0],[1,float('inf')]):
        with pytest.raises(ValueError):
            baselines(x)
    with pytest.raises(ValueError):
        valid([-1,2])

def test_prediction_cancellation():
    s=dict(target=0,panel=[3,4],weights_e=[.75,.25],roster=[1,2],alpha=[.5,.5])
    x=evaluate(dict(x=[0,0],truth=0,external=[-1,1],internal_abs=[1,1]),s)
    assert (x['U'],x['U-Pred'],x['E-Pred'])==(1,0,.5)
