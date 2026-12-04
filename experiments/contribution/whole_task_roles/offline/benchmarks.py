"""N3–N6 and historical Shapley acceptance from archived outcomes only."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .inputs import REVISION, TASK8

ALPHA=Path("outputs/alpha_initialization_revised/task5_20261123/analysis_verified")
HISTORY=Path("outputs/contribution_start_stability/task11_historical_v1")


@lru_cache(maxsize=8)
def draws(n, reps, seed):
    return np.random.default_rng(seed).multinomial(n,[1/n]*n,reps).astype(float)


def interval(deltas, family, reps=200000, seed=20261123):
    values=np.asarray(deltas)
    resamples=draws(len(values),reps,seed) @ values/len(values)
    return float(values.mean()),*np.quantile(resamples,[.025,.975,.025/family,1-.025/family])


def truth(row,target):
    x=row["X"]
    assert row["status"]=="valid" and x is not None
    error=abs(sum(x)+sum(a*b for a,b in zip(x[:-1],x[1:]))-target)
    np.testing.assert_allclose(row["truth_error"],error,rtol=0,atol=1e-12)
    return row["truth_error"]


def result_values(values, controls, baseline):
    mean,lo,hi,fl,fh=values
    return dict(**controls,n=baseline.size,mean=mean,ci95_low=lo,ci95_high=hi,
                adjusted_low=fl,adjusted_high=fh,reference_mean=float(baseline.mean()),
                relative_adjusted_low=float(fl/baseline.mean()),relative_adjusted_high=float(fh/baseline.mean()))


def original_rq1(sources, originals):
    legacy=REVISION/"n3_n6_saved_v1"
    receipt=sources.json(legacy/"manifest.json")
    rows=sources.csv(legacy/"rq1_intervals.csv",receipt["outputs"]["rq1_intervals.csv"])
    by_key={(c["dimension"],c["rho"],c["seed"]):rows for c,rows in originals.values()}
    rebuilt=[]
    for record in rows:
        d,rho=int(record["dimension"]),float(record["rho"])
        ref=record["reference"]
        pairs=[by_key[d,rho,s] for s in json.loads(record["valid_seeds"])]
        assert len(pairs)==len({s for s in json.loads(record["valid_seeds"])})==30
        benchmark=np.array([truth(x[ref,400 if ref=="nelder_mead" else 0],0.) for x in pairs])
        ours=np.array([truth(x["best_of",400],0.) for x in pairs])
        calculated=interval(ours-benchmark,30)
        fields=("mean","ci95_low","ci95_high","family_low","family_high","lower_rel","upper_rel")
        np.testing.assert_allclose((*calculated,calculated[-2]/benchmark.mean(),calculated[-1]/benchmark.mean()),
                                   [float(record[f]) for f in fields],rtol=0,atol=1e-12)
        rebuilt.append(result_values(calculated,dict(target=0.,dimension=d,rho=rho,contrast="best_of-"+ref),benchmark))
    assert len(rebuilt)==30
    return rebuilt


def followup(sources,task):
    m,cases=sources.phase_one(task)
    contrasts=defaultdict(list)
    diagnostics=[]
    p=m["protocol"]
    small=task=="small_shifts"
    family=p["analysis"]["family_size_per_population"] if small else p[task]["family"]
    for c in cases:
        d=c["dimension"]
        if small:
            for b in c["offsets"]:
                gate=np.asarray(b["qualified"],bool)
                mse=np.asarray(b["mse"])
                inv=np.asarray([q["residual"] is not None and q["residual"]<=.1 for q in b["qualification"]],bool)
                np.testing.assert_array_equal(gate,(mse<=.1)&inv)
                owner=c["ids"].index(b["owner_id"])
                for t in b["targets"]:
                    q,u=[truth(t["rows"][k],t["target"]) for k in ("Q","U")]
                    key=(float(b["bias"]),float(t["target"]),"fixed_roster","Q-U")
                    contrasts[key].append((q,u))
                    if gate.all():
                        contrasts[key[:2]+("qualified_fixed_roster","Q-U")].append((q,u))
                    diagnostics.append(dict(seed=c["seed"],bias=b["bias"],target=t["target"],qualified=int(gate.all()),
                                            owner_mse=float(mse[owner]),owner_mse_pass=int(mse[owner]<=.1),
                                            owner_q_weight=t["rows"]["Q"]["alpha"][owner],
                                            q_search_calls=t["rows"]["Q"]["model_queries"],u_search_calls=t["rows"]["U"]["model_queries"]))
        elif task=="d10_initializers":
            assert d==10
            anchors=np.array(c["anchors"])
            linear=int(np.linalg.matrix_rank(anchors))
            affine=int(np.linalg.matrix_rank(anchors[1:]-anchors[0]))
            assert (linear,affine)==(c["linear_rank"],c["affine_rank"])
            for k in ("U","Q","EU"):
                r=c["rows"][k]
                truth(r,0.)
                rank=linear if r["chosen_engine"]=="coefficient" else affine
                assert rank<d
                diagnostics.append(dict(seed=c["seed"],rho=c["rho"],initializer=k,k=len(anchors),
                                        linear_rank=linear,affine_rank=affine,actual_rank=rank,
                                        winning_engine=r["chosen_engine"],calls=r["model_queries"]))
            for a in ("Q","EU"):
                contrasts[d,c["rho"],a+"-U"].append((c["rows"][a]["truth_error"],c["rows"]["U"]["truth_error"]))
        else:
            for ref in p[task]["comparators"]:
                r=c["rows"]
                asserts=(truth(r["best_of"],.5),truth(r[ref],.5))
                contrasts[d,c["rho"],"best_of-"+ref].append(asserts)
            diagnostics.append(dict(seed=c["seed"],dimension=d,rho=c["rho"],k=len(c["selected_ids"]),
                                        linear_rank=c["linear_rank"],affine_rank=c["affine_rank"],
                                        matched_retrained=int(c["matched_fedavg_retrained"])))
    saved=sources.csv(REVISION/(task+"_analysis_v1")/"comparisons.csv")
    fields=("bias","target","population","contrast") if small else ("dimension","rho","contrast")
    key_for=lambda r:tuple(float(r[k]) if k in ("dimension","rho","bias","target") else r[k] for k in fields)
    index={key_for(r):r for r in saved}
    rows=[]
    assert set(index)==set(contrasts)
    for key,block in sorted(contrasts.items()):
        x,y=np.array(block).T
        stats=interval(x-y,family,p["analysis"]["replicates"],p["analysis"]["seed"])
        ref=index[key]
        assert len(block)==int(ref["valid_n"])
        np.testing.assert_allclose(stats,[float(ref[k]) for k in ("estimate","ci_low","ci_high","adjusted_low","adjusted_high")],
                                   rtol=0,atol=1e-12)
        rows.append(result_values(stats,dict(zip(fields,key)),y))
    return rows,diagnostics,cases


def check_rq2(sources):
    import itertools

    mapping=dict(A_uniform="U", B_stage0="Q",stacked_full="E",pure_support="S",ensemble_shrink="EU",
                 B_stacked_half="EQ",peer_support_shrink="SU",support_quality_mix50="SQ",
                 support_ensemble_mix50="SE",quality_shrink="QU")
    audit=sources.json(ALPHA/"audit.json")
    raw=sources.record(ALPHA/"derived_records.jsonl")
    lookup={}
    with raw.open() as handle:
        for line in handle:
            r=json.loads(line)
            key=(r["seed"],r["scenario"],mapping[r["method"]])
            assert key not in lookup
            lookup[key]=truth(r,0.)
    seeds=sorted({k[0] for k in lookup})
    scenarios=sorted({k[1] for k in lookup})
    methods=list(mapping.values())
    assert len(seeds)==90 and len(scenarios)==3 and len(lookup)==2700
    matrix=np.array([[np.mean([lookup[s,c,m] for c in scenarios]) for m in methods] for s in seeds])
    bs=draws(len(seeds),audit["replicates"],audit["rng"]) @ matrix/len(seeds)
    receipt=sources.json(REVISION/"n3_n6_saved_v1"/"manifest.json")
    archive=sources.csv(REVISION/"n3_n6_saved_v1"/"rq2_all45_intervals.csv",receipt["outputs"]["rq2_all45_intervals.csv"])
    assert len(archive)==len(list(itertools.combinations(methods,2)))==45
    rebuilt=[]
    for r in archive:
        a,b=map(methods.index,(r["method"],r["reference"]))
        delta=matrix[:,a]-matrix[:,b]
        tail=.025/45
        samples=bs[:,a]-bs[:,b]
        stats=(float(delta.mean()),*np.quantile(samples,[.025,.975,tail,1-tail]))
        np.testing.assert_allclose([stats[0],*stats[-2:]],[float(r[k]) for k in ("mean","lower","upper")],rtol=0,atol=1e-12)
        rebuilt.append(result_values(stats,dict(method=r["method"],reference=r["reference"]),matrix[:,b]))
    return rebuilt


def qualification(sources, originals, n5_receipt):
    previous={}
    for line in sources.record(n5_receipt).read_text().splitlines():
        if line.startswith("GATE "):
            # Prior evidence stores one aggregate line per D × rho. No model invocation.
            import re
            left=re.match(r"GATE (\d+) ([\d.]+) \d+",line)
            d,rho=int(left[1]),float(left[2])
            means=re.search(r"\] \[([^]]+)\] \{",line)
            previous[d,rho]=[float(v) for v in means[1].split(",")[:2]]
    assert len(previous)==6
    cases,group=[],defaultdict(list)
    for key,(case,values) in originals.items():
        path=TASK8/key/"data.npz"
        src=sources.record(path,case["data_sha256"])
        with np.load(src,allow_pickle=False) as arrays:
            marks=(arrays["observed_y"]!=arrays["clean_y"]).reshape(len(case["qualified_reports"]),-1).any(axis=-1)
        d,rho=case["dimension"],case["rho"]
        report=case["qualified_reports"]
        assert sum(marks)==round(20*rho)
        k=len(case["selected_ids"])
        anchors=np.array(case["anchors"])
        counts=Counter()
        for a in report:
            reason=a["reason"]
            po=bool(marks[a["agent_id"]-1])
            if a["selected"]:
                assert a["agent_id"] in case["selected_ids"]
            if reason=="failed_mse_threshold":
                assert a["mse"]>.1
            counts[(reason, po)]+=1
        linear=int(np.linalg.matrix_rank(anchors))
        affine=int(np.linalg.matrix_rank(anchors[1:]-anchors[0]))
        winner=values["best_of",400]["chosen_engine"]
        r=dict(key=key,seed=case["seed"],dimension=d,rho=rho,k=k,linear_rank=linear,affine_rank=affine,
               delivered_rank=linear if winner=="coefficient" else affine,engine=winner,
               marked_mse_reject=counts["failed_mse_threshold",True],other_mse_reject=counts["failed_mse_threshold",False],
               marked_inverse_reject=counts["failed_inverse_feasibility",True],
               other_inverse_reject=counts["failed_inverse_feasibility",False],
               selected_marked=counts["selected",True],unselected_eligible=sum(counts["not_selected_by_coalition_rule",b] for b in (True,False)),
               rounds_all=case["training"]["rounds"],rounds_matched=case["fedavg_selected_training"]["rounds"])
        assert sum((r["marked_mse_reject"],r["other_mse_reject"],r["marked_inverse_reject"],r["other_inverse_reject"],
                    k,r["unselected_eligible"]))==20
        cases.append(r)
        group[d,rho].append(r)
    summary=[]
    for (d,rho),g in sorted(group.items()):
        summary.append(dict(dimension=d,rho=rho,cases=len(g),provider_records=len(g)*20,
            average_k=float(np.mean([r["k"] for r in g])),
            average_linear_rank=float(np.mean([r["linear_rank"] for r in g])),
            average_affine_rank=float(np.mean([r["affine_rank"] for r in g])),
            average_delivered_rank=float(np.mean([r["delivered_rank"] for r in g])),
            constrained_deliveries=sum(r["delivered_rank"]<d for r in g),
            **{field:sum(r[field] for r in g) for field in ("marked_mse_reject","other_mse_reject","marked_inverse_reject","other_inverse_reject","selected_marked","unselected_eligible")},
            rounds=min(r["rounds_all"] for r in g),aggregated_mse_all=previous[d,rho][0],aggregated_mse_matched=previous[d,rho][1],
            mse_status="prior_terminal_prediction_audit_aggregate",convergence="not_observable"))
    return cases,summary


def historical(sources):
    audit=sources.json(HISTORY/"audit.json")
    for name,expected in audit["files_sha256"].items():
        sources.record(HISTORY/name,expected)
    old=sources.csv(HISTORY/"summary.csv")
    seeds=sources.csv(HISTORY/"seed_summary.csv")
    groups=defaultdict(list)
    for row in sources.csv(HISTORY/"games.csv"):
        groups[row["seed"]].append(row)
    assert len(groups)==5 and all(len(g)==120 for g in groups.values())
    for row in old:
        field=row["metric"]
        values=[]
        for g in sorted(groups):
            data=[float(e[field]) for e in groups[g] if field in e and e[field]]
            if not data:
                break
            val=np.mean(data)
            previous=next(s for s in seeds if s["seed"]==g)
            np.testing.assert_allclose(val,float(previous[field]),rtol=0,atol=1e-12)
            values.append(val)
        if values:
            np.testing.assert_allclose(np.mean(values),float(row["mean"]),rtol=0,atol=1e-12)
    return old
