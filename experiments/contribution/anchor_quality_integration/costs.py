"""Count deployment-stage evaluation inputs and read archived anchor search costs."""
import argparse
from pathlib import Path

import pandas as pd

from experiments.contribution.displacement_reassessment.analyze import dump, read, sha


def run(base,analysis,output):
    source=Path("outputs/round2_whole_task_roles/formal_v1")
    a=pd.read_csv(analysis/"joined-anchors.csv",float_precision="round_trip")
    c=pd.read_csv(base/"case-inventory.csv")
    h=c[c.package.isin(["E1","E2"])]
    eligible=h[h.outside_panel>0]
    values=[]
    audit=a[a.external_audit].groupby(["package","key"])
    manifests={p:read(source/p/"manifest.json")["outputs"] for p in ("E1","E2")}
    for (p,key),g in audit:
        path=source/p/(key+".json.gz")
        assert sha(path)==manifests[p][key]
        j=read(path)
        calls=sum(v["roles"]["anchor"]["search"]["model_queries"] for v in j["roles"])
        H,K=int(g.H.iloc[0]),int(g.K.iloc[0])
        values.append(dict(package=p,key=key,dimension=int(g.dimension.iloc[0]),solver=j["engine"],K=K,H=H,
                           no_cache_quality=H*K,no_cache_task=H*(K+1),
                           no_cache_combined_upper=H*(2*K+1),saved_whole_anchor_role_search=calls))
    rows=pd.DataFrame(values)
    output.mkdir(parents=True,exist_ok=False)
    rows.to_csv(output/"external-audit-case-costs.csv",index=False)
    summary=dict(experiments_E1_E2=len(h),nonempty_external=len(eligible),
                 cases_with_H_at_least_5=int((h.outside_panel>=5).sum()),
                 external_cases_by_branch=eligible.solver.value_counts().to_dict(),
                 H_min=int(eligible.outside_panel.min()),H_max=int(eligible.outside_panel.max()),
                 H5_audit_quality_calls=int((5*rows.K).sum()),
                 full_audit_no_cache_quality_calls=int(rows.no_cache_quality.sum()),
                 full_audit_no_cache_task_scoring_upper=int(rows.no_cache_task.sum()),
                 full_audit_joint_no_cache_upper=int(rows.no_cache_combined_upper.sum()),
                 audit_saved_whole_anchor_role_search_calls=int(rows.saved_whole_anchor_role_search.sum()),
                 full_anchor_nodes_on_all960=int((c.K*c.K).sum()))
    dump(summary,output/"deployment-cost-summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    run(a.preflight,a.analysis,a.output_dir)
