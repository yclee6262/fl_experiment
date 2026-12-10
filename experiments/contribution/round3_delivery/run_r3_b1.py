"""Execute R3-B1 from immutable experiment outputs into a new directory."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from r3_b1_endpoints import read_endpoints
from r3_b1_sensitivity import cases,screens
from r3_b1_support import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, TAU, source_hash

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--round3-root',type=Path,required=True,help='Path to round-3 with its frozen input snapshot')
    args=p.parse_args()
    repo=args.experiment_root.resolve()
    baseline=args.round3_root.resolve()/'baseline'
    out=args.results.resolve()
    assert not out.exists(),out
    out.mkdir(parents=True)
    cache={}
    expected={k:v for v,k in [row.split('  ',1) for row in (baseline/'snapshot.sha256').read_text().splitlines()]}
    pdf=baseline/'thesis-snapshot/main.pdf'
    assert source_hash(pdf,cache)==expected['thesis-snapshot/main.pdf']
    formal=repo/'outputs/round2_whole_task_roles/formal_v1'
    for file in ['analysis/manifest.json','analysis/independent_acceptance.json']+[f'{p}/{f}.json' for p in ('E1','E2','E3','E4','E5') for f in ('manifest','independent_acceptance')]:
        source_hash(formal/file,cache)
    manifest=json.loads((formal/'analysis/manifest.json').read_text())
    for f in ('cases.csv','arms.csv'):
        assert source_hash(formal/'analysis'/f,cache)==manifest['files'][f]
    models,geometry=read_endpoints(repo,out,cache)
    print('B01:',len(models),'valid M arms','B05:',len(geometry),'A arms',flush=True)
    cases(repo,out,cache,geometry)
    print('B06: validated fixed-branch sensitivity and projection records',flush=True)
    df,levels=screens(repo,out,cache)
    print('B07:',int(df.feasible.sum()),'candidates from',len(df),'screens; maximum joint20:',levels.team_mean.max(),flush=True)
    scripts={p.name:source_hash(p,cache) for p in Path(__file__).resolve().parent.glob('r3_b1_*.py')}
    scripts[Path(__file__).name]=source_hash(Path(__file__).resolve(),cache)
    output={f.name:source_hash(f,cache) for f in sorted(out.glob('*.csv'))}
    input_paths={str(p.relative_to(repo)):h for p,h in cache.items() if p.is_relative_to(repo)}
    (out/'manifest.json').write_text(json.dumps(dict(
        thesis_sha256=cache[pdf],new_model_queries=0,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        tau=TAU,bootstrap_replicates=BOOTSTRAP_REPEATS,bootstrap_seed=BOOTSTRAP_SEED,
        sources=input_paths,analysis_scripts=scripts,results=output),indent=2)+'\n')

if __name__=='__main__':
    main()
