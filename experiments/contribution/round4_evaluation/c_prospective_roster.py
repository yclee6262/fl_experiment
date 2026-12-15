"""Resolve the prospective C design roster and count call ceilings, without executing C."""
from hashlib import sha256

import pandas as pd

from r4_saved import CASE, Run, require


def main():
    run = Run(__doc__)
    cases = run.read('round3', 'results/I2-external-evaluator-supplement/case-inventory.csv')
    candidates = cases.query('dimension == 2 and H > 0 and K == 3')
    rows = []
    for (rho, seed), g in candidates.groupby(['rho', 'seed']):
        require(len(g) == 2 and set(g.package) == {'E1','E2'} and set(g.target) == {0., .5},
                'Candidate paired under both targets')
        for name in ('checkpoint','roster','outside','H','K'):
            require(g[name].nunique() == 1, f'Paired C candidates differ in {name}')
        key = f'R4-C-v1|{rho:.1f}|{seed}'
        digest = sha256(key.encode()).hexdigest()
        for row in g.itertuples(index=False):
            rows.append(dict(package=row.package,key=row.key,seed=seed,rho=rho,target=row.target,
                             H=row.H,K=row.K,roster=row.roster,panel=row.outside,score=digest))
    ranked = pd.DataFrame(rows)
    selected = set()
    chosen = []
    for rho in (0., .3):
        subset = ranked[ranked.rho.eq(rho) & ~ranked.seed.isin(selected)]
        block = subset.sort_values(['score', 'package']).drop_duplicates('seed').head(5)
        selected.update(block.seed)
        chosen.extend((rho, seed) for seed in block.seed)
    ranked['prospective_selected'] = [(row.rho,row.seed) in chosen for row in ranked.itertuples()]
    subset = ranked[ranked.prospective_selected].copy()
    subset['added_starts'] = 4
    subset['search_max'] = 4 * (400*subset.K + 200*subset.K*(2*subset.K-1))
    subset['internal_reference_max'] = 4*subset.K*(1+2*subset.K)
    subset['external_panel_max'] = 4*subset.H*(1+2*subset.K)
    subset['optional_fixed_winner_replay_max'] = 4*200*subset.K
    columns = ['added_starts','search_max','internal_reference_max','external_panel_max','optional_fixed_winner_replay_max']
    checks = {name:int(subset[name].sum()) for name in columns}
    checks.update(case_configurations=len(subset),unique_seeds=subset.seed.nunique(),
                  no_search_executed=True, theoretical_external_panel_cap=9520)
    require(checks['unique_seeds']==10 and checks['added_starts']==80, 'C budget changed')
    run.finish({'eligible-paired-roster':ranked,'prospective-selected':subset},checks)


if __name__=='__main__':
    main()
