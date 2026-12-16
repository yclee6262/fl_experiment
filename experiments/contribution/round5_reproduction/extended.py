"""Read-only statistical replay with frozen weights, no model loads."""
from pathlib import Path as P
import runpy,sys
r=P.cwd();out=P(sys.argv[1]).resolve()
assert (r.parent/'historical').exists() and not (r/'.git').exists()
base=r/'experiments/contribution'
sys.path[:0]=[str(r),str(base/'round4_evaluation')]
def guard(evt,args):
 if evt=='open' and '/Documents/GitHub/' in str(args[0]):raise RuntimeError(args[0])
sys.addaudithook(guard)
a=r.parent/'fl_thesis/revision/round-3';b=a.with_name('round-4')
if 'C' in sys.argv[2:]:
 sys.argv=['analysis','--round3',str(a),'--round4',str(b),'--raw',str(b/'results/R4-C'),'--output',str(out/'C')]
 runpy.run_module('r4_c_analysis',run_name='__main__')
else:
 src=base/'round3_delivery/i2_external_panel_analysis.py'
 code=src.read_text().replace('from experiments.alpha.small_shifts.eu_supplement.run import eu_weights','pass').replace("cases=read('case-inventory')","cases=read('case-inventory'); frozen_weights=read('weights').groupby(['package','key'])")
 code=code.replace('weights,audit=eu_weights(members,input_x,y,matrix,m,[],case.target)',"""ws=frozen_weights.get_group((case.package,case.key))
            weights={label:q.set_index('agent_id').loc[members].weight.to_numpy() for label,q in ws.groupby('judge',sort=False)}
            audit={'fallback_reason':ws.ensemble_fit_fallback.iloc[0]}""")
 code=code.replace("unique_weight_fits=len(cache_requested)", "frozen_weight_sets=len(cache_requested),new_weight_fits=0").replace("fit_seconds_sum=", "load_seconds_sum=").replace("ensemble_fit_fallback=audit['fallback_reason']", "ensemble_fit_fallback='not_refitted'").replace('fit_seconds_shared=fit_time','load_seconds_shared=fit_time')
 import difflib
 (out/'I2-adapter.diff').write_text(''.join(difflib.unified_diff(src.read_text().splitlines(True),code.splitlines(True),'archived','frozen-weight replay')))
 assert 'eu_weights(' not in code
 sys.argv=['I2','--inputs',str(a/'results/I2-external-evaluator-supplement'),'--experiment',str(r),'--output',str(out/'I2')]
 exec(compile(code,str(src),'exec'),{'__name__':'__main__','__file__':str(src)})
