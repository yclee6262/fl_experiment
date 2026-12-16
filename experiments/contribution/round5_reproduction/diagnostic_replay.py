"""Supplemental offline-only reconstruction. No search runner."""
from pathlib import Path as P
import subprocess,sys,os
out=P(sys.argv[1]).resolve()
assert (P('../historical')).is_dir() and not P('.git').exists()
assert (out/'C/metrics.csv').exists()
r=P('alpha_weight_outputs')
script=r/'four_alpha_v1_20261014/formal_batch_3/source/reference_clean/source_snapshot/analyze_p2_results.py'
subprocess.run([sys.executable,'-IB',script,r/'p2_formal_clean_20260922',r/'p2_formal_poison_20260922','--output-dir',out/'P2'],check=True)
for job in ['d-pairs','d06','b01-04','b05','b06','b07']:
 subprocess.run([sys.executable,'-IB','experiments/contribution/round4_evaluation/run.py',job,'--output-dir',out/job],check=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(out/'mpl')})
