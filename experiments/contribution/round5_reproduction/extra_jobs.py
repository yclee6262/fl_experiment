import sys,subprocess,runpy,zipfile,shutil,os
from pathlib import Path as P
out=P(sys.argv[1]).resolve()
root=P.cwd()
assert not (root/'.git').exists() and (root.parent/'historical').exists()
sys.path.insert(0,str(root))
def guard(event,args):
 if event=='open' and '/Documents/GitHub/' in str(args[0]):raise ValueError(args[0])
sys.addaudithook(guard)
orig=subprocess.check_output
def meta(cmd,*a,**kw):
 if cmd in [['git','rev-parse','HEAD'],['git','status','--short']]:return 'isolated-replay-no-git'
 return orig(cmd,*a,**kw)
subprocess.check_output=meta
r=P('../fl_thesis/revision/round-3')
m=out/'materials/f01-f02'
if not m.exists():
 with zipfile.ZipFile(next((r/'final-targeted-refinement/final-delivery/reproducibility').glob('level1*.zip'))) as z:z.extractall(out)
b='whole_task_roles.offline.'
for k,mod,args in [('F','reviewer_refinement.rebuild',['--model-arms',m/'joined-arms.csv','--anchor-scores',m/'anchor-scores.csv','--rank-audit',m/'B05-arms.csv','--output-dir',out/'F']),('I7','round3_delivery.i7_settlement_replay',['--round3',r.resolve(),'--experiment',root,'--output',out/'I7']),('W',b+'run',['--output-dir',out/'W','--n5-receipt','outputs/round2_revision/stage4_v1/N5_terminal_audit_source.txt']),('verify',b+'verify',[out/'W']),('screen',b+'requirements',[out/'W'])]:
 if (out/(k+'.ok')).exists():continue
 sys.argv=[mod,*map(str,args)]
 try:
  runpy.run_module('experiments.contribution.'+mod,run_name='__main__')
  (out/(k+'.ok')).write_text(str(sys.argv))
 except Exception:
  import traceback;traceback.print_exc()
