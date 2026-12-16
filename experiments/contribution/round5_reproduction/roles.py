from pathlib import Path as P
import sys,runpy
r=P.cwd()
assert (r.parent/'historical').exists() and not (r/'.git').exists()
out=P(sys.argv[1]).resolve()/'roles'
out.mkdir()
for n in range(1,6):
 d='E'+str(n)
 (out/d).symlink_to(r/'outputs/round2_whole_task_roles/formal_v1'/d,target_is_directory=True)
sys.path.insert(0,str(r))
sys.argv=['analyze',str(out)]
runpy.run_module('experiments.contribution.whole_task_roles.formal.analyze',run_name='__main__')
