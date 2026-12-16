"""Compare restored analysis outputs with batch-specific originals without rounding."""
from pathlib import Path as P
import csv,hashlib,sys,collections,json
out=P(sys.argv[1]);t='../fl_thesis/revision/round-3/'
pairs={'EU':'rq2_small_offset_eu/formal_v1/analysis','T5':'alpha_initialization_revised/task5_20261123/analysis_verified','P6':'coalition_recruitment/task7_20261123_verified','P6games':'contribution_start_stability/task11_historical_v1','T8':'paired_benchmark/task8_formal_v1/analysis_final','T9':'nonzero_subspace/task9_v1/analysis_final','T10':'alpha_weight_roles/task10_formal_v1/analysis','NZ':'nonzero_initialization/task9_v1/analysis','games':'contribution_start_stability/task11_formal_v1/analysis','cost':'contribution_cost/task7_20261123/analysis','proxy':'contribution_proxy/task7_20261123','W':'round2_revision/stage4_v1','baseline':'round5_reproduction/v5_01/A3','replay':'round5_reproduction/v5_01/A4','F':t+'final-targeted-refinement/final-delivery/reproducibility/verified-f01-f02','I7':t+'results/I7-integration'}
pairs.update({'C':'../fl_thesis/revision/round-4/results/R4-C/analysis','roles/analysis':'round2_whole_task_roles/formal_v1/analysis','I2':t+'results/I2-external-evaluator-supplement'})
pairs['P2']='alpha_weight_outputs/p2_formal_analysis_20260922_v2'
for k,d in zip(['b01-04','b05','b06','b07','d06/results','d-pairs'],['B01-B04','B05','B06','B07','D06-S','R4-D/preparatory-analysis']):
 pairs[k]='../fl_thesis/revision/round-4/results/'+d
for a in 'stage0_off d10_initializers nonzero_full small_shifts slsqp_steps'.split():pairs[a]='round2_revision/'+a+'_analysis_v1'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
logs=[]
for job,base in pairs.items():
 for path in sorted((out/job).rglob('*sv')):
  if (job=='roles/analysis' and path.parent.name!='analysis') or path.suffix not in ('.csv','.tsv'):continue
  ref=P(base if base.startswith(('..','alpha_weight_outputs/')) else 'outputs/'+base)/path.relative_to(out/job)
  if job=='P6' and path.name=='policy_changes.csv':ref=P('outputs/coalition_recruitment/task7_20261123_final/policy_changes.csv')
  status='no reference';diff=''
  if ref.exists():
   if path.name=='weights.csv' and job=='I2':
    def weightmap(source):
     return [(r['package'],r['key'],r['judge'],r['agent_id'],r['weight']) for r in csv.DictReader(source.open())]
    status='same frozen weights; metadata excluded' if weightmap(ref)==weightmap(path) else 'different'
   elif sha(ref)==sha(path):status='identical'
   else:
    def rows(src):return list(csv.reader(src.open(),delimiter='\t' if src.suffix=='.tsv' else ','))
    a,b=rows(ref),rows(path)
    if a==b:status='same cells'
    elif collections.Counter(map(tuple,a))==collections.Counter(map(tuple,b)):status='row order only'
    elif [len(x) for x in a]!=[len(x) for x in b]:status='shape difference'
    else:
     status='different'
     diff=collections.Counter(a[0][i] for r,s in zip(a,b) for i,(m,n) in enumerate(zip(r,s)) if m!=n)
  logs.append([path.relative_to(out),ref,status,sha(path),sha(ref) if ref.exists() else '',str(diff)])
with (out/'checks.tsv').open('x') as f:csv.writer(f,delimiter='\t').writerows([['job','source','status','new','old','different fields'],*logs])
print(collections.Counter(x[2] for x in logs))
a=json.loads((out/'proxy/audit.json').read_text())
with (out/'D3-inputs.tsv').open('x') as f:
 writer=csv.writer(f,delimiter='\t');writer.writerow(['path','sha256','series'])
 for k,h in a['source_sha256'].items():
  rel=k.split('/fl_experiment/')[-1]
  if P(rel).is_absolute() or '..' in P(rel).parts or sha(P(rel))!=h:raise ValueError(k)
  writer.writerow([rel,h,k.split('_')[-1]])
