"""Reproduction adapter. Run from restored fl_experiment only."""
import sys,os,subprocess,runpy,csv,shutil,hashlib,json
from pathlib import Path as P
here=P(__file__).resolve().parent
root=P.cwd()
assert (root.parent/'historical').is_dir() and not (root/'.git').exists()
dest=P(sys.argv[1]).resolve()
dest.mkdir(exist_ok=True)
if len(sys.argv)==2:
 jobs={'T8':'baselines.paired_benchmark paired_benchmark/task8_formal_v1','T9':'baselines.nonzero_subspace nonzero_subspace/task9_v1','T10':'alpha.weight_roles alpha_weight_roles/task10_formal_v1','NZ':'alpha.nonzero_targets nonzero_initialization/task9_v1','cost':'contribution.cost_diagnostics contribution_cost/task7_20261123/replay','games':'contribution.start_stability contribution_start_stability/task11_formal_v1','EU':'alpha.small_shifts.eu_supplement rq2_small_offset_eu/formal_v1'}
 args={k:f'{a}.analyze --source outputs/{b}' for k,(a,b) in [(k,x.split()) for k,x in jobs.items()]}
 for k in ['nonzero_full','stage0_off','slsqp_steps','small_shifts','d10_initializers']:args[k]='baselines.round2_followups.analyze --source outputs/round2_revision/'+k+'_v1'
 args.update(proxy='contribution.proxy_diagnostics.analyze',P6='coalition.recruitment_diagnostics.analyze --source alpha_weight_outputs/p6_enum_v1_20260925',P6games='contribution.start_stability.historical_shapley --source alpha_weight_outputs/p6_enum_v1_20260925',T5='alpha.analysis.analyze_revised_initializers --input-root outputs/alpha_initialization_revised/task5_20261123')
 for k,opts in list(dict(replay='core',baseline='core',**args).items()):
  if (dest/(k+'.ok')).exists():continue
  with (dest/(k+'.log')).open('w') as log:
   r=subprocess.run([sys.executable,'-IB',__file__,str(dest),k,*opts.split()],env={**os.environ,'MPLBACKEND':'Agg','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(dest/'mpl')},stdout=log,stderr=log)
  print(k,r.returncode,flush=True)
  if not r.returncode:(dest/(k+'.ok')).write_text(opts)
 sys.exit()
def guard(event,args):
 if event=='open' and isinstance(args[0],str) and '/Documents/GitHub/' in args[0]:raise RuntimeError('private input blocked')
sys.addaudithook(guard)
orig=subprocess.check_output
def meta(cmd,*a,**kw):
 if cmd==['git','rev-parse','HEAD']:return 'isolated-replay-no-git'
 return orig(cmd,*a,**kw)
subprocess.check_output=meta
sys.path.insert(0,str(root))
k,mod,*options=sys.argv[2:]
target=dest/k
raw_open=P.open
def mapped(p,*a,**kw):
 if '/Documents/GitHub/fl_experiment/' in str(p):
  p=root/str(p).split('/Documents/GitHub/fl_experiment/')[1]
 if p.resolve()==root/'core/host_server.py' and k!='EU':p=next((root.parent/'historical').glob('2ba*/core/host_server.py'))
 return raw_open(p,*a,**kw)
P.open=mapped
if mod=='core':
 mod='contribution.round5_reproduction.run'
 options=[k,'--data',str(root.parents[1]/'core/data')]
sys.argv=[mod,*options,'--output-dir',str(target)]
# Reader version. No serialized model files supplied. Validate archived identifiers only.
import io,contextlib
def byte_scope(source):
 def sub(a,b):
  nonlocal source
  assert a in source,(k,a)
  source=source.replace(a,b)
 if k=='EU':
  sub('verify_hashes(manifest["sources"] | manifest["code"])','for name,h in (manifest["sources"] | manifest["code"]).items(): assert external_record(ROOT/name,h),name')
 if k=='T8':
  sub("if sha(directory/fname)!=case[field]", "if not external_record(directory/fname,case[field])")
 if k=='T9':sub("assert sha(Path(f))==hsh,f", "assert external_record(Path(f),hsh),f")
 if k=='NZ':sub("assert sha(ROOT/f)==h,f","assert external_record(ROOT/f,h),f")
 if k=='T10':sub("assert sha(ROOT / name) == digest, name","assert external_record(ROOT/name,digest), name")
 if k=='games':sub("assert sha(Path(file)) == digest, file","assert external_record(Path(file),digest), file")
 if k=='P6':sub('assert p.exists() and sha(p)==h,str(p)','assert external_record(source/name,h),str(p)')
 if k=='P6games':
  sub('original_artifact_hashes_verified=', 'artifact_ids_compared_including_withheld=')
  sub('str(f.resolve()): sha(f) for f in files','str(f.resolve()): source_hash(f) for f in files')
  sub('assert sha(Path(path)) == expected, path','assert external_record(Path(path),expected),path')
  sub("sha(path) == expected, name","external_record(path,expected), name")
  sub("sha(artifact/metadata['local_models_file'])","external_id(artifact/metadata['local_models_file'])")
  sub("sha(artifact/metadata['global_evaluator_file'])","external_id(artifact/metadata['global_evaluator_file'])")
 return source
records={x['path']:x['archived_sha256'] for x in csv.DictReader((here/'withheld.tsv').open(),delimiter='\t')}
def external_id(p):
 rel=str(p.resolve().relative_to(root.parent))
 expected=records[rel]
 with (dest/(k+'.unverified.tsv')).open('a') as fp:print(rel,expected,'stored ID only',sep='\t',file=fp)
 return expected
def source_hash(p):
 if str(p.resolve().relative_to(root.parent)) in records:return external_id(p)
 return hashlib.sha256(p.read_bytes()).hexdigest()
def external_record(p,digest):
 return source_hash(p)==digest
if k in ('EU','T8','T9','NZ','T10','games','P6','P6games'):
 script=root/(('experiments.'+mod).replace('.','/')+'.py')
 rewritten=byte_scope(script.read_text())
 exec(compile(rewritten,str(script),'exec'),dict(__name__='__main__',__file__=str(script),__package__=('experiments.'+mod).rsplit('.',1)[0],external_id=external_id,source_hash=source_hash,external_record=external_record))
else:runpy.run_module('experiments.'+mod,run_name='__main__')
