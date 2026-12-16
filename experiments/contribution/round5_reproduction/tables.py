"""Offline R5-D entry. Run in restored fl_experiment. No formal numbers used as inputs."""
import csv,sys,re,subprocess
from pathlib import Path as P
from decimal import Decimal as Dec,ROUND_HALF_UP
from collections import Counter
here=P(__file__).resolve().parent
def read(p):
 with P(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='\t' if str(p).endswith('.tsv') else ','))
def write(path,rows):
 with path.open('x') as f:csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
M=read(here/'matrix.tsv')
which=sys.argv[1]
if which=='list':
 for row in (read(here/'validation.tsv') if (here/'validation.tsv').exists() else M):print(row['Figure/Table'],row.get('result',row['class']))
 sys.exit()
assert P('../historical').is_dir() and not P('.git').exists()
out=P(sys.argv[2]).resolve()
out.mkdir()
o=P('outputs')
r=o/'round2_revision';w=r/'stage4_v1';a=o/'round2_whole_task_roles/formal_v1/analysis'
t=P('../fl_thesis/revision/round-3');f=t/'final-targeted-refinement/final-delivery/reproducibility/verified-f01-f02';j=t/'results'
b=o/'round5_reproduction/v5_01';e=o/'rq2_small_offset_eu/formal_v1/analysis';v=o/'alpha_weight_roles/task10_formal_v1/analysis'
p={}
def add(ids,base,names):
 for i in ids.split():p.setdefault(i,[]).extend(base/(n if '.' in n else n+'.csv') for n in names.split())
for i,n in [('6.1','paired_benchmark/task8_formal_v1/analysis_final/groups'),('6.1','round2_revision/nonzero_full_analysis_v1/comparisons'),('6.2','paired_benchmark/task8_formal_v1/analysis_final/resources'),('6.5 B.4','nonzero_subspace/task9_v1/analysis_final/primary_comparisons'),('6.6','alpha_initialization_revised/task5_20261123/analysis_verified/groups'),('B.5','round2_revision/stage0_off_analysis_v1/comparisons'),('B.6','coalition_recruitment/task7_20261123_verified/policy_summary'),('B.7','round2_revision/slsqp_steps_analysis_v1/comparisons'),('B.9','nonzero_initialization/task9_v1/analysis/primary_comparisons'),('D.1','contribution_start_stability/task11_formal_v1/analysis/matched_summary'),('D.2','contribution_start_stability/task11_historical_v1/summary'),('D.3','contribution_cost/task7_20261123/analysis/summary')]:add(i,o,n)
for i,n in [('6.3','W3_crossings'),('6.4','N5_summary N5_cases'),('6.7','N6_D10'),('B.1','N3_T0'),('B.2','N3_T0p5'),('B.3','N3_T0 N3_T0p5'),('B.8','N6_historical_45'),('6.17 C.6','W2_paired_intervals'),('6.18 C.4 C.5 C.7 C.8 C.9','W2_intervals'),('6.19 C.12','W3_totals'),('6.21','W2_intervals W4_joint_intervals W3_multistart_intervals'),('C.13','W3_multistart_intervals'),('C.14 C.15','W4_cdf'),('C.16','W4_joint_intervals'),('C.17','requirements/selection')]:add(i,w,n)
for i,n in zip(['6.8 B.12','B.11','B.13','B.14'],'table_a_decision_quality all_contrasts table_b_weight_distributions table_c_cost'.split()):add(i,e,n)
for i,n in zip(['6.9 B.10','B.15','B.16'],'primary_effects coupled_comparisons coupled_groups'.split()):add(i,v,n)
add('6.12 6.13 C.1 C.2',a,'arms pools')
add('C.3',a,'role_intervals')
add('6.20 C.10 C.11',a,'E4_arms E5_arms E4_pool_intervals E5_pool_intervals')
add('6.14 C.19',j,'I2-external-evaluator-supplement/metrics')
add('6.22',j,'I7-integration/achievement-by-condition')
add('C.22',j,'I7-integration/e3-m1-tv-by-condition')
add('C.21',j,'I7-integration/ledger-summary')
add('C.20',j,'R3-B1/B07-C17-by-criterion-scope')
add('C.18',j,'A03-case-inventory.tsv')
add('D.3',o/'contribution_proxy/task7_20261123','V_CM_summary projection_summary')
for i,n in enumerate(['F01-model-distributions','F01-pairwise-agreement','F02-anchor-summaries'],23):add('C.'+str(i),f,n)
add('6.15 7.1 C.26',b,'A4/evaluator-comparison.tsv')
add('6.23 C.27',b,'A4/achievement-comparison.tsv')
add('6.16 C.28',b,'A3/baseline-summary.tsv A3/baseline-by-dimension.tsv')
for i,n in enumerate(['method_summary','paired_comparisons'],1):add('E.'+str(i),P('alpha_weight_outputs/p2_formal_analysis_20260922_v2'),n)
add('6.4',w,'N3_T0p5_geometry')
add('6.4',a,'cases')
add('B.5',r,'stage0_off_analysis_v1/diagnostics')
add('C.10 C.11',a,'E4_role_intervals E5_role_intervals E4_pools E5_pools')
p['C.4']=[w/'W2_team.csv']
add('E.1',P('alpha_weight_outputs'),'p2_formal_clean_20260922/summary p2_formal_poison_20260922/summary')
p['C.9']=[w/'W2_paired_intervals.csv']
add('B.12',e,'paired_errors')
def pct(x):return str((Dec(x)*100).quantize(Dec('.01'),rounding=ROUND_HALF_UP))
def build(i,z):
 def sig(x):return format(float(x),'#.3g')
 def cell(x,k):return [sig(x[t]) for t in k.split()]
 if i in ['6.17','6.18','6.21','C.4','C.5','C.6','C.7','C.8','C.9','C.13','C.14','C.15','C.16']:
  def pc(x):return round(100*float(x),1)
  def ci(x,k='mean'):return [pc(x[v]) for v in [k,'low','high']]
  for co in ['clean','marked']:
   for target in ['-0.5','0.5']:
    group=[x for x in z if x['cohort']==co and x['target']==target]
    def get(m,part='',metric='',method='signed_mean',**kw):
     return next(x for x in group if x['m']==str(m) and x.get('method','signed_mean')==method and x.get('metric','')==metric and x.get('part','')==part and all(x.get(k)==v for k,v in kw.items()))
    AM=['anchor','model'];AMB=AM+['bonus']
    if i in ['6.17','C.6','C.9']:
     for role in (AM if i=='C.6' else ['bonus']):
      g=[get(m,role,'mean_tv_common_release' if i=='C.9' else 'mean_tv',view=view,reference_m=str(m if view=='aggregation' else 1)) for m,view in ([(5,'aggregation')] if i=='C.9' else [(3,'aggregation'),(5,'aggregation'),(5,'scale')])]
      yield [co,target,role,*([g[0]['n']] if i!='6.17' else []),*[n for x in g for n in ci(x)]]
    if i=='6.18' and co=='marked':
     yield [target,*[round(float(get(m,role,key)['mean'])*100,2 if role=='model' and key=='marked_conditional' and m==5 and target=='-0.5' else 1) for role,key in [('anchor','marked_conditional'),('model','marked_conditional'),('model','full_reserve')] for m in [1,3,5]]]
    if i=='6.21':
     yield [co,target,*[pc(get(m,'bonus','mean_tv')['mean']) for m in [1,5]],*[pc(get(m,anchor_tv_percent='20',model_tv_percent='20')['consistency']) for m in [1,5]],*[round(float(get(m,metric='primary_incremental_calls')['mean'])) for m in [1,5]]]
    for m in [1,3,5,15]:
     if i=='C.13':
      x=get(m,metric='distinct_preparation_mean')
      yield [co,target,m,x['n'],*[round(float(get(m,metric=k)[v])/1000,2) for k in ['original_delivery_calls','primary_incremental_calls','candidate_total_calls'] for v in ['mean','low','high']],round(float(x['mean']),2)]
     if i=='C.4':
      yield [co,target,m,*[sum(int(x[k]) for x in group if x['part']==role and x['method']=='signed_mean' and x['m']==str(m)) for role in AMB if role!='bonus' or m!=15 for k in (['valid_pairs','possible_pairs'] if role=='bonus' else ['valid_subsets','possible_subsets'])]]
     if m==15:continue
     for method in ['signed_mean','allocation_mean']:
      if method=='allocation_mean' and m==1:continue
      key=[co,target,m,method]
      if i in ['C.5','C.7']:
       g=[get(m,role,'mean_tv' if i=='C.5' else 'full_reserve',method) for role in (AMB if i=='C.5' else AM)]
       yield [*key,g[0]['n'],*[(sig(float(x[k])*100) if i=='C.7' and 0<float(x[k])*100<.05 else pc(x[k])) for x in g for k in ['mean','low','high']]]
      if i=='C.8' and co=='marked' and method=='signed_mean':
       for role in AM:
        row=[target,m,method,role]
        for k in ['marked_conditional','marked_unconditional']:
         x=get(m,role,k);row.append(x['n'])
         for v in ['mean','low','high']:
          value=100*float(x[v]);row.append(round(value,(2 if k=='marked_conditional' and v=='mean' else 4) if 0<value<.05 and (v=='mean' or m==1) else 1))
        yield row
      if i=='C.16':
       row=key[:]
       for val in ['20','50']:
        x=get(m,method=method,anchor_tv_percent=val,model_tv_percent=val)
        row.extend([x['eligible_teams'],*ci(x,'consistency')])
       yield row
      if i in ['C.14','C.15']:
       def lookup(role,scope):return get(m,role,method=method,scope=scope,tv_percent='20')
       def block(x):return [x['eligible_teams'],*(ci(x,'consistency') if x['low'] else ([pc(x['consistency'])] if x['consistency'] else []))]
       if i=='C.14':yield [*key,*[v for role in AMB for v in block(lookup(role,'all_valid'))]]
       elif m==5:
        for role in AMB:yield [co,target,method,role,lookup(role,'both_held')['eligible_teams'],*block(lookup(role,'only_one_releases')),*block(lookup(role,'both_release'))]
 elif i=='E.1':
  import statistics
  for x in z:
   if 'method' not in x:continue
   values=[float(y['final_consistency_l1']) for y in z if y.get('method_label')==x['method'] and y['poison_ratio']==x['poison_ratio'] and y['final_consistency_l1'] and float(y['final_consistency_l1'])==float(y['final_consistency_l1'])]
   yield [x['poison_ratio'],x['method'],round(statistics.mean(values),3),round(float(x['mean_external_error']),5),round(float(x['mean_true_error']),5),round(float(x['mean_requests'])),x['box_infeasible']]
 elif i=='6.4':
  for x in z:
   if 'average_k' not in x:continue
   d,h=x['dimension'],x['rho']
   g=[y for y in z if y['dimension']==d and y['rho'] and float(y['rho'])==float(h)]
   ks=[int(y['k']) for y in g if 'k' in y and 'other_mse_reject' in y and 'seed' in y]
   early=[y for y in g if 'matched_retrained' in y]
   assert len(early)==30
   n2=sum(int(y['affine_rank' if y['seed'] in dirs else 'linear_rank'])<int(d) for y in early for dirs in [{v['seed'] for v in g if v.get('package')=='E2' and v.get('engine')=='custom'}])
   yield [d,h,*sorted(set([min(ks),max(ks)])),*[round(float(x[k]),2) for k in ['average_k','average_linear_rank','average_affine_rank']],x['constrained_deliveries'],n2,x['marked_mse_reject'],x['other_mse_reject'],int(x['unselected_eligible'])+sum(ks),sum(ks),*cell(x,'aggregated_mse_all aggregated_mse_matched')]
 elif i=='B.5':
  for x in z:
   if 'estimate' in x:yield [x['dimension'],x['valid_n'],sum(y.get('same_members')=='False' and y['dimension']==x['dimension'] for y in z),sig(x['estimate']),x['failures'],*cell(x,'adjusted_low adjusted_high')]
 elif i=='B.6':
  for b in dict.fromkeys(x['budget'] for x in z):
   for m,h in [('core_greedy','0.5'),('core_greedy','0.0'),('random_feasible','0.5')]:
    g=[x for x in z if (x['budget'],x['policy'],x['eta'],x['metric'])==(b,m,h,'error')]
    yield [b,m,g[0]['n'],*[a for x in g for a in cell(x,'mean ci95_low ci95_high')]]
 elif i in ['6.8','B.12']:
  for x in z:
   if 'contrast' in x:continue
   if i=='6.8' and x['population']!='qualified':continue
   if i=='B.12' and x['population']!='qualified' and x['offset']!='0.3':continue
   yield [x['offset'],x['target'],x['common_valid_n'],*([round(float(x[k+'_mean_error']),4) for k in ['U','Q','EU']] if i=='B.12' else [sig(x[m+'_'+k]) for m in ['Q-U','EU-U','Q-EU'] for k in ['mean_difference','adjusted_low','adjusted_high']])]
  if i=='B.12':
   import statistics
   for h in ['-0.5','0.5']:
    g=[x for x in z if x['target']==h and x.get('qualified')=='False' and x['population']=='fixed_roster' and x['offset']=='0.3' and x['common_valid']=='True']
    yield [.3,h,len({x['seed'] for x in g}),*[round(statistics.mean(float(x[col]) for x in g if x['contrast']==key),4) for key,col in [('Q-U','baseline_error'),('Q-U','method_error'),('EU-U','method_error')]]]
 elif i=='B.11':
  for x in z:
   if (x['population']=='fixed_roster' and x['offset']!='0.3') or x['family'].endswith('3'):continue
   y=next(y for y in z if all(y[k]==x[k] for k in ['population','target','offset','contrast']) and y['family'].endswith('3'))
   yield [x['family'][0],x['offset'],x['target'],x['valid_n'],x['contrast'],*cell(x,'estimate adjusted_low adjusted_high'),*cell(y,'adjusted_low adjusted_high')]
 elif i=='B.13':
  for x in z:
   if x['population']=='qualified' and x['metric']=='owner_alpha':yield [x['method'],*[round(float(x[k]),4) for k in ['mean','median','q1','q3']]]
 elif i in ['6.12','6.13','C.1','C.2']:
  import statistics,json
  for pkg,mark,h in [('E1',0,0.),('E2',0,.5),*[( 'E3',m,t) for m in [0,1] for t in [-.5,.5]]]:
   if i=='6.12' and pkg=='E3' or i=='6.13' and (pkg!='E3' or not mark):continue
   g=[x for x in z if x['package']==pkg and float(x['target'])==h and (pkg!='E3' or int(x['marked'])==mark)]
   for role in ['anchor','model','bonus' if i=='C.2' else 'joint']:
    if i=='6.13' and role=='joint':continue
    arms=[x for x in g if x.get('role')==role and (i!='6.13' or x['owner_marked']=='1')]
    valid=[x for x in arms if x['status']=='valid']
    pools=[x for x in g if x.get('part')==role]
    full=[x for x in pools if x['complete']=='1']
    if full:
     tv=round(100*statistics.mean(float(x['full_peer_tv']) for x in full),1)
     res=sum(int(x['fully_held']) for x in full)
    if i=='C.2':
     yield [pkg,str(bool(mark)),h,role,len(full),len(pools),sum(json.loads(x['full'])[-1]>=1-1e-10 for x in full),res,tv];continue
    if not valid:continue
    n=len(valid);pos=[sum(float(x[k])>1e-10 for x in valid) for k in ['full','peer']]
    med=round(statistics.median(float(x['peer']) for x in valid),5);sc=sum(int(x['sign_changed']) for x in valid)
    if i=='6.12':yield [pkg,role,med,round(100*pos[1]/n,1),round(100*sc/n,1),*([tv,res,len(full)] if full else [])]
    elif i=='6.13':yield [h,role,pos[0],n,pos[1],n]
    else:yield [pkg,str(bool(mark)),h,len(set(x['key'] for x in arms)),role,n,len(arms),len(arms)-n,sum(abs(float(x['peer']))<=1e-10 for x in valid),med,*pos,sc]
 elif i=='C.3':
  for x in sorted([y for y in z if y['package']!='E3'],key=lambda x:(x['package'],int(x['dimension']),float(x['rho']),['anchor','model','joint'].index(x['role']))):
   if x['package']=='E3' or x['metric']!='peer':continue
   y=next(y for y in z if y['metric']=='full' and all(y[k]==x[k] for k in ['package','dimension','rho','role']))
   yield [x['package'],x['dimension'],x['rho'],x['role'],x['n'],*cell(x,'mean low high'),*cell(y,'mean low high')]
 elif i in ['C.10','C.11','6.20']:
  for pkg in ['E4','E5']:
   def dataset(n):return read(next(path for path in p[i] if path.stem==pkg+'_'+n))
   changes=[];tvs=[]
   for role in ['anchor','model','joint']:
    arms=[x for x in dataset('arms') if x['role']==role]
    changes.append(sum(int(x['sign_changed']) for x in arms))
    if i=='C.10':
     x=next(x for x in dataset('role_intervals') if x['role']==role and x['metric']=='delta')
     yield [pkg,role,len([x for x in arms if x['delta']]),len(arms),sum(int(x['switched']) for x in arms),changes[-1],x['n'],*cell(x,'mean low high')]
    part=role if role!='joint' else 'bonus'
    g=[x for x in dataset('pool_intervals') if x['part']==part];tvs.append(round(float(g[0]['mean'])*100,1))
    if i=='C.11':yield [pkg,part,g[0]['n'],*[round(float(x[k])*100,1) for x in g for k in ['mean','low','high']],*[sum(float(y[k])>=1-1e-10 for y in dataset('pools') if y['part']==part) for k in ['original_reserve','sensitivity_reserve']]]
   if i=='6.20':yield [pkg,*changes,*tvs]
 elif i=='D.3':
  for x in z:
   if 'arm' in x:yield [x['arm'],x['teams'],round(float(x['total_mean']))]
   elif x['metric']=='TV' and x.get('judge','peer_normalized')=='peer_normalized':yield [x.get('phase',x.get('scenario')),x['teams'],*[round(float(x[k])*100,1) for k in ['mean','ci95_low','ci95_high']]]
 elif i=='E.2':
  for x in z:
   if x['metric']!='external_global_error':continue
   y=next(y for y in z if y['metric']=='final_target_error' and y['method']==x['method'] and y['poison_ratio']==x['poison_ratio'])
   yield [x['poison_ratio'],x['method'],x['valid_paired_seeds'],*[round(float(a[k]),5) for a in [x,y] for k in ['mean_delta','ci95_low','ci95_high']]]
 elif i in ['6.1','6.2']:
  for h in ([0,.5] if i=='6.1' else [0]):
   for d in [2,5,10]:
    for rho in [0.,.3]:
     g=[x for x in z if int(x['dimension'])==d and float(x['rho'])==rho and x.get('panel_budget','0') in ['0','400']]
     if i=='6.1':
      def v(k):
       if not h:return next(y['mean'] for y in g if y.get('method')==k)
       if k=='best_of':return next(y['method_mean'] for y in g if 'contrast' in y)
       return next(y['baseline_mean'] for y in g if y.get('contrast')=='best_of-'+k)
      yield [h,d,rho,*[sig(v(k)) for k in 'anchor_mean best_anchor best_of nelder_mead fedavg_all fedavg_selected'.split()]]
     else:
      def v(k,m='total_payload_bytes'):return float(next(y['mean'] for y in g if y['resource']==m and y['method']==k))
      yield [d,rho,round(v('best_of','model_queries')),round(v('best_of')/1e3,1),round(v('fedavg_all')/1e6,2),round(v('fedavg_selected')/1e6,2)]
 elif i=='6.3':
  for h in dict.fromkeys(x['target'] for x in z):
   for reuse in ['redo','reuse_blind_only','reuse_all_preparation']:
    vals=[]
    for ref in ['FedAvg_matched','FedAvg_all']:
     for flow in ['decision','candidate_payment']:
      a=[int(x['first_at_or_above']) for x in z if (x['target'],x['reuse'],x['reference'],x['flow'])==(h,reuse,ref,flow)]
      vals.extend([min(a),max(a)])
    yield [h,reuse,*vals]
 elif i in ['6.5','B.4']:
  if i=='B.4':z=sorted(z,key=lambda x:(int(x['dimension']),x['requested_k'],x['rho']))
  for x in z:
   if i=='6.5' and float(x['family_low'])*float(x['family_high'])<=0:continue
   yield [x['dimension'],x['rho'],x['requested_k'],dict(negative=-.5,positive=.5,near_upper=round(1.8*int(x['dimension'])-.9,1))[x['target_label']],*([x['n']] if i=='B.4' else []),*cell(x,'mean family_low family_high')]
 elif i=='6.6':
  for x in z:
   if x['endpoint']=='truth_error' and x['scenario']=='equal_scenario_mean':yield [x['method'],*cell(x,'mean ci95_low ci95_high'),round(float(x['mean_stage3_requests']))]
 elif i=='6.7':
  for x in z:yield [x['rho'],x['contrast'],*cell(x,'mean adjusted_low adjusted_high'),round(100*float(x['relative_adjusted_high']),1)]
 elif i in ['B.1','B.2','B.7','B.8','B.9']:
  if i in ['B.1','B.2']:z=sorted(z,key=lambda x:(int(x['dimension']),float(x['rho']),['best_anchor','anchor_mean','nelder_mead','fedavg_all','fedavg_selected'].index(x['contrast'].split('-')[1])))
  for x in z:
   m=[x['method']+' -- '+x['reference']] if i=='B.8' else [x['target'],x['contrast']] if i=='B.9' else [x['dimension'],x['rho'],x['contrast'] if i!='B.7' else x['contrast'].split('-1e')[0]]
   yield [*m,x.get('n',x.get('valid_n')),*cell(x,'mean_delta family_low family_high' if i=='B.9' else ('estimate' if i=='B.7' else 'mean')+' adjusted_low adjusted_high')]
 elif i in ['B.10','B.15','6.9']:
  for x in z:
   if i=='B.15' and (x['regime']!='single_shift' or x['method']!='Q'):continue
   if i=='6.9' and (x['effect']!='objective' or float(x['family_high'])>=0):continue
   yield [*([x['target']] if i=='B.15' else [x['regime'],x['target'],x['method']]),*([x['effect']] if i=='B.10' else []),*([x['n']] if i!='6.9' else []),*cell(x,'mean family_low family_high')]
 elif i=='B.14':
  for x in z:
   if x['population']=='qualified':yield [x['method'],x['tasks'],x['ensemble_fits'],x['incremental_initialization_model_queries'],round(float(x['mean_panel_evaluations']),2),round(float(x['mean_model_queries'])),round(float(x['mean_transmitted_bytes']),2)]
 elif i=='B.16':
  for m in dict.fromkeys(x['method'] for x in z):yield [m,*[round(float(x['mean']),3) for x in z if x['method']==m and x['regime']=='common_shift' and x['engine']=='best_of']]
 elif i in ['6.14','C.19']:
  for m in (['full','peer','U'] if i=='6.14' else ['U','Q','E','EU','Median']):
   yield [m,*[pct(next(x[k] for x in z if (x['scope'],x['role'],x['judge'])==('all',r,m))) for k in ['sign_rate','tv'] for r in 'AM']]
 elif i=='6.22':
  for m in ['truth','external_u','full_panel']:
   x=next(y for y in z if y['scope']=='common_E1_E2' and y['level']=='overall' and y['evaluator']==m)
   yield [m,*[pct(x[k]) for k in ['mean_psi','psi_bias','psi_MAE']],round(float(x['mean_release_cap']),2)]
 elif i=='C.20':
  for h in dict.fromkeys(x['minimum_consistency'] for x in z):yield [float(h)*100,*[next(y[k] for y in z if y['minimum_consistency']==h and y['part']==m) for m in ['anchor','model','bonus','joint_acceptance'] for k in ['candidates','screens']]]
 elif i=='C.22':
  for x in sorted(z,key=lambda x:x['condition'],reverse=True):yield [x['condition'],x['target'],x['combined_base_TV_pairs'],pct(x['combined_base_TV']),pct(x['combined_adjusted_TV']),round(float(x['combined_reallocated_amount']),2)]
 elif i in ['D.1','D.2']:
  for x in z:
   if i=='D.1' and (x['role'],x['reference'],x['metric'])!=('LOO','phi_F','allocation_TV'):continue
   yield [*([x['scenario'],x['target']] if i=='D.1' else [x['metric']]),x['n'],*[round(float(x[k]),3) for k in ['mean','ci95_low','ci95_high']]]
 elif i in ['6.15','C.26','6.23','C.27','7.1']:
  for d in (['2','10'] if i.startswith('C') else ['all']):
   for m,label in zip('U E U-Pred E-Pred full peer truth'.split(),['External-U','External-E','External-U-Pred','External-E-Pred','Full-panel','Peer-only','Synthetic truth']):
    if i in ['6.23','C.27'] and m in ['peer','truth']:continue
    x=next(y for y in z if y['D']==d and y['method']==m)
    if i=='7.1':
     if m=='truth':yield [label,pct(x['joint'])]
    elif i in ['6.23','C.27']:yield [label,*[pct(x['psi_'+k]) for k in ['bias','mae','rmse','over']]]
    else:yield [label,*(['---']*5 if m=='truth' else [pct(x[k]) for k in 'A_truth_tv M_truth_tv mean_tv A_sign_agreement M_sign_agreement'.split()]),pct(x['joint'])]
 elif i in ['6.16','C.28']:
  for x in z:
   name=x['method']+(' proportional' if x['method']=='U-Pred' else '')
   if i=='6.16':
    if x['D']=='all':yield [name,*[pct(next(y for y in z if y['D']==d and y['method']==x['method'])['mean']) for d in ['all','2','10']]]
   else:yield [name,*[pct(x[k]) for k in ['anchor','model','mean']]]
 elif i in ['6.19','C.12']:
  for x in z:
   if i=='6.19':yield [x['package'],x['cases'],x['original_delivery_calls'],x['primary_incremental_calls'],x['candidate_total_calls'],'%.2f'%float(x['ratio_of_total_candidate_to_delivery_calls'])]
   else:yield [x['package'],*[x[k] for k in 'cases original_delivery_panels original_delivery_calls anchor_calls model_calls original_endpoint_calls'.split()],int(x['anchor_peer_calls'])+int(x['model_peer_calls'])]
 elif i=='B.3':
  for x in z:
   if x['contrast'].endswith('nelder_mead'):yield [x.get('target',.5),x['dimension'],x['rho'],'%.3g'%float(x['reference_mean']),'%.1f'%(100*float(x['adjusted_high'])/float(x['reference_mean']))]
 elif i=='C.17':
  for k in ['anchor','model','bonus','joint_acceptance','']:
   c=Counter(x['candidate_m'] for x in z if not k or x['part']==k)
   yield [k,sum(c.values()),sum(c.values())-c[''],c['1'],c['3'],c['5'],c['']]
 elif i=='C.18':
  for d in (2,5,10):
   for rho in (0.,.3):
    row=[d,rho]
    for l in ['E1','E2']:
     g=[x for x in z if x['package']==l and int(x['dimension'])==d and float(x['rho'])==rho]
     h=sum(x['engine']=='coefficient' for x in g)
     for n in [h,len(g)-h]:row.extend([n,'%.1f'%(100*n/len(g))])
    yield row
 elif i=='C.21':
  for l in ['E1','E2','E3']:
   for m in 'AM':
    g=[x for x in z if x['package']==l and x['role']==m]
    n=sum(int(x['pools']) for x in g)
    if n:yield [l,m,n,*['%.2f'%(sum(int(x['pools'])*float(x['mean_'+k]) for x in g)/n) for k in ['conditional_release','achievement_reserve','settlement_reserve_if_gate_pass']]]
 elif i in ['C.23','C.25']:
  for x in z:
   if x.get('scope')=='all recorded' or x.get('group_type')=='domain':
    yield [x.get('cohort',x.get('group')),x['evaluator'],x['valid_n'],*([x['missing_n']] if i=='C.23' else []),*['%.2f'%(100*int(x[k])/int(x['valid_n'])) for k in ['positive','zero','negative']],*(['%.5f'%float(x['signed_mean'])] if i=='C.25' else [])]
 elif i=='C.24':
  for n in [0,1,3,2,4,5]:
   yield [z[n]['left'],z[n]['right'],*[a for x in [z[n],z[n+6]] for a in [x['agree'],x['common_n'],'%.2f'%(100*float(x['proportion']))]]]
def numbers(x):
 x=re.sub(r'(\d+(?:\.\d+)?)\\times10\^\{(-?\d+)\}',lambda m:format(Dec(m[1])*10**Dec(m[2]),'f'),x.replace('--',' '))
 return [Dec(q) for q in re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',re.sub(r'(?<=\d),(?=\d{3}(?![.\d]))','',x).replace(',', ' '))]
statuses=[['Figure/Table','result','generated rows','numeric matches','checks','data','details']]
for entry in M:
 name=entry['Figure/Table'];i=name.split()[1];fig=name.startswith('F');key=name[0]+i
 if which not in ['all',key,name,entry['RQ']] and not (entry['RQ']=='RQ1–3' and which in ['RQ1','RQ2','RQ3']):continue
 rows=[];cmp=[];detail='';files=p.get(i,[]) if not fig else []
 try:
  if fig and i!='3.1':
   log=out/(key+'.log')
   with log.open('w') as stream:subprocess.run([sys.executable,'-IB',str(here/'plots.py'),str(out/key),i.split('.')[1]],stdout=stream,check=True)
   a=log.read_text().splitlines()[-1].split()
   status='PASS' if a[2]==a[3] else 'PRESENTATION REVIEW'
   detail='150dpi pixels; '+log.name
  else:
   data=[]
   if entry['class']!='E' and not files:raise ValueError('no mapping')
   for n,path in enumerate(files):
    part=read(path);data.extend(part)
    if not part:raise ValueError('empty '+str(path))
   rows=list(build(i,data)) if not fig else []
   if rows:write(out/(key+'.tsv'),rows)
   elif files:
    for n,path in enumerate(files):
     part=read(path);write(out/(key+'.source'+str(n)+'.tsv'),[list(part[0])]+[list(a.values()) for a in part])
   src=P('../fl_thesis')/entry['LaTeX source']
   text='\n'.join(src.read_text().splitlines()[int(entry['source line'].split(',')[0])-1:])
   ref=re.split(r'\\end\{(?:table\*?|longtable|figure)\}',text)[0]
   (out/(key+'.reference.tex')).write_text(ref)
   status='SOURCE' if entry['class']=='E' else 'PARTIAL'
   detail='source only' if not rows else ''
   if rows:
    if i=='7.1':
     cmp=[(1,rows[0][1],str(Dec(rows[0][1]) in numbers(ref)),Dec(rows[0][1]) in numbers(ref))]
    else:
     lines=[l for l in ref.splitlines() if '&' in l and not l.startswith(('Team type','Metric &','Procedure or','Run &','Scenario &','Rule &','Method &','Condition &','Cohort &','Policy &','Estimator &','Experiment &','Evaluator &')) and not ('95' in l and ('interval' in l or 'CI' in l)) and 'multicolumn' not in l and 'shortstack' not in l and 'm=1$ &' not in l and 'Overall &' not in l and 'E1/E2 (External' not in l and numbers(l) and not any(q in l for q in ['20\\% per','Rule & $T=', 'Offset &', 'Set &', '95%','\\endhead'])]
     for idx,(row,line) in enumerate(zip(rows,lines)):
      cut={'C.21':2,'C.23':2,'C.25':2,'C.24':2,'B.3':0,'C.18':0}.get(i,1)
      if i in ['6.18','C.8','6.4','B.5','B.6','6.8','B.12','6.13','6.1','6.2','6.3','6.5','6.7','B.1','B.2','B.4','B.7','B.9','B.15','C.20']:cut=0
      a=[];b1=[]
      for off,c in enumerate(row[cut:],cut):
       if i in ['B.1','B.2'] and off==2:continue
       try:a.append(Dec(str(c)))
       except Exception:pass
      for off,c in enumerate(line.split('&')):
       c=c.split('\\addlinespace')[0]
       if off<(1 if i=='C.24' else cut):continue
       if i=='B.7' and off==2:b1.append(Dec(10)**numbers(c)[-1]);continue
       b1.extend(numbers(c))
      cmp.extend((idx,str(v),str(w1),v==w1) for v,w1 in __import__('itertools').zip_longest(a,b1))
     if len(lines)!=len(rows):detail=f'row count {len(lines)} vs {len(rows)}'
    write(out/(key+'.checks.tsv'),cmp)
    if cmp and all(x[-1] for x in cmp) and not detail and i!='7.1':status='NUMERIC MATCH'
 except Exception as exc:status='BLOCKED';detail=repr(exc)
 statuses.append([name,status,len(rows),sum(x[-1] for x in cmp),len(cmp),' | '.join(map(str,files)),detail])
write(out/'validation.tsv',statuses)
