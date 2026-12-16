"""Check fresh, independently produced evidence. Do not import historical PASS fields."""
from pathlib import Path as P
from decimal import Decimal
from collections import Counter, defaultdict
import csv,sys
kit=P(__file__).resolve().parent
def tsv(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def check(ok,*reason):
 if not ok:raise ValueError(reason)
def save(p,rows):
 with p.open('x') as f:csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
out=P(sys.argv[1]).resolve()
if sys.argv[2]=='L1':
 runs=tsv(out/'validation.tsv')
 meta={r['Figure/Table']:r for r in tsv(kit/'matrix.tsv')}
 check(len(runs)==88 and {r['Figure/Table'] for r in runs}==set(meta),'coverage')
 values=defaultdict(list);audit=[['item','outcome','units','reference']]
 got=Counter()
 for x in runs:
  name=x['Figure/Table'];n=name.split()[1];key=name[0]+n
  if x['result']=='NUMERIC MATCH':
   with (out/(key+'.checks.tsv')).open() as rf:
    for i,actual,expected,passed in csv.reader(rf,delimiter='\t'):
     check(passed=='True' and Decimal(actual)==Decimal(expected),key,i)
     values[n,i].append(Decimal(actual))
   audit.append([name,'printed numbers',x['checks'],'v6 reference excerpt'])
   got['tables']+=1
  elif x['result']=='SOURCE':
   ref=(out/(key+'.reference.tex')).read_text()
   check(all(label in ref for label in meta[name]['LaTeX label'].split(';')),key)
   if key=='F3.1':check(P('../fl_thesis/thesis/figures/workflow.tex').is_file(),key)
   if key=='T7.1':check(x['numeric matches']=='1',key)
   got['source']+=1;audit.append([name,'source located',0,meta[name]['LaTeX label']])
  else:
   check(name.startswith('Figure 6.'),name,x)
   row=tsv(kit/'v6-figures.tsv')[int(key[-1])-1]
   val=(out/(key+'.log')).read_text().splitlines()[-1].split()
   check(val[2:4]==[row['generated_pixels'],row['reference_pixels']],name,val)
   diff=val[2]!=val[3];check(diff==(key in ('F6.1','F6.7')),name)
   got['equivalent' if diff else 'pixels']+=1
   audit.append([name,'matches accepted alternate render' if diff else 'pixel match',150,val[2]])
 cells=[['table','row','column','v6','new','status']]
 for c in tsv(kit/'v6-cells.tsv'):
  v=c['reference'].split();q=values[c['table'],c['row']];part=q[:len(v)];del q[:len(v)]
  check(part==list(map(Decimal,v)),c,part)
  cells.append([*c.values(),' '.join(map(str,part)),'match'])
  got['cells']+=1;got['parts']+=len(v)
 check(not any(values.values()) and got==dict(tables=70,source=11,pixels=5,equivalent=2,cells=3689,parts=5426),got)
 save(out/'review-cells.tsv',cells);save(out/'review-items.tsv',audit);print(got)
elif sys.argv[2]=='L2':
 prior={r['job']:r for r in tsv(kit/'offline-reference.tsv')}
 logs={r['job']:r for r in tsv(out/'checks.tsv')}
 check(len(prior)==261 and set(logs)==set(prior),'job coverage',set(prior)-set(logs))
 import re,hashlib
 keymap={x['sha256']:x['archived_sha256'] for x in tsv(kit/'restore.tsv') if '/round2_whole_task_roles/formal_v1/' in x['path'] and x['path'].endswith('.json.gz')}
 for key,x in logs.items():
  old=prior[key]
  links={'I7/endpoint-achievement.csv':960,'b01-04/deliveries.csv':356,'b01-04/T7-achievement-examples.csv':8,'b07/actual-no-panel-cases.csv':4}
  if key in links:
   b=(out/key).read_bytes()
   updates={row['delivery_sha256'] for row in csv.DictReader((out/key).open())}
   check(len(b.splitlines())==links[key]+1 and updates<=keymap.keys(),key,len(updates))
   c=re.sub(rb'[a-f0-9]{64}',lambda m:keymap[m[0].decode()].encode() if m[0].decode() in updates else m[0],b)
   check(hashlib.sha256(c).hexdigest()==old['original_sha'],key,'reverse links differ')
   print('archived digest recovered',key,links[key])
   if links[key] in (8,4):check(x['old']==old['original_sha'],key)
   else:check(x['old']==x['new'],key)
   check(x['new']==hashlib.sha256(b).hexdigest(),key)
   x['status']='delivery_sha256 mapped to original'
   continue
  else:check(x['old']==old['original_sha'],key,'changed reference')
  if old['status']=='identical':check(x['status']=='identical',key,x)
  else:check(x['status'] in ('identical',old['status']),key,x)
 print('matches',Counter(v['status'] for v in logs.values()))
else:raise ValueError('use L1 or L2')
