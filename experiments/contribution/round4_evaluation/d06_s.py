from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib
from itertools import combinations
src=Path(sys.argv[3])
def read(n):return pd.read_csv(src/(n+'.csv'),float_precision='round_trip')
a=read('role-arms')
keys=['package','key','index']
a=a.sort_values(keys+['role','owner']).reset_index(drop=True)
print(a.groupby(["role","status","role_status"]).size())
assert len(a)==1600 and a.status.eq('valid').all() and a.role_status.isin(['valid','searched']).all()
assert np.isfinite(a[['truth','E-Pred']]).all().all()
d=a.drop_duplicates(keys)[keys+['seed','rho','dimension','target','origin','K']].reset_index(drop=True)
assert len(d)==200 and list(d['index'])==list(range(5))*40
s=d[['seed','rho']].drop_duplicates().sort_values(['rho','seed'])
assert len(s)==s.seed.nunique()==10
ids=pd.Index(s.seed)
si=ids.get_indexer(d.seed)
ci=si[::5]
def count(ix,x):return np.bincount(ix,weights=x,minlength=10)
def div(x,y):return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y!=0)
def case(x):return div(np.nansum(x.reshape(40,10),1),np.isfinite(x.reshape(40,10)).sum(1))
def seed(x):return div(count(ci,np.nan_to_num(x)),count(ci,np.isfinite(x)))
g=a.groupby(keys+['role'])
assert (g.owner.nunique().values==d.K.repeat(2).values).all()
assert g.owner.apply(tuple).groupby(level=[0,1]).nunique().eq(1).all()
ix=(a.groupby(keys).ngroup().values,a.role.map({'A':0,'M':1}).values,g.cumcount().values)
L,R=np.array([(i+j,i+k) for i in range(0,200,5) for j,k in combinations(range(5),2)]).T
pairs=d.iloc[L].reset_index(drop=True).rename(columns={'index':'left','origin':'origin_left'})
pairs['right']=d['index'].values[R]
pairs['origin_right']=d.origin.values[R]
T=[1e-10,1e-5,1e-4,.0005,.001,.002]
def alloc(v,t):
 p=np.zeros((200,2,5))
 p[ix]=np.where(v>t,v,0)
 z=p.sum(2,keepdims=True)
 return np.concatenate([p/np.where(z,z,1),z==0],2)
def tv(x,y):return abs(x-y).sum(-1)/2
def cross(w):
 x,y=tv(w[L],w[R]).T
 r=w[:,:,-1].sum(1)
 h=r[L]+r[R]
 return dict(A=x,M=y,open=h<4,active=h==0,**{'J'+str(t):np.maximum(x,y)<=t/100 for t in [10,20,50]})
q=alloc(a.truth,T[0])
base=alloc(a['E-Pred'],T[0])
b=cross(base)
old=read('cross-start-pairs')
old=old[old.method=='E-Pred'].sort_values(['package','key','left','right'])
for k in ['package','key','left','right']:assert (old[k].values==pairs[k].values).all()
for k in 'AM':assert np.allclose(old[k+'_tv'],b[k],atol=1e-13,rtol=0)
def rate(mask):return np.nanmean(seed(case(np.where(mask,b['J20'],np.nan))))
check=[tv(base,q).mean(),rate(True),sum(~b['open']),sum(b['open']),rate(b['open']),sum(b['active']),rate(b['active']),cross(q)['J20'].mean()]
print(check,flush=True)
assert np.allclose(check,[.4726,.12,21,379,.0708,219,.0769,.1275],atol=.00005,rtol=0)
m=read('metrics')
for k,x in zip(['truth_labelled_tv','joint_agreement20','joint_excluding_four_held20','joint_all_distributed20'],[check[i] for i in (0,1,4,6)]):
 assert abs(m.query("scope=='all' and population=='external_common' and part=='dual' and method=='E-Pred' and metric==@k").result.item()-x)<1e-12

out=Path(sys.argv[1]);out.mkdir(parents=True)
def save(frame,n):frame.to_csv(out/(n+'.csv'),index=False)
save(pd.DataFrame({'metric':'TV J20 held open openRate active activeRate truthJ'.split(),'value':check}),'baseline')
save(a[keys+['seed','dimension','rho','target','origin','role','owner','role_status','truth','E-Pred']],'scores')
rng=np.random.default_rng(20261211)
groups=[len(z) for _,z in s.groupby('rho')]
W=np.hstack([rng.multinomial(n,np.full(n,1/n),size=10000) for n in groups])
X=[alloc(a['E-Pred'],t) for t in T]
B=list(map(cross,X))
rows=[];units=[];cases=[];states=[];pools=[]
def measure(k,x,y,j,paired=False):
 # report own estimates; delta conditions on shared case support
 def parts(v):return count(j,np.nan_to_num(v)),count(j,np.isfinite(v))
 n,h=parts(x);u,v=parts(y)
 if paired:
  x,y=paired
 ok=np.isfinite(x)&np.isfinite(y)
 f,r=parts(np.where(ok,x,np.nan));l,_=parts(np.where(ok,y,np.nan))
 def mean(z,w):return div(z.sum(),w.sum()).item()
 delta=f-l;den=W@r;boot=div(W@delta,den)
 lo=hi=np.nan
 enough=all((z>0).sum()>=2 for z in np.split(r,np.cumsum(groups)[:-1]))
 if enough:lo,hi=np.nanquantile(boot,[.025,.975])
 loo=div(delta.sum()-delta,r.sum()-r)
 rows.append(dict(D=D,t=t,metric=k,total=n.sum(),N=h.sum(),value=mean(n,h),base=mean(u,v),matched=r.sum(),seeds=sum(r>0),pairedBase=mean(l,r),pairedNew=mean(f,r),diff=mean(delta,r),lo=lo,hi=hi,draws=np.isfinite(boot).sum(),looMin=np.nanmin(loo),looMax=np.nanmax(loo)))
 units.extend(zip([D]*10,[t]*10,[k]*10,ids,h,div(n,h),div(u,v),r,div(delta,r),loo,div(n.sum()-n,h.sum()-h)))
def stats(w,t):
 z=tv(w,q);r=w[:,:,-1].astype(bool)
 res=dict(label=z.mean(1),merged=tv(w.mean(1),q.mean(1)),A_tv=z[:,0],M_tv=z[:,1],A_res=r[:,0],M_res=r[:,1],both=r.all(1),either=r.any(1),funded=~r.any(1),invalid=np.zeros(200))
 for j,k in enumerate('AM'):res[k+'_n']=(w[:,j,:-1]>0).sum(1)
 return res
z0=stats(base,T[0])
for t,w,c in zip(T,X,B):
 z=stats(w,t)
 pools.append(d.assign(t=t,**z))
 states.append(pairs.assign(t=t,**c,newHeld=b['open']&~c['open'],lost=b['active']&~c['active'],remain=c['active'],**{k+'state':2*b[k]+c[k] for k in ['J10','J20','J50']}))
 for D in [0,2,10]:
  keep=(d.dimension.values==D)|(D==0)
  for k,x in z.items():measure(k,x[keep],z0[k][keep],si[keep])
  for role in 'AM':
   h=a[(a.role==role)&((a.dimension==D)|(D==0))]
   v=h.truth.values;est=h['E-Pred'].values
   for k,cond in dict(recall=v>T[0],miss=v>T[0],fp=v< -T[0],zero=abs(v)<=T[0],passRate=np.ones(len(v),bool)).items():
    def classify(u):return (est[cond]>u)^(k=='miss')
    measure(role+'_'+k,classify(t),classify(T[0]),ids.get_indexer(h.seed[cond]))
  mask=keep[L]
  for k in ['open','active']:
   measure(k,c[k][mask],b[k][mask],si[L[mask]])
  sets={'all':(mask,mask)}
  for k in ['open','active']:
   sets[k]=(mask&c[k],mask&b[k])
   for tag,h in [('common',mask&c[k]&b[k]),('fixed',mask&np.logical_and.reduce([o[k] for o in B]))]:sets[tag+k]=(h,h)
  for tag,(p,r) in sets.items():
   for k in ['A','M','J10','J20','J50']:
    x=case(np.where(p,c[k],np.nan));y=case(np.where(r,b[k],np.nan))
    def byseed(v):return seed(v)
    measure(tag+'_'+k,byseed(x),byseed(y),np.arange(10),(byseed(np.where(np.isfinite(y),x,np.nan)),byseed(np.where(np.isfinite(x),y,np.nan))))
    if D==0:
     cases.append(d.iloc[::5][['package','key','seed','dimension','target','rho']].assign(t=t,support=tag,metric=k,n=p.reshape(-1,10).sum(1),hits=(p*c[k]).reshape(-1,10).sum(1),value=x,baseN=r.reshape(-1,10).sum(1),baseHits=(r*b[k]).reshape(-1,10).sum(1),base=y))
df=pd.DataFrame(rows)
save(df,'metrics')
save(pd.DataFrame(units,columns='D t metric seed n value base matched diff omitDiff omitValue'.split()),'seeds')
save(pd.concat(pools),'deliveries')
ca=pd.concat(cases);save(ca,'cases')
save(ca.assign(empty=ca.n==0).groupby(['dimension','t','support','metric']).agg({'n':'sum','hits':'sum','empty':'sum','baseN':'sum','baseHits':'sum'}).reset_index(),'coverage')
st=pd.concat(states);save(st,'pairs')
save(pd.concat([st.groupby(['dimension','t',k+'state']).agg({'newHeld':'sum','lost':'sum','remain':'sum','seed':'size'}).rename_axis(['D','t','state']).reset_index().assign(metric=k) for k in ['J10','J20','J50']]),'transitions')

for role in 'AM':
 f=df[df.metric.str.startswith(role+'_')].pivot(index=['D','t'],columns='metric',values=['N','total']).sort_index()
 tb=pd.DataFrame(index=f.index)
 for k in ['recall','fp','zero','passRate']:
  col=role+'_'+k
  tb[k+'_den']=f['N',col];tb[k+'_positive']=f['total',col]
  tb[k+'_removed']=tb.groupby(level=0)[k+'_positive'].transform('first')-tb[k+'_positive']
 save(tb.reset_index(),role+'-eligibility')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig=Path(sys.argv[2]);fig.mkdir(parents=True)
names=['1e-10','1e-5','1e-4','5e-4','.001','.002']
def data(k,D=0):return df[(df.D==D)&(df.metric==k)].sort_values('t')
def plot(title,panels):
 f,axs=plt.subplots(len(panels),1,figsize=(9,3.4*len(panels)+.55),layout='constrained')
 f.suptitle('External-E-Pred   |   '+title+'   ·   10 seeds',fontsize=14)
 for ax,(subtitle,lines) in zip(np.atleast_1d(axs),panels):
  ax.set_title(subtitle,loc='left',fontsize=11)
  for i,(k,label) in enumerate(lines.items()):
   z=data(k if isinstance(k,str) else k[0],0 if isinstance(k,str) else k[1])
   y=z.value.values*100
   if k=='held':y=400-data('open').total.values
   ax.plot(names,y,label=label,marker='os^Dx'[i],ls=['-','--','-.',':','-'][i])
  ax.grid(axis='y',alpha=.25);ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
  ax.set_ylim(bottom=0);ax.set_xlabel('Strict score threshold')
 return f
def emit(i,f):
 for ext in ['png','pdf']:f.savefig(fig/f'F{i}.{ext}',dpi=155)
 plt.close(f)
emit(1,plot('Allocation error',[('Mean TV vs fixed truth (%) · 200 deliveries',dict(label='Role-labelled',A_tv='Anchor',M_tv='Model',merged='Merged'))]))
emit(2,plot('Cross-start agreement',[('Both TVs ≤ 20% · case then seed means (%)',dict(all_J20='All 400',open_J20='Exclude all-held',active_J20='All active',fixedopen_J20='Fixed non-held (367)',fixedactive_J20='Fixed active (171)')),('Eligible pairs / 400 (%)',dict(open='Exclude all-held',active='All active'))]))
emit(3,plot('Reserve',[('Fully reserved (%) · 200 deliveries',dict(A_res='Anchor',M_res='Model',both='Both',either='At least one')),('All four pools reserved (count / 400 pairs)',dict(held='All held'))]))
emit(4,plot('Positive eligibility',[(label+' (%)', {k+'_recall':'Recall',k+'_miss':'Miss',k+'_fp':'False positive'}) for k,label in [('A','Anchor · truth +390 / −368'),('M','Model · truth +416 / −345')]]))
f,axs=plt.subplots(3,2,figsize=(10,9),layout='constrained')
f.suptitle('External-E-Pred | Paired change vs 1e-10 (pp) · 95% descriptive intervals, 10 seeds')
for ax,k,label in zip(axs.flat,['label','all_J20','open_J20','active_J20','fixedopen_J20','fixedactive_J20'],['Truth TV · 200','Joint 20% · 400','Exclude held · 379–367','All active · 219–171','Fixed non-held · 367','Fixed active · 171']):
 z=data(k).iloc[1:];ax.axvline(0,color='gray',lw=1)
 ax.hlines(names[1:],100*z.lo,100*z.hi);ax.scatter(100*z['diff'],names[1:])
 ax.set_title(label);ax.grid(axis='x',alpha=.2)
emit(5,f)
emit(6,plot('Dimension sensitivity',[(label+' (%)',{(k,j):'D='+str(j) for j in [2,10]}) for k,label in [('label','Truth TV · 100 deliveries per dimension'),('all_J20','Joint 20% · 200 pairs per dimension'),('both','Both reserved · 100 deliveries per dimension')]]))
with (out/'inputs.sha256').open('w') as h:
 for p in [src/(n+'.csv') for n in ('role-arms','cross-start-pairs','metrics')]+[Path(sys.argv[4]),Path(__file__)]:
  print(hashlib.sha256(p.read_bytes()).hexdigest(),p if p.parent==src or p.suffix=='.md' else Path(__file__).name,file=h)
