import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
df=pd.read_pickle('pathml.pkl'); df=df[~df.indep]
PATH=['mfe','mae','now','giveback','fromlow','t_mfe','t_mae','newhighs','slope5','slope15','rng15','p1','p2']
MKT=['hist','dhist','area','h1','stacked','s15_1h','c_s15','natr']
ENT=['hour','area_e','natr_e']
models={'logit':lambda: make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=2000)),
        'forest':lambda: RandomForestClassifier(300,min_samples_leaf=15,random_state=0),
        'boost':lambda: HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=150,min_samples_leaf=20,random_state=0)}
print('Hold-better share and exit-all result per checkpoint:')
for T,g in df.groupby('T'):
    print(' T=%d n=%d hold better %.0f%%  exit all: %+.1fk'%(T,len(g),100*(g.hold>g.exitT).mean(),(g.exitT-g.hold).sum()/1000))
out=[]
for T,g in df.groupby('T'):
    g=g.reset_index(drop=True); y=(g.hold>g.exitT).astype(int); gain=(g.exitT-g.hold).values
    for fs_name,fs in (('path',PATH),('path+mkt',PATH+MKT),('all',PATH+MKT+ENT)):
        for mn,mf in models.items():
            for scheme in ('walk','loyo'):
                prob=np.full(len(g),np.nan)
                for Y in range(2022,2027):
                    te=g.year==Y; tr=(g.year<Y) if scheme=='walk' else (g.year!=Y)
                    if scheme=='walk' and Y==2022: continue
                    m=mf().fit(g.loc[tr,fs],y[tr]); prob[te.values]=m.predict_proba(g.loc[te,fs])[:,1]
                ok=~np.isnan(prob)
                for thr in (0.3,0.4,0.5):
                    ex=ok&(prob<thr)
                    yrs=[round(gain[ex&(g.year==Y).values].sum()/1000,1) for Y in range(2022,2027)]
                    out.append(dict(T=T,fs=fs_name,model=mn,scheme=scheme,thr=thr,n_exit=int(ex.sum()),n_test=int(ok.sum()),
                                    gain=round(gain[ex].sum()/1000,1),y22=yrs[0],y23=yrs[1],y24=yrs[2],y25=yrs[3],y26=yrs[4]))
r=pd.DataFrame(out); r.to_csv('pathml_res.csv',index=False)
print(r.sort_values('gain',ascending=False).head(25).to_string(index=False))
print('\nwalk-forward (2023-2026), best per T:')
w=r[r.scheme=='walk']
print(w.loc[w.groupby('T').gain.idxmax()].to_string(index=False))
print('\nshare of configs with gain>0: walk %.0f%%, loyo %.0f%%'%(100*(w.gain>0).mean(),100*(r[r.scheme=='loyo'].gain>0).mean()))
