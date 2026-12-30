import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
df=pd.read_pickle('pathml.pkl'); df=df[~df.indep]
PATH=['mfe','mae','now','giveback','fromlow','t_mfe','t_mae','newhighs','slope5','slope15','rng15','p1','p2']
MKT=['hist','dhist','area','h1','stacked','s15_1h','c_s15','natr']; ENT=['hour','area_e','natr_e']
ALL=PATH+MKT+ENT
for T,g in df.groupby('T'):
    g=g.reset_index(drop=True); y=(g.hold>g.exitT).astype(int).values
    # single-feature AUC (in-sample, rank only) and per-year sign stability
    s=[]
    for f in ALL:
        a=roc_auc_score(y,g[f]); yrs=[roc_auc_score(y[g.year==Y],g.loc[g.year==Y,f])>0.5 for Y in range(2022,2027)]
        s.append((abs(a-0.5),f,round(a,3),sum(yrs)))
    s.sort(reverse=True)
    oos={}
    for mn,mf in (('logit',lambda: make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=2000))),
                  ('boost',lambda: HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=150,min_samples_leaf=20,random_state=0))):
        pr=np.zeros(len(g))
        for Y in range(2022,2027):
            te=(g.year==Y).values; pr[te]=mf().fit(g.loc[~te,ALL],y[~te]).predict_proba(g.loc[te,ALL])[:,1]
        oos[mn]=round(roc_auc_score(y,pr),3)
    print('T=%d  out-of-year AUC %s  top features (AUC, years same side of 0.5 of 5):'%(T,oos), [(f,a,n) for _,f,a,n in s[:5]])
