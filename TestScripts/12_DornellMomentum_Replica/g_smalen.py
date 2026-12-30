import sys; sys.path.insert(0,'.')
exec(open('g_smagrid.py').read().split("R={}")[0])
S15.update({L:np.where(np.arange(n)>=L,sma_nt(C,L),np.nan) for L in (14,16,18,22,24,26)})
rows=[]
for L15 in (14,16,18,20,22,24,26):
    line=[]
    for L1 in (14,16,18,20,22,24,26):
        r=st(run(mk,c,{'sma':False,'mask':gt(S15[L15],S1h(L1))|rising1h(L1,1)}))
        rows.append((L15,L1,r['net'],r['pf'],r['dd'],*r['yrs'])); line.append('%5.1f/%.2f'%(r['net'],r['pf']))
    print('15m %2d:'%L15,'  '.join(line),flush=True)
import pandas as pd
df=pd.DataFrame(rows,columns=['L15','L1h','net','pf','dd','y22','y23','y24','y25','y26']); df.to_csv('smalen.csv',index=False)
print('columns = 1h SMA length 14,16,18,20,22,24,26; cells = net $k / PF')
print(df.sort_values('net',ascending=False).head(8).to_string(index=False))
