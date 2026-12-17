"""Reproduces every number, table and figure of the manuscript from the dataset.
Usage: python analysis_reproduce.py ../data/Dataset_Clustering_A1-A7_Revisi_Audit.xlsx ../results
Libraries: numpy, pandas, scikit-learn, matplotlib, openpyxl (Python 3.13, scikit-learn 1.6.1 in the original run)."""
import sys, itertools, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score as ARI
src,out=sys.argv[1],sys.argv[2]
raw=pd.read_excel(src,sheet_name='01_Data_Asli_A1-A7')
raw.columns=['Brand','A1','A2','A3','A4','A5','A6','A7']; df=raw.set_index('Brand')[['A1','A2','A3','A4','A6']].astype(float)
brands=list(df.index); n=len(df)
def gower(d,wbin=1.0,cols=('A1','A2','A3','A4','A6')):
    num=[c for c in cols if c in('A1','A2','A4')]; rng={c:np.nanmax(d[c])-np.nanmin(d[c]) for c in num}; D=np.zeros((len(d),len(d)))
    for i in range(len(d)):
        for j in range(len(d)):
            s=w=0
            for c in cols:
                a,b=d[c].iloc[i],d[c].iloc[j]
                if np.isnan(a) or np.isnan(b): continue
                wt=1.0 if c in num else wbin
                s+=wt*(abs(a-b)/rng[c] if c in num else float(a!=b)); w+=wt
            D[i,j]=s/w
    return D
def zmat(d,how='mean'):
    X=d.copy(); X.loc[X.A1.isna(),'A1']=X.A1.mean() if how=='mean' else X.A1.median()
    return ((X-X.mean())/X.std(ddof=0)).values
eucl=lambda Z:np.sqrt(((Z[:,None]-Z[None])**2).sum(-1))
def pam(D,k):  # exhaustive search = global optimum of the PAM objective (n = 10)
    best=min(itertools.combinations(range(len(D)),k),key=lambda m:D[:,m].min(1).sum()); return np.argmin(D[:,best],1),best
def pam_rs(D,k,rng,maxit=200):  # one random start, best-swap iterations
    med=list(rng.choice(len(D),k,replace=False)); cost=D[:,med].min(1).sum()
    for _ in range(maxit):
        bc,bm=cost,None
        for mi in range(k):
            for o in range(len(D)):
                if o in med: continue
                m2=med.copy(); m2[mi]=o; c=D[:,m2].min(1).sum()
                if c<bc-1e-12: bc,bm=c,m2
        if bm is None: break
        med,cost=bm,bc
    return np.argmin(D[:,sorted(med)],1),sorted(med)
def sil(D,l): return silhouette_score(D,l,metric='precomputed') if 1<len(set(l))<len(l) else np.nan
def canon(l):
    m={}; return np.array([m.setdefault(x,len(m)+1) for x in l])
Dg=gower(df); Z=zmat(df); De=eucl(Z)
rows=[];part={}
for k in (2,3,4,5):
    km=KMeans(k,n_init=20,random_state=42).fit(Z).labels_; le,_=pam(De,k); lg,mg=pam(Dg,k)
    for nm,l in (('K-Means (Euclidean)',km),('K-Medoids (Euclidean)',le),('K-Medoids (Gower)',lg)):
        part[(nm,k)]=canon(l); rows.append((nm,k,round(sil(De,l),4),round(sil(Dg,l),4),sorted(np.bincount(canon(l))[1:].tolist())))
T5=pd.DataFrame(rows,columns=['Method','k','Silhouette_Euclidean','Silhouette_Gower','Cluster_sizes'])
main={k:part[('K-Medoids (Gower)',k)] for k in (2,3)}; med={k:[brands[i] for i in pam(Dg,k)[1]] for k in (2,3)}
rule_A3=df.A3.values.astype(int); combo=list(zip(df.A3.astype(int),df.A6.astype(int))); lab={c:i+1 for i,c in enumerate([(0,1),(0,0),(1,0),(1,1)])}; rule4=[lab[c] for c in combo]
mem=pd.DataFrame({'A3':df.A3.astype(int),'A6':df.A6.astype(int),**{f'{nm} k={k}':part[(nm,k)] for k in (2,3) for nm in ('K-Means (Euclidean)','K-Medoids (Euclidean)','K-Medoids (Gower)')},'Rule A3xA6':rule4},index=brands)
ari=pd.DataFrame([('k=2 Gower vs A3 rule',ARI(main[2],rule_A3)),('k=2 K-Means vs Gower',ARI(part[('K-Means (Euclidean)',2)],main[2])),('k=2 K-Medoids Euclid vs Gower',ARI(part[('K-Medoids (Euclidean)',2)],main[2])),('k=3 Gower vs A3xA6 rule',ARI(main[3],rule4)),('k=3 K-Means vs Gower',ARI(part[('K-Means (Euclidean)',3)],main[3])),('k=3 K-Medoids Euclid vs Gower',ARI(part[('K-Medoids (Euclidean)',3)],main[3])),('k=3 K-Means vs A3xA6 rule',ARI(part[('K-Means (Euclidean)',3)],rule4))],columns=['Comparison','ARI']).round(4)
def prof(L):
    P=[];V=[]
    for c in sorted(set(L)):
        s=df[L==c]; P.append(dict(Cluster=c,n=len(s),A1=s.A1.mean(),n_A1=int(s.A1.notna().sum()),A2=s.A2.mean(),A3_pct=100*s.A3.mean(),A4=s.A4.mean(),A6_pct=100*s.A6.mean(),Brands=', '.join(s.index)))
        for a in ('A1','A2','A4'):
            v=s[a].dropna(); V.append(dict(Cluster=c,Attribute=a,n=len(v),Mean=v.mean(),SD=v.std(ddof=1),Median=v.median(),Min=v.min(),Max=v.max()))
    return pd.DataFrame(P).round(3),pd.DataFrame(V).round(3)
P2,V2=prof(main[2]); P3,V3=prof(main[3])
rng=np.random.default_rng(0)
st=[]
for k in (2,3):
    r=[pam_rs(Dg,k,np.random.default_rng(1000*k+i)) for i in range(200)]
    st.append((k,'200 random starts: share identical to main partition',np.mean([ARI(main[k],canon(l))==1 for l,_ in r])))
    st.append((k,'min ARI vs main',min(ARI(main[k],canon(l)) for l,_ in r)))
    for ms in sorted({tuple(m) for _,m in r}): st.append((k,'medoid set '+', '.join(brands[i] for i in ms),sum(tuple(m)==ms for _,m in r)))
for how in ('mean','median'):
    d2=df.copy(); d2.loc[d2.A1.isna(),'A1']=d2.A1.mean() if how=='mean' else d2.A1.median(); D=gower(d2)
    for k in (2,3): st.append((k,f'A1 {how} imputation: silhouette / ARI vs main',f'{sil(D,pam(D,k)[0]):.4f} / {ARI(main[k],pam(D,k)[0]):.3f}'))
for k in (2,3): st.append((k,'A1 pairwise omission: silhouette',round(sil(Dg,main[k]),4)))
alt=df.copy(); alt.loc['Raecca','A3']=1; Da=gower(alt)
for k in (2,3,4): st.append((k,'Raecca A3 coded 1: Gower silhouette',round(sil(Da,pam(Da,k)[0]),4)))
STAB=pd.DataFrame(st,columns=['k','Item','Value'])
loo=[]
for i in range(n):
    keep=[j for j in range(n) if j!=i]; d2=df.iloc[keep]; D=gower(d2); s={k:sil(D,pam(D,k)[0]) for k in (2,3,4)}
    loo.append((brands[i],max(s,key=s.get),*[round(s[k],4) for k in (2,3,4)],round(ARI(main[2][keep],pam(D,2)[0]),3),round(ARI(main[3][keep],pam(D,3)[0]),3)))
LOO=pd.DataFrame(loo,columns=['Removed','Best_k','Sil_k2','Sil_k3','Sil_k4','ARI_k2_vs_main','ARI_k3_vs_main'])
wr=[]
for w in (1,.75,.5,.25,.1,0):
    D=gower(df,wbin=w) if w>0 else gower(df,cols=('A1','A2','A4')); s={k:sil(D,pam(D,k)[0]) for k in (2,3,4)}
    wr.append((w,round(ARI(main[2],pam(D,2)[0]),3),round(s[2],4),round(ARI(main[3],pam(D,3)[0]),3),round(s[3],4),max(s,key=s.get)))
W=pd.DataFrame(wr,columns=['Weight_A3_A6','ARI_k2_vs_main','Sil_k2','ARI_k3_vs_main','Sil_k3','Best_k'])
# A3 or A6 removed one at a time, and K-Medoids (Gower) objective values
def objective(D, k):   # jumlah jarak Gower tiap brand ke medoid terdekat; semua kombinasi medoid dievaluasi (n = 10)
    best = min(itertools.combinations(range(len(D)), k), key=lambda m: D[:, m].min(1).sum())
    return D[:, best].min(1).sum(), [brands[i] for i in best]
obj = []
for k in (2, 3, 4):
    o, m = objective(Dg, k)
    costs = [Dg[:, pam_rs(Dg, k, np.random.default_rng(1000*k + i))[1]].min(1).sum() for i in range(200)]
    obj.append((k, round(o, 4), ', '.join(m), int(sum(abs(c - o) < 1e-9 for c in costs))))
OBJ = pd.DataFrame(obj, columns=['k','Objective_Gower','Medoids','Random_starts_reaching_optimum_of_200'])
drop = []
for lab_, cols_ in (('All five attributes', ('A1','A2','A3','A4','A6')), ('A3 removed', ('A1','A2','A4','A6')),
                    ('A6 removed', ('A1','A2','A3','A4')), ('A3 and A6 removed', ('A1','A2','A4'))):
    D = gower(df, cols=cols_); s = {k: sil(D, pam(D, k)[0]) for k in (2, 3, 4)}
    drop.append((lab_, round(ARI(main[2], pam(D, 2)[0]), 3), round(s[2], 4), round(s[3], 4), round(s[4], 4), max(s, key=s.get)))
DROP = pd.DataFrame(drop, columns=['Attributes_used','ARI_k2_vs_main','Sil_k2','Sil_k3','Sil_k4','Best_k'])
print(OBJ.to_string()); print(DROP.to_string())
bs=pd.DataFrame({f'k={k}':silhouette_samples(Dg,main[k],metric='precomputed').round(3) for k in (2,3)},index=brands)
with pd.ExcelWriter(f'{out}/Results_all_tables.xlsx') as xw:
    T5.to_excel(xw,'Table5_silhouette',index=False); mem.to_excel(xw,'Table6_membership'); ari.to_excel(xw,'ARI',index=False)
    P2.to_excel(xw,'Table7_profile_k2',index=False); P3.to_excel(xw,'Table7_profile_k3',index=False); V2.to_excel(xw,'Table8_variability_k2',index=False); V3.to_excel(xw,'Variability_k3',index=False)
    STAB.to_excel(xw,'Stability',index=False); LOO.to_excel(xw,'Leave_one_out',index=False); W.to_excel(xw,'Table9_weights',index=False); DROP.to_excel(xw,'Table9_drop_A3_A6',index=False); OBJ.to_excel(xw,'KMedoids_objective',index=False); bs.to_excel(xw,'Silhouette_per_brand')
print(T5.to_string()); print(mem.to_string()); print(ari.to_string()); print(P2.to_string()); print(V2.to_string()); print(STAB.to_string()); print(LOO.to_string()); print(W.to_string()); print(bs.to_string()); print('medoids',med)
C=['#1f77b4','#ff7f0e','#2ca02c']; plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(9,4.2),sharey=True)
for a,col,tt in zip(ax,('Silhouette_Euclidean','Silhouette_Gower'),('(a) Evaluated with Euclidean distance','(b) Evaluated with Gower distance')):
    for i,nm in enumerate(('K-Means (Euclidean)','K-Medoids (Euclidean)','K-Medoids (Gower)')):
        s=T5[(T5.Method==nm)&(T5.k<=4)]; a.plot(s.k,s[col],marker='osv'[i] if False else ['o','s','^'][i],ls=['-','--','-'][i],color=C[i],lw=2,label=nm)
    a.set_title(tt);a.set_xticks([2,3,4]);a.set_xlabel('Number of clusters (k)')
ax[0].set_ylabel('Silhouette coefficient');ax[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(f'{out}/Figure1_silhouette.png',dpi=300);plt.close(fig)
s2=silhouette_samples(Dg,main[2],metric='precomputed');o=sorted(range(n),key=lambda i:(main[2][i],-s2[i]));fig,ax=plt.subplots(figsize=(8,4.6))
for p,i in enumerate(o): ax.barh(p,s2[i],color=C[main[2][i]-1]); ax.text(s2[i]+.01,p,f'{s2[i]:.3f}',va='center',fontsize=9)
ax.set_yticks(range(n));ax.set_yticklabels([brands[i]+(' *' if brands[i] in med[2] else '') for i in o]);ax.invert_yaxis();ax.axvline(sil(Dg,main[2]),color='gray',ls='--')
ax.set_xlabel('Silhouette (Gower distance)');ax.set_title('Silhouette per brand, K-Medoids (Gower), k = 2');ax.legend(handles=[Patch(color=C[0],label='Cluster 1'),Patch(color=C[1],label='Cluster 2')],frameon=False,loc='lower right')
fig.tight_layout();fig.savefig(f'{out}/Figure5_silhouette_per_brand_k2.png',dpi=300);plt.close(fig)
from matplotlib.colors import LinearSegmentedColormap
M = P2[['A1','A2','A3_pct','A4','A6_pct']].values.astype(float); S4 = M.copy(); S4[:, 3] *= 100   # semua atribut pada skala alami 0-100 (A4 x 100)
lab4 = ['A1\nPrice\ndifference (%)','A2\nProduct-count\ndifference (%)','A3\nDirect link\n(% of brands)','A4\nInformation\ncompleteness\n(score x 100)','A6\nLoyalty\nprogram\n(% of brands)']
txt4 = [[f'{M[i,0]:.1f}', f'{M[i,1]:.1f}', f'{M[i,2]:.0f}', f'{M[i,3]*100:.1f}', f'{M[i,4]:.0f}'] for i in range(2)]
fig, ax = plt.subplots(figsize=(7.6, 3.4)); im = ax.imshow(S4, cmap=LinearSegmentedColormap.from_list('b', ['#ffffff', '#08519c']), vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(5)); ax.set_xticklabels(lab4, fontsize=8); ax.set_yticks(range(2)); ax.set_yticklabels([f'Cluster {c}\n(n = {m})' for c, m in zip(P2.Cluster, P2.n)]); ax.tick_params(length=0)
for i in range(2):
    for j in range(5): ax.text(j, i, txt4[i][j], ha='center', va='center', fontsize=11, fontweight='bold', color='white' if S4[i,j] > 55 else '#222222')
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, 2, 1), minor=True); ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0)
cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label('Fixed 0-100 scale'); cb.outline.set_visible(False)
fig.savefig(f'{out}/Figure4_heatmap_k2.png', dpi=300, bbox_inches='tight'); plt.close(fig)
