import numpy as np, pandas as pd, glob, re, os, sys, json
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
from mf_torch.paths import DATA_DIR as D
runs=sorted({re.search(r'(PW\d+)_T3D',f).group(1) for f in glob.glob(f'{D}/PW*_T3D.csv')},key=lambda s:int(s[2:]))
# approximate node volume weights by inverse local density: use k-th neighbour distance^d (crude but better than none)
def weights(c, d):
    w=np.empty(len(c))
    for s in range(0,len(c),3000):
        dist=np.sqrt(((c[s:s+3000,None,:]-c[None,:,:])**2).sum(-1)); dist.sort(1); w[s:s+3000]=dist[:,6]**d
    return w
acc=None; n=0; nn_rmse=[]
for run in runs:
    A2=pd.read_csv(f'{D}/{run}_T2D.csv',comment='%',header=None).values; A3=pd.read_csv(f'{D}/{run}_T3D.csv',comment='%',header=None).values
    if A2.shape[1]!=A3.shape[1]-1: continue
    if acc is None:
        r2,z2=A2[:,0],A2[:,1]; x,y,z=A3[:,:3].T; rho=np.hypot(x,y); dsat=np.hypot(x-0.44,y); eps=1e-2
        zc2=np.abs(z2-0.6); zc3=np.abs(z-0.6)
        w2=weights(A2[:,:2],2)*r2; w3=weights(A3[:,:3],3)
        reg2={'wall (r=0.77 m)':(np.abs(r2-0.77)<=0.03)&(zc2<=0.5),'central crucible':(r2<=0.2+eps)&(zc2<=0.5+eps),
              'satellite, whole':(r2>=0.3279-eps)&(r2<=0.5521+eps)&(zc2<=0.5+eps),'satellite core':(np.abs(r2-0.44)<=0.05)&(zc2<=0.4)}
        reg3={'wall (r=0.77 m)':(np.abs(rho-0.77)<=0.03)&(zc3<=0.5),'central crucible':(rho<=0.2+eps)&(zc3<=0.5+eps),
              'satellite, whole':(dsat<=0.2+eps)&(zc3<=0.5+eps),'satellite core':(dsat<=0.09)&(zc3<=0.4)}
        acc={k:np.zeros((2,A2.shape[1]-2)) for k in reg2}; t50={k:[] for k in reg2}
    T2=A2[:,2:]; T3=A3[:,3:]; t=np.arange(T2.shape[1])*0.5
    for k in reg2:
        m2=(T2[reg2[k]]*w2[reg2[k],None]).sum(0)/w2[reg2[k]].sum(); m3=(T3[reg3[k]]*w3[reg3[k],None]).sum(0)/w3[reg3[k]].sum()
        acc[k][0]+=m2; acc[k][1]+=m3
        f=lambda m: t[np.argmax(m>=m[0]+0.5*(m.max()-m[0]))]
        t50[k].append((f(m2),f(m3)))
    n+=1
print('runs',n)
out={}
for k in acc:
    m2,m3=acc[k]/n; a=np.array(t50[k])
    out[k]={'t':t.tolist(),'T3':m3.round(0).tolist(),'bias':(m2-m3).round(0).tolist(),'t50_2d':a[:,0].mean().round(2),'t50_3d':a[:,1].mean().round(2),'maxbias':float(np.abs(m2-m3).max().round(0)),'at':float(t[np.abs(m2-m3).argmax()])}
    print(f'{k:18s} t50 2D {a[:,0].mean():.2f} 3D {a[:,1].mean():.2f} h | max |bias| {np.abs(m2-m3).max():.0f} C at {t[np.abs(m2-m3).argmax()]} h')
    print('   bias @ 1..10h:', [int(v) for v in (m2-m3)[2:21:2]])
json.dump(out, open('results/region_bias_mean35.json','w'))
