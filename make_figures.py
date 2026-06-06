"""Regenerate key figures (PNG) for the interview-prep PDF, mirroring the notebook."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.metrics import r2_score, mean_squared_error

def load(f):
    d = pd.read_csv(f); d.columns=[c.strip() for c in d.columns]
    d["Date"]=pd.to_datetime(d["Date"]); return d.set_index("Date")
tr, te, te3 = load("train_data.csv"), load("test_data.csv"), load("test_data_3M.csv")
MY={'ZC025YR':0.25,'ZC050YR':0.5,'ZC075YR':0.75,'ZC100YR':1.0,'ZC200YR':2.0,
    'ZC500YR':5.0,'ZC1000YR':10.0,'ZC2000YR':20.0,'ZC3000YR':30.0}
SH='ZC025YR'; TGT=['ZC050YR','ZC075YR','ZC100YR','ZC200YR']; taus=np.array([MY[c] for c in TGT])
def AB(k,th,s,tau):
    g=np.sqrt(k**2+2*s**2); eg=np.exp(g*tau); den=(g+k)*(eg-1)+2*g
    return (2*g*np.exp((k+g)*tau/2)/den)**(2*k*th/s**2), 2*(eg-1)/den
def yld(k,th,s,tau,r):
    A,B=AB(k,th,s,tau); return (B*r-np.log(A))/tau
def inv(k,th,s,y3,t3=0.25):
    A,B=AB(k,th,s,t3); return (t3*y3+np.log(A))/B
def fit_theta(k,s,y3,Y):
    def L(lt):
        th=np.exp(lt); r=inv(k,th,s,y3)
        if np.any(r<=0): return 1e9
        return np.mean((np.column_stack([yld(k,th,s,t,r) for t in taus])-Y)**2)
    return float(np.exp(minimize_scalar(L,bounds=(np.log(5e-3),np.log(0.15)),method='bounded').x))
# calibrate (matches notebook: sigma realised, CV pick kappa)
sig=float(np.sqrt(np.mean(np.diff(tr[SH].values)**2/(tr[SH].values[:-1]*(1/252)))))
y3,Y=tr[SH].values,tr[TGT].values; n=len(tr); cut=int(n*0.7)
best=None
for k in [0.1,0.15,0.2,0.25,0.3,0.4,0.5]:
    th=fit_theta(k,sig,y3[:cut],Y[:cut])
    v=r2_score(Y[cut:].ravel(),np.column_stack([yld(k,th,sig,t,inv(k,th,sig,y3[cut:])) for t in taus]).ravel())
    if best is None or v>best[2]: best=(k,th,v)
k=best[0]; th=fit_theta(k,sig,y3,Y)
r_te=inv(k,th,sig,te3[SH].values)
pred={c:yld(k,th,sig,MY[c],r_te) for c in TGT}
print(f"calib k={k} th={th:.4f} sig={sig:.4f} feller={2*k*th-sig**2:+.5f}")

# Fig 1: regime shift
fig,ax=plt.subplots(1,2,figsize=(11,3.8))
for c in MY: ax[0].plot(tr.index,tr[c]*100,lw=.7)
ax[0].set(title="Training yields 2016–2024 (regime shift)",ylabel="Yield (%)")
shared=list(te.columns)
ax[1].plot([MY[c] for c in shared],[tr[c].mean()*100 for c in shared],"o-",label="train mean")
ax[1].plot([MY[c] for c in shared],[te[c].mean()*100 for c in shared],"s-",label="test mean")
ax[1].set(title="Mean curve: train vs test",xlabel="Maturity (yrs)",ylabel="Yield (%)"); ax[1].legend()
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig_regime.png",dpi=130); plt.close()

# Fig 2: OOS reconstruction
fig,axes=plt.subplots(2,2,figsize=(11,6))
for a,c in zip(axes.ravel(),TGT):
    R2=r2_score(te[c].values,pred[c]); rm=np.sqrt(mean_squared_error(te[c].values,pred[c]))*1e4
    a.plot(te.index,te[c]*100,label="actual",lw=1.1)
    a.plot(te.index,pred[c]*100,"--",label="CIR from 3M",lw=1.1)
    a.set_title(f"{MY[c]:g}y  OOS R²={R2:.3f}, RMSE={rm:.0f}bps"); a.legend(fontsize=8); a.grid(alpha=.3)
    a.set_ylabel("Yield (%)")
plt.suptitle("Out-of-sample yield reconstruction from the 3M rate",y=1.01)
plt.tight_layout(); plt.savefig("fig_oos.png",dpi=130); plt.close()

# Fig 3: scorecard bar
ols={c:np.polyval(np.polyfit(tr[SH],tr[c],1),te3[SH].values) for c in TGT}
ols_p=r2_score(te[TGT].values.ravel(),np.column_stack([ols[c] for c in TGT]).ravel())
cir_p=r2_score(te[TGT].values.ravel(),np.column_stack([pred[c] for c in TGT]).ravel())
fig,ax=plt.subplots(figsize=(7,3.6))
names=["Naive free-OLS","Base CIR (ours)"]; vals=[ols_p,cir_p]
b=ax.bar(names,vals,color=["#bbb","#2a7"]) ; ax.axhline(0.85,color="r",ls="--",label="0.85 bar")
for r,v in zip(b,vals): ax.text(r.get_x()+r.get_width()/2,v+.01,f"{v:.3f}",ha="center")
ax.set(ylim=(0.7,1.0),ylabel="Out-of-sample pooled R²",title="Selection criterion: CIR beats benchmark & clears bar")
ax.legend(); plt.tight_layout(); plt.savefig("fig_score.png",dpi=130); plt.close()
print("figures saved")
