"""Illustrative example for the principle figure: heater with constant duty,
g(x) = F (T - T0) - Q/c = 0.  TabPFN v2 regressor (CPU)."""
import os

import numpy as np
import torch
from tabpfn import TabPFNRegressor

rng=np.random.default_rng(3)
T0,QC=20.0,60.0; sF,sT=0.04,0.8; n=300
f=lambda F: T0+QC/F
Fs=rng.uniform(1.0,4.0,n); X=np.c_[Fs,f(Fs)]; H=X+rng.normal(0,1,(n,2))*[sF,sT]
xs=np.array([1.80,f(1.80)]); y=xs+np.array([0.07,1.4])
ck=os.environ['CK']
def model(i):
    m=TabPFNRegressor(device='cpu',n_estimators=4,model_path=ck,random_state=0)
    m.fit(H[:,[1-i]],H[:,i]); return m
P=np.array([0.5,0.15865525,0.84134475])
def summ(m,q):
    o=m.predict(np.atleast_2d(q).reshape(-1,1),output_type='full')
    c,l=o['criterion'],o['logits']
    Q=np.stack([c.icdf(l,float(p)).numpy() for p in P],1)
    return Q,c,l
out={}
for i,name in [(0,'F'),(1,'T')]:
    m=model(i); oth=y[1-i]
    grid=np.linspace(H[:,1-i].min(),H[:,1-i].max(),120)
    Qg,_,_=summ(m,grid); out[f'grid_{name}']=grid; out[f'med_{name}']=Qg[:,0]
    Q,c,l=summ(m,np.array([oth])); nu=Q[0,0]; s=(Q[0,2]-Q[0,1])/2
    pr=torch.softmax(l,-1)[0].numpy(); b=c.borders.numpy(); w=np.diff(b); mid=(b[:-1]+b[1:])/2
    out[f'dens_x_{name}']=mid; out[f'dens_{name}']=pr/w
    out[f'cdf_{name}']=float(c.cdf(l,torch.tensor([[y[i]]],dtype=l.dtype)).numpy().ravel()[0]) if hasattr(c,'cdf') else np.nan
    # slope by central differences, step h * sbar (linear-regression residual sd)
    Z=np.c_[np.ones(n),H[:,1-i]]; res=H[:,i]-Z@np.linalg.lstsq(Z,H[:,i],rcond=None)[0]
    Zj=np.c_[np.ones(n),H[:,i]]; resj=H[:,1-i]-Zj@np.linalg.lstsq(Zj,H[:,1-i],rcond=None)[0]
    h=1.0*resj.std()   # default: h = 1 global conditional scale
    Qp,_,_=summ(m,np.array([oth+h,oth-h])); beta=(Qp[0,0]-Qp[1,0])/(2*h)
    out[f'nu_{name}']=nu; out[f's_{name}']=s; out[f'beta_{name}']=beta
    print(name,'nu',nu,'s',s,'beta',beta,'h',h)
np.savez(os.environ['OUTF'],H=H,y=y,xs=xs,sF=sF,sT=sT,T0=T0,QC=QC,**out)
