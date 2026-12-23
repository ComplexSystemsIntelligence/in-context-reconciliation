"""Plot figures/fig_principle.pdf from fig_principle_data.npz (written by fig_principle_compute.py).
Local precision, posterior mean and projection follow tabpfn_dr.precision / posterior_mean / tpfn_hybrid."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

C=dict(Data='#D55E00',Learn='#0072B2',Phys='#009E73',Est='#CC79A7',Prior='#56B4E9',Grey='#555555')
Z=np.load('fig_principle_data.npz'); H,y,xs=Z['H'],Z['y'],Z['xs']
sF,sT,T0,QC=[float(Z[k]) for k in ['sF','sT','T0','QC']]; sig=np.array([sF,sT])
f=lambda F: T0+QC/F; g=lambda x: x[0]*(x[1]-T0)-QC; J=lambda x: np.array([x[1]-T0,x[0]])
Fg=np.linspace(0.95,4.05,300); win=(1.60,2.02,49.0,58.8)
nu=np.array([float(Z['nu_F']),float(Z['nu_T'])]); s=np.array([float(Z['s_F']),float(Z['s_T'])]); beta=np.array([float(Z['beta_F']),float(Z['beta_T'])])
r=y-nu; rho=np.minimum(sig**2/s**2,1)
L=np.diag(1/s**2); L[0,1]=L[1,0]=-0.5*(beta[0]/s[0]**2+beta[1]/s[1]**2)
D=np.diag(np.diag(L)); Sy=np.linalg.inv(L); m=y-Sy@D@r
Dm=np.diag(1/np.sqrt(np.diag(L))); w_,V_=np.linalg.eigh(Dm@L@Dm); a=np.sqrt(np.diag(L))*V_[:,-1]
xt=y-rho*r; S=np.diag(rho*s**2); xh=xt.copy()
for _ in range(30):
    A=J(xh); xh=xt-S@A*((g(xh)+A@(xt-xh))/(A@S@A))
wv,Vv=np.linalg.eigh(Sy); ang=np.degrees(np.arctan2(Vv[1,1],Vv[0,1]))
plt.rcParams.update({"font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"font.family":"serif","mathtext.fontset":"cm"})
def draw2(fn):
    fig,(a1,a2)=plt.subplots(1,2,figsize=(6.0,2.6),gridspec_kw=dict(width_ratios=[1,1.15]))
    a1.scatter(H[:,0],H[:,1],s=4,c='#999999',lw=0,label=r'history $\mathcal{H}$')
    a1.plot(Fg,f(Fg),c=C['Phys'],lw=1.8,label=r'balance $g(\mathbf{x})=0$')
    a1.plot(Z['grid_T'],Z['med_T'],c=C['Learn'],lw=1.1,ls='--',label=r'network median $\nu_2(y_1)$')
    a1.add_patch(Rectangle((win[0],win[2]),win[1]-win[0],win[3]-win[2],fill=False,ec='k',lw=0.7))
    a1.plot(*y,'o',c=C['Data'],ms=3.5)
    a1.set_xlabel(r'$x_1$: flow $F$ (kg/s)'); a1.set_ylabel(r'$x_2$: outlet temperature $T$ ($^\circ$C)')
    a1.legend(frameon=False,loc='upper right',fontsize=7,handlelength=1.6)
    a1.set_title('(a) history and balance',fontsize=9,loc='left')
    sel=(H[:,0]>win[0])&(H[:,0]<win[1])&(H[:,1]>win[2])&(H[:,1]<win[3])
    a2.scatter(H[sel,0],H[sel,1],s=6,c='#bbbbbb',lw=0)
    for k,al in [(1,0.20),(2,0.08)]:
        a2.add_patch(Ellipse(m,2*k*np.sqrt(wv[1]),2*k*np.sqrt(wv[0]),angle=ang,fc=C['Prior'],ec='none',alpha=al))
    a2.plot(Fg,f(Fg),c=C['Phys'],lw=1.8)
    a2.axvline(y[0],c=C['Grey'],lw=0.5,ls=':'); a2.axhline(y[1],c=C['Grey'],lw=0.5,ls=':')
    kT,kF=0.22,0.2
    k=(Z['dens_T']*kT>0.002)&(Z['dens_x_T']>win[2]); xT,dT=Z['dens_x_T'][k],Z['dens_T'][k]
    a2.fill_betweenx(xT,y[0],y[0]+kT*dT,color=C['Learn'],alpha=0.25,lw=0); a2.plot(y[0]+kT*dT,xT,c=C['Learn'],lw=1)
    k=(Z['dens_F']*kF>0.05)&(Z['dens_x_F']>win[0]); xF,dF=Z['dens_x_F'][k],Z['dens_F'][k]
    a2.fill_between(xF,y[1],y[1]+kF*dF,color=C['Learn'],alpha=0.25,lw=0); a2.plot(xF,y[1]+kF*dF,c=C['Learn'],lw=1)
    a2.plot([y[0],y[0]+kT*0.4],[nu[1]]*2,c=C['Learn'],lw=1.6); a2.plot([nu[0]]*2,[y[1],y[1]+kF*8.0],c=C['Learn'],lw=1.6)
    a2.text(y[0]+0.1,nu[1]-0.9,r'$q_2(y_2\mid y_1)$',fontsize=8,color=C['Learn'])
    a2.text(y[0]+0.006,nu[1]+0.05,r'$\nu_2$',fontsize=8,color=C['Learn'],va='bottom')
    a2.text(1.625,57.2,r'$q_1(y_1\mid y_2)$',fontsize=8,color=C['Learn'])
    a2.text(nu[0]+0.004,y[1]+1.75,r'$\nu_1$',fontsize=8,color=C['Learn'])
    # residual r_2 bracket
    xb=y[0]-0.012
    a2.annotate('',(xb,nu[1]),(xb,y[1]),arrowprops=dict(arrowstyle='<->',color=C['Grey'],lw=0.7,shrinkA=0,shrinkB=0))
    a2.text(xb-0.004,0.5*(nu[1]+y[1])-0.6,r'$r_2$',color=C['Grey'],ha='right',fontsize=8)
    t=np.array([-a[1],a[0]]); t=t/np.linalg.norm(t/np.array([0.42,9.8]))
    seg=np.array([m-0.4*t,m+0.4*t]); a2.plot(seg[:,0],seg[:,1],c=C['Learn'],ls='--',lw=1.1)
    a2.text(2.015,58.6,'shaded: local Gaussian model\ndashed: learned balance',fontsize=7.2,color=C['Learn'],va='top',ha='right',bbox=dict(fc='white',ec='none',pad=1))
    a2.plot(*y,'o',c=C['Data'],ms=5,zorder=5); a2.text(y[0]+0.008,y[1]+0.2,r'$\mathbf{y}$',color=C['Data'],fontsize=9)
    a2.annotate('',xt,y,arrowprops=dict(arrowstyle='->',color=C['Est'],lw=1.1,shrinkA=3,shrinkB=3))
    a2.plot(*xt,'o',ms=4,mfc='white',mec=C['Est'],zorder=5); a2.text(xt[0]-0.01,xt[1]-0.15,r'$\tilde{\mathbf{x}}$',color=C['Est'],ha='right',va='top',fontsize=9)
    a2.annotate('',xh,xt,arrowprops=dict(arrowstyle='->',color=C['Est'],lw=1.1,shrinkA=2,shrinkB=2))
    a2.plot(*xh,'o',c=C['Est'],ms=4.5,zorder=6); a2.text(xh[0]+0.006,xh[1]-0.3,r'$\hat{\mathbf{x}}$',color=C['Est'],fontsize=9,va='top')
    a2.plot(*xs,'x',c='k',ms=4.5,mew=0.9,zorder=7)
    a2.set_xlim(win[0],win[1]); a2.set_ylim(win[2],win[3])
    a2.set_xlabel(r'$x_1$: flow $F$ (kg/s)'); a2.set_title('(b) around the measurement $\\mathbf{y}$',fontsize=9,loc='left')
    fig.tight_layout(); fig.savefig(fn+'.pdf'); fig.savefig(fn+'_prev.png',dpi=150); plt.close(fig)

if __name__=='__main__':
    draw2('fig_principle')
