import numpy as np

import matplotlib.pyplot as plt

cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 

width=preset_width['screen']
fontsize=preset_fontsize['screen']
plt.rcParams.update({'font.size':fontsize})

fig,ax=plt.subplots(1,3,figsize=(width,width/3))

from SR_OUprocess_poisson import *
from SR_single_partial import *
#parameter setting
mu=0.0
r=1.0#0.0010
s=2
N0=1000
ncomm=10
tcycle=1#np.log(ncomm+1)/r
deltat=0.01#/(r*N0)#0.01
ncycle=10
tend=tcycle*ncycle
x0=0.0 #initial
xt=11.0 #target

params={}
params['r']=r
params['s']=s
params['mu']=mu
params['N0']=N0
params['tau']=tcycle
params['xt']=xt #target
params['ncomm']=ncomm
params['alpha']=1. # 0= no resetting, 1= go to origin

#time step loop
#print(tend,tcycle)
nens=1000
datset=[]
datset2=[]
tstampset=[]
tstampset2=[]
from tqdm import tqdm
for i in tqdm(range(nens*ncomm)):
    xs0, tstamps, treset = stochastic_resetting_trajectory_singlepartial(x0,tend,deltat,xt,tcycle,params,
                    OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
    datset.append(np.mean(xs,axis=0))
    tstampset.append(tstamps)
for i in tqdm(range(nens)):
    xs, tstamps, treset = stochastic_selecting_trajectory(x0,tend,deltat,xt,tcycle,params,
                    OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
    datset.append(np.mean(xs,axis=0))
    tstampset.append(tstamps)
    xs2, tstamps2,treset2 = stochastic_resetting_trajectory(x0,tend,deltat,xt,tcycle,params,
                    OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
    datset2.append(xs2)
    tstampset2.append(tstamps2)
    
    if i==0: 
        for j in range(ncomm):
            if j==0:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x(t)$')
            else:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)
        ax[0].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}(t)$')
        ax[0].plot(tstamps2,xs2,c='C1',label=r'$\zeta(t)$')
        
#ax[0].hlines(xt,tstamps[0],tstamps[-1],linestyles='--',colors='black',zorder=20,label='Target')
ax[0].set_xlabel('time')
ax[0].set_ylabel('position')
ax[0].annotate('(a)',xy=(-0.1,1.05),xycoords='axes fraction')
ax[0].legend()

tstampfull=stamp_merge(tstampset)
datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
datset2full,tstamp2full=data_on_merged_stamp(datset2,tstampset2)
mean=np.mean(datsetfull,axis=0)
mean2=np.mean(datset2full,axis=0)
#datset=np.array(datset)
#datset2=np.array(datset2)
#mean=np.mean(datset,axis=0)
#mean2=np.mean(datset2,axis=0)
#ax[1].xscale('log')
ax[1].set_xlabel('time')
ax[1].set_ylabel('position')
ax[1].plot(tstampfull,mean,label=r'$\bar{x}(t)$')
ax[1].plot(tstamp2full,mean2,label=r'$\zeta(t)$')
#ax[1].hlines(xt,tstamps[0],tstamps[-1],linestyles='--',colors='black',zorder=20,label=r'$x_{tgt}$')
#zetar=stationary_resetting(params,1)
#zetar2=stationary_resetting(params,-1)
#ax[1].hlines(zetar,tstamps[0],tstamps[-1],linestyles='--',colors='green',zorder=20,label=r'$\zeta_{b}$')
#ax[1].hlines(zetar2,tstamps[0],tstamps[-1],linestyles='--',colors='green',zorder=20,label='Bound')
ax[1].legend()
ax[1].annotate('(b)',xy=(-0.10,1.05),xycoords='axes fraction')


#Histogram in last time
swarmmax=np.max(datsetfull[:,-1].reshape(ncomm,nens),axis=0)
P1,D1,_=ax[2].hist(swarmmax,density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'Swamp,w/o reset')
#_,_,_=ax[2].hist(datsetfull[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'')
#P1,D1,_=ax[2].hist(datsetfull[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'$\bar{x}$')
P2,D2,_=ax[2].hist(datset2full[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'Group reset')
#ax[2].vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
#ax[2].vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
#ax[2].vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
ax[2].annotate('(c)',xy=(-0.10,1.05),xycoords='axes fraction')

ax[2].set_xlabel('position')
ax[2].set_ylabel('Probability density')
ax[2].legend()


from SR_FP_solve import *
dx=0.05
xgrid=np.arange(-10,10+0.5*dx,dx)
sol=get_pdf_evolution_reset_poisson(x0,tend,deltat,xgrid,params)
ax[1].plot(sol['t'],sol['xbar'])
ax[2].plot(xgrid,sol['P'][-1])



fig.tight_layout()
formatter='png'
plt.savefig('OU_dynamics_tomax_poisson_g10.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
