import numpy as np

import matplotlib.pyplot as plt

cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 

showtype='paper_sc'
width=preset_width[showtype]
fontsize=preset_fontsize[showtype]
plt.rcParams.update({'font.size':fontsize})

fig,ax=plt.subplots(1,6,figsize=(width*2,width/3))

from OrnUhl import *

params=get_params()

from ResettingDynamics import * 
from SDEsolve import *

#time step loop
#print(tend,rate)
nens=1000
x0=0
xt=100000
tend=5
dt=0.01
rate=1


for n in [2]:
    params['n']=n
    datset=[]
    datset2=[]
    tstampset=[]
    tstampset2=[]
    from tqdm import tqdm
    #generate version
    for i in tqdm(range(nens)):
        #xs, tstamps, treset = stochastic_trajectory_group_resetting(x0,tend,dt,xt,rate,params,
        #                OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
        xs, tstamps, treset = stochastic_trajectory_group_resetting_v2(x0,0,tend,dt,rate,params,
                        OU_drift,OU_diffusion,select_max,method=step_Euler_Maruyama,resetting_process='Poisson')
        datset.append(np.mean(xs,axis=0))
        tstampset.append(tstamps)
        #xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting(x0,tend,dt,xt,rate,params,
        #                OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
        xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting_v2(x0,0,tend,dt,rate,params,
                        OU_drift,OU_diffusion_mean,max_value_jump,method=step_Euler_Maruyama,resetting_process='Poisson')
        datset2.append(xs2)
        tstampset2.append(tstamps2)
        if i==0: 
            for j in range(params['n']):
                if j==0:
                    ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x(t)$')
                    ax[3].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x(t)$') #only sim
                else:
                    ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)
                    ax[3].plot(tstamps,xs[j],c='grey',alpha=0.2)
            ax[0].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}(t)$')
            ax[4].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}(t)$')
            ax[5].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}(t)$')
            ax[5].plot(tstamps2,xs2,c='C1',label=r'$\zeta(t)$')
    #ax[0].hlines(xt,tstamps[0],tstamps[-1],linestyles='--',colors='black',zorder=20,label='Target')
    ax[0].set_xlabel('time')
    ax[0].set_ylabel('position')
    ax[3].set_xlabel('time') #only simgle
    ax[3].set_ylabel('position')
    ax[4].set_xlabel('time') #only mean
    ax[4].set_ylabel('position')
    ax[5].set_xlabel('time') # mean+center
    ax[5].set_ylabel('position')
    ax[0].annotate('(a)',xy=(-0.1,1.05),xycoords='axes fraction')
    #ax[0].legend()
    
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
    P1,D1,_=ax[2].hist(datsetfull[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'$\bar{x}$')
    P2,D2,_=ax[2].hist(datset2full[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'$\zeta$')
    #ax[2].vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
    #ax[2].vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
    #ax[2].vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
    ax[2].annotate('(c)',xy=(-0.10,1.05),xycoords='axes fraction')
    
    ax[2].set_xlabel('position')
    ax[2].set_ylabel('Probability density')
    ax[2].legend()
    
    from SR_FP_solve import *
    dx=0.05
    xgrid=np.arange(-20,20+0.5*dx,dx)
    #params['n']=10
    sol=get_pdf_evolution_reset_poisson(x0,tend,dt,xgrid,params)
    ax[1].plot(sol['t'],sol['xbar'],label=r'Theory')
    ax[2].plot(xgrid,sol['P'][-1])

fig.tight_layout()
formatter='png'
#plt.savefig('OU_dynamics_tomax_poisson_g10.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.savefig('figs/fig2_ph.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.savefig('figs/pr_tra3.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
