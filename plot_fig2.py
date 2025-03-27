#preset factors for figure sizes
cm=1./2.54 #inch to cm
sizein={'inch':1,'cm':cm}
preset_width={'aps1c':3+3/8.,'aps1.5c':5+1/16.,'aps2c':6+6/8.,'screen':13} 
preset_fontsize={'aps1c':10,'aps1.5c':10,'aps2c':10,'screen':12} 

import matplotlib.pyplot as plt

display='aps1c'
#display='aps2c'
unit='inch'
width=preset_width[display] * sizein[unit]
plt.rcParams.update({'font.size':preset_fontsize[display],'font.family':'Times New Roman','mathtext.fontset':'cm'})

fig,ax=plt.subplots(2,1,figsize=(width,width*1.3))
ax[0].annotate('(a)',xy=(-0.1,1.05),xycoords='axes fraction')
ax[1].annotate('(b)',xy=(-0.1,1.05),xycoords='axes fraction')

axins=ax[1].inset_axes((0.5,0.15,0.4,0.4))

from OrnUhl import *

params=get_params()

from ResettingDynamics import * 
from ResettingPoint import * 
from SDEsolve import *

from SR_mean_theor import *

#time step loop
#print(tend,rate)
nens=1000
x0=1
xt=100000
tend=10
dt=0.01
rate=1


#data generate version
datset=[]
datset2=[]
tstampset=[]
tstampset2=[]
params['n']=10
from tqdm import tqdm
for i in tqdm(range(nens)):
    #xs, tstamps, treset = stochastic_trajectory_group_resetting(x0,tend,dt,xt,rate,params,
    #                OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
    xs, tstamps, treset = stochastic_trajectory_group_resetting_v2(x0,0,tend,dt,params,
                    OU_drift,OU_diffusion,select_max,method=step_Euler_Maruyama,resetting_process='Poisson')
                    #OU_drift,OU_diffusion,select_random_withconstsp,method=step_Euler_Maruyama,resetting_process='Poisson')
    datset.append(np.mean(xs,axis=0))
    tstampset.append(tstamps)
    #xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting(x0,tend,dt,xt,rate,params,
    #                OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
    xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting_v2(x0,0,tend,dt,params,
                    OU_drift,OU_diffusion_mean,Gumbel_jump,method=step_Euler_Maruyama,resetting_process='Poisson')
                    #OU_drift,OU_diffusion_mean,max_value_jump,method=step_Euler_Maruyama,resetting_process='Poisson')
    datset2.append(xs2)
    #datset2.append(np.mean(xs2,axis=0))
    tstampset2.append(tstamps2)
    if i==0: 
        for j in range(params['n']):
            if j==0:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x(t)$')
                #ax[0].plot(tstamps2,xs2[j],c='violet',alpha=0.2,label=r'$x(t)$')
            else:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)
                #ax[0].plot(tstamps2,xs2[j],c='violet',alpha=0.2)
        ax[0].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}(t)$')
        #ax[0].plot(tstamps2,np.mean(xs2,axis=0),c='C4',label=r'$\bar{x}(t)$')
        #ax[0].plot(tstamps2,xs2,c='C4',label=r'$\bar{x}(t)$')
ax[0].set_xlabel(r'Time $t$')
ax[0].set_ylabel(r'Position $x$')
ax[0].hlines(0,0,tend,colors='red')
ax[0].annotate(r'$x_{\rm CM}$',xy=(0.1,0.1),xycoords='axes fraction',c='C0')

#Panel (b)
#data generate version
datset=[]
datset2=[]
tstampset=[]
tstampset2=[]
params['n']=100
from tqdm import tqdm
for i in tqdm(range(nens)):
    #xs, tstamps, treset = stochastic_trajectory_group_resetting(x0,tend,dt,xt,rate,params,
    #                OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
    xs, tstamps, treset = stochastic_trajectory_group_resetting_v2(x0,0,tend,dt,params,
                    OU_drift,OU_diffusion,select_max,method=step_Euler_Maruyama,resetting_process='Poisson')
                    #OU_drift,OU_diffusion,select_random_withconstsp,method=step_Euler_Maruyama,resetting_process='Poisson')
    datset.append(np.mean(xs,axis=0))
    tstampset.append(tstamps)
    #xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting(x0,tend,dt,xt,rate,params,
    #                OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
    xs2, tstamps2,treset2 = stochastic_trajectory_effective_resetting_v2(x0,0,tend,dt,params,
                    OU_drift,OU_diffusion_mean,Gumbel_jump,method=step_Euler_Maruyama,resetting_process='Poisson')
                    #OU_drift,OU_diffusion_mean,max_value_jump,method=step_Euler_Maruyama,resetting_process='Poisson')
    datset2.append(xs2)
    #datset2.append(np.mean(xs2,axis=0))
    tstampset2.append(tstamps2)

#tstampfull=stamp_merge(tstampset)
#datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
datset=np.array(datset)
datset2=np.array(datset2)
#np.savetxt('sim_single_fig2.txt',datset)
#np.savetxt('sim_eff_fig2.txt',datset2)
#np.savetxt('sim_tstamp_fig2.txt',tstamps)
'''
#data load version
datset=np.loadtxt('sim_single_fig2.txt')
datset2=np.loadtxt('sim_eff_fig2.txt')
tstamps=np.loadtxt('sim_tstamp_fig2.txt')
tstamps2=np.loadtxt('sim_tstamp_fig2.txt')
'''
mean=np.mean(datset,axis=0)
mean2=np.mean(datset2,axis=0)
#ax[1].xscale('log')
ax[1].set_xlabel(r'Time $t$')
ax[1].set_ylabel(r'Position')
ax[1].annotate(r'$\langle x_{\rm CM}\rangle$',xy=(0.1,0.1),xycoords='axes fraction',c='C0')
ax[1].annotate(r'$\langle \zeta \rangle$',xy=(0.1,0.1),xycoords='axes fraction',c='C1')
ax[1].annotate(r'ME',xy=(0.1,0.1),xycoords='axes fraction',c='C2')
ax[1].plot(tstamps,mean,label=r'$\bar{x}(t)$')
#ax[1].plot(tstamps,datset,label=r'$\bar{x}(t)$')
ax[1].plot(tstamps2,mean2,label=r'$\zeta(t)$')

#Histogram in last time
P1,D1,_=axins.hist(datset[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'$\bar{x}$')
P2,D2,_=axins.hist(datset2[:,-1],density=True,alpha=0.3,bins=np.linspace(-10,10,100),label=r'$\zeta$')
insetmin=np.floor(min([min(datset[:,-1]),min(datset2[:,-1])]))
insetmax=np.ceil(max([max(datset[:,-1]),max(datset2[:,-1])]))

axins.set_xlabel(r'$x_{\rm CM}$,$\zeta$')
axins.set_ylabel(r'$P(x_{\rm CM}),P(\zeta)$')

import pickle
dx=0.05
xgrid=np.arange(-20,20+0.5*dx,dx)
from SR_FP_solve import *
#params['n']=10

#sol=get_pdf_evolution_reset_poisson_v2(x0,tend,dt,xgrid,params)
#np.save('th_eff_fig2.pkl',sol,allow_pickle=True)
#sol=np.load('th_eff_fig2.pkl',allow_pickle=True)
#with open('th_eff_fig2_fixn100_v2_x01.pkl','wb') as f:
#    pickle.dump(sol,f)
with open('th_eff_fig2_fixn100_v2_x01.pkl','rb') as f:
    sol=pickle.load(f)

ax[1].plot(sol['t'],sol['xbar'],label=r'Theory')
stat=stationary_solution_v2(params)
stat_r=stationary_resetting(params)
ax[1].hlines(stat,0,tend,colors='black',ls=':')
ax[1].set_ylim(ymin=0)
ax[0].set_xlim(xmin=0,xmax=10)
ax[1].set_xlim(xmin=0,xmax=10)

import scipy.stats as st
axins.plot(xgrid,sol['P'][-1])
#mean=OU_mean(x0,tend,params)
#params['D']=params['D']/params['n']
#var=OU_var(tend,params)
#axins.plot(xgrid,st.norm.pdf(xgrid,loc=mean,scale=np.sqrt(var)))
axins.set_xticks([0,insetmax])
axins.set_xlim(xmin=insetmin,xmax=insetmax)
_,ymax=axins.get_ylim()
axins.vlines(stat,0,ymax,colors='black',ls=':')
axins.vlines(stat_r,0,ymax,colors='black',ls='--')

fig.tight_layout()
#name='figs/fig2_Vergausift'
#name='figs/fig2_handfix'
name='figs/fig2_fix_2_2'
formatter='svg'
plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.savefig('OU_dynamics_tomax_poisson_g10.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.savefig('figs/fig2_ph.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.savefig('figs/pr_tra3.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
