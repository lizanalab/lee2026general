
#preset factors for figure sizes
cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':9,'paper_sc':9,'screen':12} 

import matplotlib.pyplot as plt

display='paper_dc'
width=preset_width[display]
plt.rcParams.update({'font.size':preset_fontsize[display]})

fig,ax=plt.subplots(1,1,figsize=(width,width*3/4))

from SR_OUprocess_period import *
from tqdm import tqdm
import scipy.optimize as opt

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
x0=10.0 #initial
xt=x0-5.0 #target

params={}
params['r']=r
params['s']=s
params['mu']=mu
params['N0']=N0
params['tau']=tcycle
params['xt']=x0#xt #target
params['ncomm']=ncomm

#time step loop
#print(tend,tcycle)
nens=1000
datset=[]
xrange=np.linspace(-5,5,500)
for x in tqdm(xrange):
    datset2=[]
    params['xt']=x #target
    for i in range(nens):
        xs2, tstamps2 = stochastic_resetting_trajectory(x,tend,deltat,x,tcycle,params,
                        OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama)
        datset2.append(xs2[-1])
    datset.append(np.mean(datset2))

ax.plot(xrange,xrange,ls=':',c='black')
ax.plot(xrange,datset)

x1=stationary_resetting(params,1)
x2=stationary_resetting(params,-1)

ax.vlines([x1,x2],-5,5,ls='--',colors='green')
ax.set_xlabel('target')
ax.set_ylabel('stationary')

fig.tight_layout()
formatter='png'
#plt.savefig('OU_stationary.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
