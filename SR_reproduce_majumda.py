import numpy as np

import matplotlib.pyplot as plt

cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 

showtype='screen'
width=preset_width[showtype]
fontsize=preset_fontsize[showtype]
plt.rcParams.update({'font.size':fontsize})

fig,ax=plt.subplots(1,3,figsize=(width,width/3))

from OrnUhl import *
def drift(x,params,**kwargs):
    return 0

params=get_params()
print(params)

from ResettingDynamics import * 
from SDEsolve import *

nens=1000
x0=0
xt=100000
tend=15
dt=0.01
rate=1

params['n']=10

datset=[]
datset2=[]
tstampset=[]
tstampset2=[]
from tqdm import tqdm
#generate version
for i in tqdm(range(nens)):
    xs, tstamps, treset = stochastic_trajectory_group_resetting(x0,tend,dt,xt,rate,params,
                    drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
    datset.append(np.mean(xs,axis=0))
    tstampset.append(tstamps)
    if i==0: 
        for j in range(params['n']):
            if j==0:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x(t)$')
            else:
                ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)

    datset2.append(xs[0,-1])

x=np.arange(-10,10,0.2)
ax[1].hist(datset2,bins=x,density=True)
ax[1].plot(x,np.sqrt(rate/4./params['D'])*np.exp(-np.sqrt(rate/params['D'])*np.abs(x)))

plt.show()
