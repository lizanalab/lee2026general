import numpy as np

#preset factors for figure sizes
cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_ldc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':9,'paper_ldc':9,'screen':12} 

import matplotlib.pyplot as plt

display='paper_dc'
width=preset_width[display]*1.5
plt.rcParams.update({'font.size':preset_fontsize[display]})


from SR_mean_theor import *
from OrnUhl import get_params

fig,ax=plt.subplots(1,2,figsize=(width,width/2))

#fig a
ncomm=10
datt=[]
theot=[]
taus=np.arange(0.2,10,0.2)
xtau=[]
xsttau=[]
params=get_params()
t0=0
tf=15
dt=0.01

print('plot r')
for tau in taus[2:]:#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['tau']=tau
    datt.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    theot.append(np.loadtxt('dat/resetting_theory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    print(np.shape(theot[-1]))
    xtau.append(integral(t0,tf,dt,params))
    xsttau.append(stationary_solution(params))
datt=np.array(datt)
theot=np.array(theot)
dx=0.05
xgrid=np.arange(-10,10+0.5*dx,dx)
xgridex=np.arange(-20,20+0.5*dx,dx)
thmean=np.dot(theot,xgrid)*dx

ax[0].plot(1/taus[2:],np.mean(datt,axis=1),label='Simulation',c='C1')#/np.sqrt(2.))
#ax[0].plot(1/taus,thmean,label='mean of theory')
#ax[0].plot(1/taus,xtau,label='mean field')
ax[0].plot(1/taus[2:],xsttau,label='Master eq.',c='C2')
ax[0].set_xlabel('Mean resetting rate')
ax[0].set_ylabel('Mean at stationary')
ax[0].set_xscale('log')
ax[0].set_yscale('log')
ax[0].legend(frameon=False)



print('plot n')
tau=1
params['tau']=tau
datn=[]
theon=[]
ncomms=[10,15,25,40,65,100,150,250,400,650,1000]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    datn.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
datn=np.array(datn)
ax[1].plot(ncomms,np.mean(datn,axis=1),c='C1')#/np.sqrt(2.0))

theon=[]
ncomms=[10,15,25,40,65,100,150,250,400,650,1000]
xn=[]
xstn=[]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['n']=ncomm

    xn.append(integral(t0,tf,dt,params))
    xstn.append(stationary_solution(params))
    theon.append(np.loadtxt('dat/resetting_theory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
theon=np.array(theon)
thnmean=np.dot(theon,xgridex)*dx
print(thnmean)

'''
ncomms=[40,65,100,150,250,400,650,1000]
theon=[]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['n']=ncomm

    xn.append(integral(t0,tf,dt,params))
    theon.append(np.loadtxt('dat/resetting_theory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
thnmean=np.append(thnmean,np.dot(theon,xgrid)*dx)
'''
print(xn)

ncomms=[10,15,25,40,65,100,150,250,400,650,1000]
#ax[1].plot(ncomms,thnmean)
#ax[1].plot(ncomms,xn)
ax[1].plot(ncomms,xstn,c='C2')
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[1].set_ylim(ymax=4,ymin=1)
ax[1].set_xlabel('Searcher number')
#ax[1].set_ylabel('Mean at stationary')


fig.tight_layout()
formatter='png'
name='testfig3paper'
#plt.savefig('figs/'+name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.savefig('figs/'+name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
    
    

