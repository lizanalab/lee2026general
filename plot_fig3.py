#preset factors for figure sizes
cm=1./2.54 #inch to cm
sizein={'inch':1,'cm':cm}
preset_width={'aps1c':3+3/8.,'aps1.5c':5+1/16.,'aps2c':6+6/8.,'screen':13} 
preset_fontsize={'aps1c':10,'aps1.5c':10,'aps2c':10,'screen':12} 

import matplotlib.pyplot as plt

display='aps1c'
unit='inch'
width=preset_width[display] * sizein[unit]
plt.rcParams['figure.dpi'] = 300
plt.rcParams.update({'font.size':preset_fontsize[display],'font.family':'Times New Roman','mathtext.fontset':'cm'})
fig,ax=plt.subplots(2,2,figsize=(width,width))

ax=ax.flatten()
ax[0].annotate('(a)',xy=(-0.2,1.05),xycoords='axes fraction')
ax[1].annotate('(b)',xy=(-0.2,1.05),xycoords='axes fraction')
ax[2].annotate('(c)',xy=(-0.2,1.05),xycoords='axes fraction')
ax[3].annotate('(d)',xy=(-0.2,1.05),xycoords='axes fraction')

####### Write plot code here
from SR_mean_theor import *
from OrnUhl import get_params

#fig a
ncomm=10
datt=[]
theot=[]
taus=np.arange(0.2,10,0.2)
logtaus=np.arange(-2,1.1,0.1)
rs=10**np.arange(-3,3,0.1)
xtau=[]
xsttau=[]
xst2tau=[]
params=get_params()
t0=0
tf=15
dt=0.01

print('plot r')
#for tau in taus[2:]:#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
#for logtau in np.arange(-2,1.1,0.1):#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
for r in rs:#sp.arange(-2,1.1,0.1):#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['tau']=1/r+1e-16#10**(logtau)
    params['r']=r#10**(logtau)
    #datt.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    #datt.append(np.loadtxt('dat/resetting_trajectory_poisson_logtau%s_g%d_D%s_k%s_last.txt'%(logtau,ncomm,params['D'],params['th'])))#,datset2)#np.vstack((tstamp2full,datset2full)))
    datt.append(np.loadtxt('dat/resetting_trajectory_poisson_r%.4f_g%d_D%s_k%s_last.txt'%(r,params['n'],params['D'],params['th'])))#,datset2)#np.vstack((tstamp2full,datset2full)))
    #theot.append(np.loadtxt('dat/resetting_theory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    #print(np.shape(theot[-1]))
    xtau.append(integral(t0,tf,dt,params))
    #xsttau.append(stationary_solution_v2(params))
    xsttau.append(stationary_solution_v2(params))
    xst2tau.append(stationary_solution_2ndmoment(params))
datt=np.array(datt)
xsttau=np.array(xsttau)
xst2tau=np.array(xst2tau)
#theot=np.array(theot)
dx=0.05
#xgrid=np.arange(-10,10+0.5*dx,dx)
xgridex=np.arange(-20,20+0.5*dx,dx)
#thmean=np.dot(theot,xgrid)*dx

#ax[1].plot(1/taus[2:],np.mean(datt,axis=1),label='Simulation',c='C1')#/np.sqrt(2.))
#ax[1].plot(10**(-logtaus),np.mean(datt,axis=1),label='Simulation',c='C1')#/np.sqrt(2.))
#ax[1].plot(1/taus,thmean,label='mean of theory')
#ax[1].plot(1/taus,xtau,label='mean field')
#ax[1].plot(10**(-logtaus),xsttau,label='Master eq.',c='C2')
ax[1].plot(rs,xsttau,label='Master eq.',c='C2')
#ax[3].plot(10**(-logtaus),xst2tau,label='Master eq.',c='C2')
#ax[3].plot(10**(-logtaus),(xst2tau-xsttau**2)/xsttau**2,label='Master eq.',c='C2')
ax[3].plot(rs,(xst2tau-xsttau**2)/xsttau**2,label='Master eq.',c='C2')
#ax[1].scatter(10**(-logtaus),np.mean(datt,axis=1),label='Simulation',c='C1',s=2)#/np.sqrt(2.))
ax[1].scatter(rs,np.mean(datt,axis=1),label='Simulation',c='C1',s=2)#/np.sqrt(2.))
#ax[3].scatter(10**(-logtaus),np.mean(datt**2,axis=1),label='Simulation',c='C1',s=2)#/np.sqrt(2.))
#ax[3].scatter(10**(-logtaus),(np.mean(datt**2,axis=1)-np.mean(datt,axis=1)**2)/np.mean(datt,axis=1)**2,label='Simulation',c='C1',s=2)#/np.sqrt(2.))
ax[3].scatter(rs,(np.mean(datt**2,axis=1)-np.mean(datt,axis=1)**2)/np.mean(datt,axis=1)**2,label='Simulation',c='C1',s=2)#/np.sqrt(2.))
#ax[1].plot(10**(-logtaus)[-10:-2],1.05*10**(-logtaus)[-10:-2],c='black',ls=':')
#ax[1].plot(10**(-logtaus)[:10],1.5*10**(-logtaus*0.5)[:10],c='black',ls=':')
#ax[3].plot(10**(-logtaus)[:10],1.8*10**(logtaus)[:10],c='black',ls=':')
ax[1].plot(rs[-10:-2],1.05*rs[-10:-2],c='black',ls=':')
ax[1].plot(rs[:10],1.5*(rs**-0.5)[:10],c='black',ls=':')
ax[3].plot(rs[:10],1.8*(rs**-1)[:10],c='black',ls=':')
ax[1].annotate(r'~$r$',xy=(0.1,0.1),xycoords='axes fraction')
ax[1].annotate(r'~$\sqrt{r}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[3].annotate(r'~$r^{-1}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[3].set_xlabel(r' $r$')
#ax[1].set_ylabel(r'Stationary position $\langle \zeta \rangle$')
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[3].set_xscale('log')
ax[3].set_yscale('log')
ylims=ax[1].get_ylim()
#ax[1].set_yticks([0.1,1,10])#,ticklabels=[0.1,1,10])
#ax[1].legend(frameon=False)

print('plot r with different n')
datt2=[]
xtau2=[]
xsttau2=[]
xst2tau2=[]
#for tau in taus[2:]:#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
rs=10**(np.arange(-3,3,0.1))
for r in rs:#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['tau']=1/r+1e-16
    params['r']=r
    #datt.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    #datt2.append('dat/resetting_theory_poisson_r%.3f_n%d_k%s_D%s_last.txt'%(tau,params['r'],params['n'],params['th'],params['D']))#np.vstack((tstamp2full,datset2full)))
    #theot.append(np.loadtxt('dat/resetting_theory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    #print(np.shape(theot[-1]))
    xtau2.append(integral(t0,tf,dt,params))
    #xsttau.append(stationary_solution_v2(params))
    xsttau2.append(stationary_solution_v2(params))
    xst2tau2.append(stationary_solution_2ndmoment(params))
#datt2=np.array(datt2)
xsttau2=np.array(xsttau2)
xst2tau2=np.array(xst2tau2)

ax[1].plot(rs,xsttau2,label='Master eq.',c='C2')
#ax[3].plot(10**(-logtaus),xst2tau,label='Master eq.',c='C2')
ax[3].plot(rs,(xst2tau2-xsttau2**2)/xsttau2**2,label='Master eq.',c='C2')
#ax[1].scatter(10**(-logtaus),np.mean(datt,axis=1),label='Simulation',c='C1',s=2)#/np.sqrt(2.))
#ax[3].scatter(10**(-logtaus),np.mean(datt**2,axis=1),label='Simulation',c='C1',s=2)#/np.sqrt(2.))


print('plot n')
tau=1
params['tau']=tau
datn=[]
theon=[]
ncomms=[4,7,10,15,25,40,65,100,150,250,400,650,1000]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    datn.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
datn=np.array(datn)
#ax[0].plot(ncomms,np.mean(datn,axis=1),c='C1')#/np.sqrt(2.0))

theon=[]
ncomms=[4,7,10,15,25,40,65,100,150,250,400,650,1000]
xn=[]
xstn=[]
xst2n=[]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['n']=ncomm

    xn.append(integral(t0,tf,dt,params))
    xstn.append(stationary_solution_v2(params))
    xst2n.append(stationary_solution_2ndmoment(params))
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
xstn=np.array(xstn)
xst2n=np.array(xst2n)
ncomms=np.array([4,7,10,15,25,40,65,100,150,250,400,650,1000])
#ax[0].plot(ncomms,thnmean)
#ax[0].plot(ncomms,xn)
ax[0].plot(ncomms,xstn,c='C2')
#ax[2].plot(ncomms,xst2n,c='C2')
ax[2].plot(ncomms,(xst2n-xstn**2)/xstn**2,c='C2')
ax[0].scatter(ncomms,np.mean(datn,axis=1),c='C1',s=2)#/np.sqrt(2.0))
#ax[2].scatter(ncomms,np.mean(datn**2,axis=1),c='C1',s=2)#/np.sqrt(2.0))
ax[2].scatter(ncomms,(np.mean(datn**2,axis=1)-np.mean(datn,axis=1)**2)/np.mean(datn,axis=1)**2,c='C1',s=2)#/np.sqrt(2.0))
ax[0].plot(ncomms[6:],np.sqrt(2*np.log(ncomms[6:]))-0.4,c='black',ls=':')
#ax[2].plot(ncomms[:4],np.sqrt(2*np.log(ncomms[:4]))/ncomms[:4]*4,c='black',ls='--')
ax[2].plot(ncomms[:3],6./ncomms[:3],c='black',ls=':')
ax[0].annotate(r'~$\sqrt{\text{ln}\ n}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[2].annotate(r'~$n^{-1}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[0].annotate(r'$\langle\zeta_s\rangle$',xy=(0.1,0.1),xycoords='axes fraction',color='C1')
ax[0].annotate(r'ME',xy=(0.1,0.1),xycoords='axes fraction',color='C2')
ax[0].set_xscale('log')
ax[2].set_xscale('log')
ax[2].set_yscale('log')
ax[0].set_ylim(ymin=1)
ax[2].set_ylim(ymin=0.1)
#ax[0].set_ylabel(r'$\langle \zeta \rangle_s$')
ax[0].set_ylabel(r'$\langle \zeta \rangle_s$')
#ax[2].set_ylabel(r'$\langle \zeta^2 \rangle_s$')
#ax[2].set_ylabel(r'$(\langle \zeta^2 \rangle_s-\langle\zeta\rangle_s^2)/\langle\zeta\rangle_s^2$')
ax[2].set_ylabel(r'$\sigma_\zeta^2/\langle\zeta\rangle_s^2$')
#ax[0].set_xlabel(r'Particle number $n$')
ax[2].set_xlabel(r'$n$')
'''
print('plot D')

theoD=[]
datD=[]
Ds=np.arange(0.1,4.1,0.1)
xD=[]
xstD=[]
ncomm=10
params['n']=ncomm
for D in Ds:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['D']=D
    xD.append(integral(t0,tf,dt,params))
    #xstD.append(stationary_solution_v2(params))
    xstD.append(stationary_solution_2ndmoment(params))
    datD.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_D%s_last.txt'%(tau,ncomm,D)))
theoD=np.array(theon)
thDmean=np.dot(theoD,xgridex)*dx
datD=np.array(datD)
#ax[3].plot(Ds,np.mean(datD,axis=1),c='C1')#/np.sqrt(2.0))
ax[3].plot(Ds,np.mean(datD**2,axis=1),c='C1')#/np.sqrt(2.0))
ax[3].plot(Ds,xstD,c='C2')
ax[3].plot(Ds[2:20],np.sqrt(Ds[2:20])*0.9,c='black',ls=':')
ax[3].annotate(r'~$\sqrt{D}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[3].set_xscale('log')
ax[3].set_yscale('log')
#ax[3].set_ylim(ymax=3.5,ymin=0.07)
ax[3].set_ylim(ylims)
#ax[3].set_xlabel(r'Diffusion coefficient $D$')
ax[3].set_xlabel(r'$D$')
#ax[3].set_yticks([1])

print('plot k')

theok=[]
datk=[]
ks=np.arange(0.1,4.1,0.1)
xk=[]
xstk=[]
ncomm=10
D=2
params['D']=D
params['n']=ncomm
for k in ks:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['th']=k
    xk.append(integral(t0,tf,dt,params))
    #xstk.append(stationary_solution_v2(params))
    xstk.append(stationary_solution_2ndmoment(params))
    datk.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_D%s_k%s_last.txt'%(tau,ncomm,D,k)))
theok=np.array(theon)
thkmean=np.dot(theok,xgridex)*dx
datk=np.array(datk)
#ax[2].plot(ks,np.mean(datk,axis=1),c='C1')#/np.sqrt(2.0))
ax[2].plot(ks,np.mean(datk**2,axis=1),c='C1')#/np.sqrt(2.0))
ax[2].plot(ks,xstk,c='C2')
ax[2].plot(ks[:4],ks[:4]**-1*3.9,c='black',ls=':')
ax[2].plot(ks[-30:],ks[-30:]**-1.5*3.2,c='black',ls=':')
ax[2].annotate(r'~$k^{-1}$',xy=(0.1,0.1),xycoords='axes fraction')
ax[2].annotate(r'~$k^{-\frac{3}{2}}$',xy=(0.1,0.1),xycoords='axes fraction')
#ax[2].plot(ks,np.sqrt(ks),c='black',ls=':')
ax[2].set_xscale('log')
ax[2].set_yscale('log')
ax[2].set_ylim(ylims)
#ax[2].set_ylim(ymax=4,ymin=1)
#ax[2].set_xlabel(r'Potential strength $k$')
ax[2].set_xlabel(r'$k$')
ax[2].set_ylabel(r'$\langle \zeta^2 \rangle_s$')
#ax[2].set_yticks([1,2])
'''
fig.tight_layout()

name='figs/fig3_v22'
formatter='svg'
#plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)

plt.show()
