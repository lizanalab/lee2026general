import numpy as np

import matplotlib.pyplot as plt

cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 

width=preset_width['screen']
fontsize=preset_fontsize['screen']
plt.rcParams.update({'font.size':fontsize})

nc=6
fig,ax=plt.subplots(2,3,figsize=(width,width/3*2))
ax=ax.flatten()

from SR_OUprocess_poisson import *
#parameter setting
mu=0.0
r=1.0#0.0010
s=2
N0=1000
ncomm=10
tcycle=1 #np.log(ncomm+1)/r
deltat=0.01#/(r*N0)#0.01
ncycle=10
tend=tcycle*ncycle
x0=10.0 #initial
xt=5.0 #target

params={}
params['r']=r
params['s']=s
params['mu']=mu
params['N0']=N0
params['tau']=tcycle
params['xt']=xt #target
params['ncomm']=ncomm

Resettype='Poisson'
#Resettype='Constant'


descriminator=f'n{ncomm}_tau{tcycle}_{Resettype}'
#time step loop
#print(tend,tcycle)
nens=1000

READ=False
if not READ:
    datset=[]
    datset2=[]
    tstampset=[]
    tstampset2=[]
    from tqdm import tqdm
    for i in tqdm(range(nens)):
        xs, tstamps,treset = stochastic_selecting_trajectory(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting=Resettype)
        datset.append(np.mean(xs,axis=0))
        tstampset.append(tstamps)
        xs2, tstamps2, treset2 = stochastic_resetting_trajectory(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting=Resettype)
        datset2.append(xs2)
        tstampset2.append(tstamps2)
        if i==0: 
            for j in range(ncomm):
                #ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)
                if j==0:
                    ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2,label=r'$x$')
                else:
                    ax[0].plot(tstamps,xs[j],c='grey',alpha=0.2)
            ax[0].plot(tstamps,np.mean(xs,axis=0),c='C0',label=r'$\bar{x}$')
            ax[0].plot(tstamps2,xs2,c='C1',label=r'$\zeta$')
    ax[0].hlines(xt,tstamps[0],tstamps[-1],linestyles='--',colors='black',zorder=20,label='Target')
    ax[0].set_xlabel('time')
    ax[0].set_ylabel('position')
    ax[0].annotate('(a)',xy=(-0.1,1.05),xycoords='axes fraction')
    
    tstampfull=stamp_merge(tstampset)
    datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
    datset2full,tstamp2full=data_on_merged_stamp(datset2,tstampset2)
    
    np.savetxt(f'datsetfull_'+descriminator+'.txt',datsetfull)
    np.savetxt(f'datset2full_'+descriminator+'.txt',datset2full)
    np.savetxt(f'tstampfull_'+descriminator+'.txt',tstampfull)
    np.savetxt(f'tstamp2full_'+descriminator+'.txt',tstamp2full)
    

tstampfull=np.loadtxt('tstampfull_'+descriminator+'.txt')
tstamp2full=np.loadtxt('tstamp2full_'+descriminator+'.txt')
datsetfull=np.loadtxt('datsetfull_'+descriminator+'.txt')
datset2full=np.loadtxt('datset2full_'+descriminator+'.txt')
mean=np.mean(datsetfull,axis=0)
mean2=np.mean(datset2full,axis=0)


#ax[1].xscale('log')
ax[1].set_xlabel('time')
ax[1].set_ylabel('position')
ax[1].plot(tstampfull,mean,label=r'$\bar{x}$')
ax[1].plot(tstamp2full,mean2,label=r'$\zeta$')
ax[1].hlines(xt,tstampfull[0],tstampfull[-1],linestyles='--',colors='black',zorder=20,label=r'$x_{tgt}$')
zetar=stationary_resetting(params,1)
zetar2=stationary_resetting(params,-1)
#ax[1].hlines(zetar,tstampfull[0],tstampfull[-1],linestyles='--',colors='green',zorder=20,label='Bound')
#ax[1].hlines(zetar2,tstampfull[0],tstampfull[-1],linestyles='--',colors='green',zorder=20,label='Bound')
ax[1].legend()
ax[1].annotate('(b)',xy=(-0.10,1.05),xycoords='axes fraction')

#Histogram in last time
nspace=100
xmin=-10
xmax=10
space=(xmax-xmin)/nspace
#probability 'density'
P1,D1,_=ax[2].hist(datsetfull[:,-1],density=True,alpha=0.3,bins=np.linspace(xmin,xmax,nspace))
P2,D2,_=ax[2].hist(datset2full[:,-1],density=True,alpha=0.3,bins=np.linspace(xmin,xmax,nspace))
#ax[2].vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
#ax[2].vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
#ax[2].vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
ax[2].annotate('(c)',xy=(-0.10,1.05),xycoords='axes fraction')

ax[2].set_xlabel('position')
ax[2].set_ylabel('Probability density')

#plt.show()
### FT

# extend to zero

#fig,ax=plt.subplots(1,3,figsize=(width,width/3))

def fftdata_preprocess(x,y):
    ## x : x-axis, may include negative
    ## y : function data
    ## return : newly ordered data that part for egative x is appended to next of data

    negrange=np.argwhere(x<0)[:,0]
    posrange=np.argwhere(x>=0)[:,0]
    yreturn=np.append(y[posrange],y[negrange])

    return yreturn

def ifftdata_postprocess(x,y):
    ## x : x-axis, may include negative
    ## y : function data
    ## return : newly ordered data that part for egative x is appended to next of data

    negrange=np.argwhere(x<0)[:,0]
    posrange=np.argwhere(x>=0)[:,0]
    yreturn=np.append(y[-negrange[::-1]],y[:-len(negrange)])

    return yreturn

dx1=D1[1]-D1[0]
dx2=D2[1]-D2[0]
P1_preproc=fftdata_preprocess(D1[:-1],P1*dx1) ## Sampling of 'Probability density'
P2_preproc=fftdata_preprocess(D2[:-1],P2*dx2)

FT1=np.fft.fft(P1_preproc)
FT2=np.fft.fft(P2_preproc)
K1=np.fft.fftfreq(len(FT1),d=dx1)
K2=np.fft.fftfreq(len(FT2),d=dx2)

K1scale=np.fft.fftshift(K1)*2*np.pi/dx1
K2scale=np.fft.fftshift(K2)*2*np.pi/dx2
FT1scale=np.fft.fftshift(FT1)
FT2scale=np.fft.fftshift(FT2)

'''
customk1=np.linspace(-np.pi/dx1*2*np.pi,np.pi/dx1*2*np.pi,len(FT1))
customk2=np.linspace(-np.pi/dx2*2*np.pi,np.pi/dx2*2*np.pi,len(FT2))
K1scale=np.fft.fftshift(K1)*2*np.pi**2
K2scale=np.fft.fftshift(K2)*2*np.pi**2
FT1scale=np.fft.fftshift(FT1)/np.sqrt(2*np.pi)*0.5
FT2scale=np.fft.fftshift(FT2)/np.sqrt(2*np.pi)*0.5
FT1scaleshift=FT1scale*np.exp(1j*D1[0]*K1scale)
FT2scaleshift=FT2scale*np.exp(1j*D2[0]*K2scale)
'''
#from scipy import stats as st
#FT1=np.fft.fft(st.norm.pdf(D1)
ax[3].plot(K1scale,np.abs(FT1scale),label=r'$\bar{x}$')
ax[3].plot(K2scale,np.abs(FT2scale),label=r'$\zeta$')
ax[4].plot(K1scale,FT1scale.real,label=r'$\bar{x}$')
ax[4].plot(K2scale,FT2scale.real,label=r'$\bar{x}$')
ax[5].plot(K1scale,FT1scale.imag,label=r'$\bar{x}$')
ax[5].plot(K2scale,FT2scale.imag,label=r'$\bar{x}$')

from Fokker_Planck_Fourier_transform_equation import *
from ddeint_pantograph import ddeint, qgeomspace, ddeint_zvode
from pddeint import *
alpha=np.exp(-r*tcycle)
kmax=2*np.pi/dx1#30
Kscalepos=np.linspace(0,kmax,nspace)
dk=Kscalepos[1]-Kscalepos[0]

qgg=qgeomspace(0,15,alpha,subinterval=30,eps=1e-7)
#qgg=qgeomspace(0,np.max(K1)*2*np.pi**2,alpha,subinterval=10,eps=1e-7)
#yypos=np.array(ddeint_zvode(model,value_before_zero,qgg,fargs=[params]))
yypos2=solve_ivp_pantograph(model2, [0,kmax], [1.+0j], alpha, method=PCRK4, subinterval=100,args=(params,),eps=1e-7)
print(yypos2.sol)
#yyneg=np.conj(yypos)
yyneg2=np.conj(yypos2.y[0])
yyposint=yypos2.sol(Kscalepos)[0]
yynegint=np.conj(yyposint)
print('bar')
#qggfull=np.append(-qgg[::-1],qgg)
#qggfull=np.append(-yypos2.t[::-1],yypos2.t)
#yyfull=np.append(yyneg2[::-1],yypos2.y[0])
qggfull=np.append(-Kscalepos[::-1][:-1],Kscalepos)#yypos2.t)
yyfull=np.append(yynegint[::-1][:-1],yyposint)#2.y[0])
ax[3].plot(qggfull,np.abs(yyfull),label='Theory')
ax[4].plot(qggfull,yyfull.real)
ax[5].plot(qggfull,yyfull.imag)
#ax[3].set_ylim(ymin=max(-1,min(np.abs(yyfull))),ymax=1)
#ax[4].set_ylim(ymin=-1,ymax=1)
#ax[5].set_ylim(ymin=-1,ymax=1)
#ax[4].plot(yypos2.t,yypos2.y[0].real)


ax[3].annotate('(a)',xy=(-0.10,1.05),xycoords='axes fraction')
ax[3].set_xlabel('k')
ax[3].set_ylabel('|P(k)|')
ax[3].legend()
ax[4].annotate('(b)',xy=(-0.10,1.05),xycoords='axes fraction')
ax[4].set_xlabel('k')
ax[4].set_ylabel('Re(P(k))')
ax[5].annotate('(c)',xy=(-0.10,1.05),xycoords='axes fraction')
ax[5].set_xlabel('k')
ax[5].set_ylabel('Im(P(k))')



#fig.tight_layout()

#formatter='png'
#plt.savefig('OU_dynamics_10to5_FT.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
#plt.show()


#inverse
IFT1=np.fft.ifft(FT1)
IFT2=np.fft.ifft(FT2)
IFT1shift=ifftdata_postprocess(D1[:-1],IFT1)
IFT2shift=ifftdata_postprocess(D2[:-1],IFT2)

FTTinvscale=np.fft.ifftshift(yyfull*dk)
IFTT=np.fft.ifft(FTTinvscale)

IFTT=np.fft.fftshift(IFTT)

nsig=len(IFTT)
Xscale=np.arange(-nspace,nspace)[:-1]*2*np.pi/nsig/dk
dx=Xscale[1]-Xscale[0]

#fig,ax=plt.subplots(1,3,figsize=(width,width/3))

#ax[2].plot(D1[:-1],IFT1shift/dx1)
#ax[2].plot(D2[:-1],IFT2shift/dx2)

ax[2].plot(Xscale,IFTT*nspace*dk/np.pi)
ax[2].set_xlim(xmin=-4,xmax=6)

fig.tight_layout()

formatter='png'
#plt.savefig(f'OU_dynamics_10to5_FT_'+descriminator+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
