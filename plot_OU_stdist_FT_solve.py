import numpy as np
from SR_OUprocess_poisson import *
from Fokker_Planck_Fourier_transform_equation import *
from ddeint_pantograph import ddeint, qgeomspace, ddeint_zvode
from pddeint import *

def fftdata_preprocess(x,y):
    ## x : x-axis, may include negative. if all range is positive, shift the first 
    ## y : function data
    ## return : newly ordered data that part for egative x is appended to next of data
    
    negrange=np.argwhere(x<0)[:,0]
    posrange=np.argwhere(x>=0)[:,0]
    yreturn=np.append(y[posrange],y[negrange])
    shift=0
    if x[posrange][0]>0:
        shift=x[posrange][0]

    return yreturn, shift
    
def ifftdata_postprocess(x,y):
    ## x : x-axis, may include negative
    ## y : function data
    ## return : newly ordered data that part for egative x is appended to next of data
    
    negrange=np.argwhere(x<0)[:,0]
    posrange=np.argwhere(x>=0)[:,0]
    yreturn=np.append(y[-negrange[::-1]],y[:-len(negrange)])
    
    return yreturn


def set_params():

    #parameter setting
    mu=0.0
    r=1.0#0.0010
    s=2
    N0=1000
    ncomm=30
    tcycle=1 #np.log(ncomm+1)/r
    deltat=0.01#/(r*N0)#0.01
    ncycle=10
    xt=5.0 #target
    
    params={}
    params['r']=r
    params['s']=s
    params['mu']=mu
    params['N0']=N0
    #params['tau']=tcycle
    params['xt']=xt #target
    #params['ncomm']=ncomm

    return params

def Getdata(ncomm,tcycle,Resettype,params,READ=False):
    #give dataset of descriminator, tstamps, datsets, FTs
    #parameter setting
    mu=params['mu']
    r=params['r']
    s=params['s']
    N0=params['N0']
    #ncomm=30
    #tcycle=1 #np.log(ncomm+1)/r
    deltat=0.01#/(r*N0)#0.01
    ncycle=10
    xt=params['xt'] #target
    
    params['tau']=tcycle
    params['ncomm']=ncomm
   
    x0=10
    tend=tcycle*ncycle
   
    descriminator=f'n{ncomm}_tau{tcycle}_{Resettype}'
    #time step loop
    #print(tend,tcycle)
    nens=1000
    nspace=30#nens//10
    
    #READ=False
    import os.path
    if (READ) and (os.path.isfile('tstampfull_'+descriminator+'.txt')):
        tstampfull=np.loadtxt('tstampfull_'+descriminator+'.txt')
        tstamp2full=np.loadtxt('tstamp2full_'+descriminator+'.txt')
        datsetfull=np.loadtxt('datsetfull_'+descriminator+'.txt')
        datset2full=np.loadtxt('datset2full_'+descriminator+'.txt')
    else: 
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
        
        tstampfull=stamp_merge(tstampset)
        datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
        datset2full,tstamp2full=data_on_merged_stamp(datset2,tstampset2)
        
        np.savetxt(f'datsetfull_'+descriminator+'.txt',datsetfull)
        np.savetxt(f'datset2full_'+descriminator+'.txt',datset2full)
        np.savetxt(f'tstampfull_'+descriminator+'.txt',tstampfull)
        np.savetxt(f'tstamp2full_'+descriminator+'.txt',tstamp2full)
        
    
    P1,D1=np.histogram(datsetfull[:,-1],bins=nspace,density=True)#np.linspace(xmin,xmax,nspace))
    P2,D2=np.histogram(datset2full[:,-1],bins=nspace,density=True)#np.linspace(xmin,xmax,nspace))
    mean=np.mean(datsetfull,axis=0)
    mean2=np.mean(datset2full,axis=0)
    
    dx1=D1[1]-D1[0]
    dx2=D2[1]-D2[0]
    P1_preproc,shift1=fftdata_preprocess(D1[:-1],P1*dx1) ## Sampling of 'Probability density'
    P2_preproc,shift1=fftdata_preprocess(D2[:-1],P2*dx2)
    
    FT1=np.fft.fft(P1_preproc)
    FT2=np.fft.fft(P2_preproc)
    K1=np.fft.fftfreq(len(FT1),d=dx1)*2*np.pi
    print('dktest',K1[1]-K1[0],2*np.pi/len(FT1)/dx1)
    K2=np.fft.fftfreq(len(FT2),d=dx2)*2*np.pi
    
    K1scale=np.fft.fftshift(K1)
    K2scale=np.fft.fftshift(K2)
    FT1scale=np.fft.fftshift(FT1)
    FT2scale=np.fft.fftshift(FT2)

    print('norm test sim', np.sum(P1*dx1))
    
   
    data=dict()
    data['desc']=descriminator
    
    data['x']=datsetfull
    data['tx']=tstampfull
    data['Px']=P1
    data['xbin']=D1
    data['dx']=dx1
    data['Pxk']=FT1scale
    data['kx']=K1scale
    
    data['z']=datset2full
    data['tz']=tstamp2full
    data['Pz']=P2
    data['zbin']=D2
    data['dz']=dx2
    data['Pzk']=FT2scale
    data['kz']=K2scale


    return data
   
def Gettheory(ncomm,tcycle,kmax,params,nspace):
    
    #parameter setting
    mu=params['mu']
    r=params['r']
    s=params['s']
    N0=params['N0']
    #ncomm=30
    #tcycle=1 #np.log(ncomm+1)/r
    deltat=0.01#/(r*N0)#0.01
    ncycle=10
    xt=params['xt'] #target
    
    params['tau']=tcycle
    params['ncomm']=ncomm
   
    x0=10
    tend=tcycle*ncycle
    #descriminator=f'n{ncomm}_tau{tcycle}_{Resettype}'

    alpha=np.exp(-r*tcycle)
    #kmax=np.pi/dx2#30
    dk=kmax*2/nspace
    Kscalepos=np.arange(0,kmax,dk)
    
    yysol=solve_ivp_pantograph(model2, [0,kmax], [1.+0j], alpha, method=PCRK4, subinterval=100,args=(params,),eps=1e-7)
    yyneg=np.conj(yysol.y[0])
    yyposint=yysol.sol(Kscalepos)[0]
    yynegint=np.conj(yyposint)
    Kfull=np.append(-Kscalepos[::-1][:-1],Kscalepos)#yypos2.t)
    yyfull=np.append(yynegint[::-1][:-1],yyposint)#2.y[0])
    FTTinvscale=np.fft.ifftshift(yyfull*dk) #inverse scale
    IFTT=np.fft.ifft(FTTinvscale)
    
    nsig=len(IFTT)
    IFTT=np.fft.fftshift(IFTT*nsig/2/np.pi)
    
    dx=2*np.pi/nsig/dk
    Xscale=np.arange(nsig)*dx

    Xscale=Xscale-0.5*Xscale[-1]
    
    #Normalizatino test
    print('Normalization test',np.sum(IFTT*dx))

    data=dict()
    #data['desc']=descriminator
    data['Pksol']=yysol
    data['Pk']=yyfull
    data['k']=Kfull
    data['dk']=dk
    data['PkIFT']=IFTT
    data['xIFT']=Xscale

    return data
'''
def plotdata():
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
    
    #Histogram in last time
    nspace=100
    xmin=-10
    xmax=10
    space=(xmax-xmin)/nspace
    #probability 'density'
    P1,D1,_=ax[2].hist(datsetfull[:,-2],density=True,alpha=0.3,bins=np.linspace(xmin,xmax,nspace))
    P2,D2,_=ax[2].hist(datset2full[:,-2],density=True,alpha=0.3,bins=np.linspace(xmin,xmax,nspace))
    #ax[2].vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
    #ax[2].vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
    #ax[2].vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
    
    ax[2].set_xlabel('position')
    ax[2].set_ylabel('Probability density')
    #from scipy import stats as st
    #FT1=np.fft.fft(st.norm.pdf(D1)
    ax[3].plot(K1scale,np.abs(FT1scale),label=r'$\bar{x}$')
    ax[3].plot(K2scale,np.abs(FT2scale),label=r'$\zeta$')
    ax[4].plot(K1scale,FT1scale.real,label=r'$\bar{x}$')
    ax[4].plot(K2scale,FT2scale.real,label=r'$\bar{x}$')
    ax[5].plot(K1scale,FT1scale.imag,label=r'$\bar{x}$')
    ax[5].plot(K2scale,FT2scale.imag,label=r'$\bar{x}$')
    
    ax[3].plot(qggfull,np.abs(yyfull),label='Theory')
    ax[4].plot(qggfull,yyfull.real)
    ax[5].plot(qggfull,yyfull.imag)
    
    fig.tight_layout()
    
    formatter='png'
    plt.savefig(f'OU_dynamics_10to5_FT_'+descriminator+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
    plt.show()
'''

import matplotlib.pyplot as plt
    
cm=1./2.54 #inch to cm
preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 
    
width=preset_width['screen']
fontsize=preset_fontsize['screen']
plt.rcParams.update({'font.size':fontsize})
   
row=3
col=4
fig,ax=plt.subplots(row,col,figsize=(width,width/col*row))
#ax=ax.flatten()

def plot_distribution_sim(fig,ax,data):
   
    if ax is None or fig is None:
        import matplotlib.pyplot as plt
    
        cm=1./2.54 #inch to cm
        preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
        preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 
    
        width=preset_width['screen']
        fontsize=preset_fontsize['screen']
        plt.rcParams.update({'font.size':fontsize})
    
        fig,ax=plt.subplots(1,4,figsize=(width,width/4*1))
        ax=ax.flatten()
    
    ax[0].plot(data['xbin'][:-1],data['Px'])
    ax[0].plot(data['zbin'][:-1],data['Pz'])
    #ax[0].plot(data['xIFT'],data['PkIFT'])
    ax[1].plot(data['kx'],np.abs(data['Pxk']))
    ax[1].plot(data['kz'],np.abs(data['Pzk']))
    #ax[1].plot(data['k'],np.abs(data['Pk']))
    ax[2].plot(data['kx'],data['Pxk'].real)
    ax[2].plot(data['kz'],data['Pzk'].real)
    #ax[2].plot(data['k'],data['Pk'].real)
    ax[3].plot(data['kx'],data['Pxk'].imag)
    ax[3].plot(data['kz'],data['Pzk'].imag)
    #ax[3].plot(data['k'],data['Pk'].imag)
    
    ax[0].annotate(data['desc'],xy=(-0.1,1.05),xycoords='axes fraction')
    ax[1].set_xlabel('x')
    ax[1].set_ylabel('P(x)')
    ax[1].set_xlabel('k')
    ax[1].set_ylabel('|P(k)|')
    ax[2].set_xlabel('k')
    ax[2].set_ylabel('Re(P(k))')
    ax[3].set_xlabel('k')
    ax[3].set_ylabel('Im(P(k))')
    fig.tight_layout()
    return fig,ax

def plot_distribution_theo(fig,ax,data):
   
    if ax is None or fig is None:
        import matplotlib.pyplot as plt
    
        cm=1./2.54 #inch to cm
        preset_width={'paper_dc':3+3/8.,'paper_sc':6+6/8.,'screen':13} 
        preset_fontsize={'paper_dc':8,'paper_sc':8,'screen':12} 
    
        width=preset_width['screen']
        fontsize=preset_fontsize['screen']
        plt.rcParams.update({'font.size':fontsize})
    
        fig,ax=plt.subplots(1,4,figsize=(width,width/4*1))
        ax=ax.flatten()
    
    #ax[0].plot(data['xbin'][:-1],data['Px'])
    #ax[0].plot(data['zbin'][:-1],data['Pz'])
    ax[0].plot(data['xIFT'],data['PkIFT'])
    #ax[1].plot(data['kx'],np.abs(data['Pxk']))
    #ax[1].plot(data['kz'],np.abs(data['Pzk']))
    ax[1].plot(data['k'],np.abs(data['Pk']))
    #ax[2].plot(data['kx'],data['Pxk'].real)
    #ax[2].plot(data['kz'],data['Pzk'].real)
    ax[2].plot(data['k'],data['Pk'].real)
    #ax[3].plot(data['kx'],data['Pxk'].imag)
    #ax[3].plot(data['kz'],data['Pzk'].imag)
    ax[3].plot(data['k'],data['Pk'].imag)
    
    #ax[0].annotate(data['desc'],xy=(-0.1,1.05),xycoords='axes fraction')
    ax[0].legend()
    ax[1].set_xlabel('x')
    ax[1].set_ylabel('P(x)')
    ax[1].set_xlabel('k')
    ax[1].set_ylabel('|P(k)|')
    ax[2].set_xlabel('k')
    ax[2].set_ylabel('Re(P(k))')
    ax[3].set_xlabel('k')
    ax[3].set_ylabel('Im(P(k))')
    fig.tight_layout()
    return fig,ax

#Type='Constant'
Type='Poisson'

params=set_params()
'''
data1=Getdata(10,1,Type,params,READ=True)
theor1=Gettheory(10,1,2*np.pi/data1['dz'],params,100)
fig,ax[0]=plot_distribution_sim(fig,ax[0],data1)
fig,ax[0]=plot_distribution_theo(fig,ax[0],theor1)
data2=Getdata(50,1,Type,params,READ=True)
theor2=Gettheory(50,1,2*np.pi/data2['dz']*2,params,100)
fig,ax[1]=plot_distribution_sim(fig,ax[1],data2)
fig,ax[1]=plot_distribution_theo(fig,ax[1],theor2)
data3=Getdata(100,1,Type,params,READ=True)
theor3=Gettheory(100,1,2*np.pi/data3['dz']*2,params,100)
fig,ax[2]=plot_distribution_sim(fig,ax[2],data3)
fig,ax[2]=plot_distribution_theo(fig,ax[2],theor3)


plt.show()


plt.plot(data1['zbin'][:-1],np.abs(data1['Pz']),label=r'$\zeta,n=10$')
plt.plot(data2['zbin'][:-1],np.abs(data2['Pz']),label=r'$\zeta,n=50$')
plt.plot(data3['zbin'][:-1],np.abs(data3['Pz']),label=r'$\zeta,n=100$')

plt.plot(theor1['xIFT'],np.abs(theor1['PkIFT']),label=r'Th,$n=10$',ls='--',c='C0')
plt.plot(theor2['xIFT'],np.abs(theor2['PkIFT']),label=r'Th,$n=50$',ls='--',c='C1')
plt.plot(theor3['xIFT'],np.abs(theor3['PkIFT']),label=r'Th,$n=100$',ls='--',c='C2')

plt.legend()

plt.ylim(ymin=0,ymax=1)
plt.savefig(Type+'tau%d'%params['tau']+'.png',bbox_inches='tight')
#plt.savefig(Type+'n%d'%params['tau']+'.png',bbox_inches='tight')
plt.show()
'''

print("fixedn")
n=10
data1=Getdata(n,1,Type,params,READ=True)
theor1=Gettheory(n,1,2*np.pi/data1['dz'],params,100)
fig,ax[0]=plot_distribution_sim(fig,ax[0],data1)
fig,ax[0]=plot_distribution_theo(fig,ax[0],theor1)
data2=Getdata(n,2,Type,params,READ=True)
theor2=Gettheory(n,2,2*np.pi/data2['dz'],params,100)
fig,ax[1]=plot_distribution_sim(fig,ax[1],data2)
fig,ax[1]=plot_distribution_theo(fig,ax[1],theor2)
data3=Getdata(n,4,Type,params,READ=True)
theor3=Gettheory(n,4,2*np.pi/data3['dz'],params,100)
fig,ax[2]=plot_distribution_sim(fig,ax[2],data3)
fig,ax[2]=plot_distribution_theo(fig,ax[2],theor3)


plt.show()


plt.plot(data1['zbin'][:-1],np.abs(data1['Pz']),label=r'$\zeta,\tau=1$')
plt.plot(data2['zbin'][:-1],np.abs(data2['Pz']),label=r'$\zeta,\tau=2$')
plt.plot(data3['zbin'][:-1],np.abs(data3['Pz']),label=r'$\zeta,\tau=4$')

plt.plot(theor1['xIFT'],np.abs(theor1['PkIFT']),label=r'Th,$\tau=1$',ls='--',c='C0')
plt.plot(theor2['xIFT'],np.abs(theor2['PkIFT']),label=r'Th,$\tau=2$',ls='--',c='C1')
plt.plot(theor3['xIFT'],np.abs(theor3['PkIFT']),label=r'Th,$\tau=4$',ls='--',c='C2')

plt.legend()

plt.ylim(ymin=0,ymax=1)
#plt.savefig(Type+'tau%d'%params['tau']+'.png',bbox_inches='tight')
plt.savefig(Type+'n%d'%n+'.png',bbox_inches='tight')
plt.show()
