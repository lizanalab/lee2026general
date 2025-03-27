import numpy as np
from analytic_results import sig2c_th_v2 as func_var
import scipy.stats as st

from OrnUhl import (OU_drift, OU_diffusion, OU_diffusion_mean)
from SDEsolve import step_Euler_Maruyama

from ResettingDynamics import *
from ResettingPoint import *
#(stochastic_trajectory_effective_resetting,
#                                stochastic_trajectory_group_resetting,
#                                stamp_merge, data_on_merged_stamp)
                                




def stationary_resetting(params,sign):
    const=np.sqrt(np.log(params['n']))
    numer=params['x0']*(1-np.exp(-params['th']*params['tau']))+sign*const*np.sqrt(params['D']/params['th']*(1-np.exp(-2*params['th']*params['tau'])))
    dinom=1-np.exp(-params['th']*params['tau'])
    return numer/dinom


def testrun():
    import matplotlib.pyplot as plt
   
    #parameter setting
    mu=0.0
    r=1.0#0.0010
    s=2
    N0=1000
    ncomm=10
    tcycle=1#np.log(ncomm+1)/r

    deltat=0.01#/(r*N0)#0.01
    ncycle=15
    tend=tcycle*ncycle
    x0=10.0 #initial
    xt=1.0 #target
    
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu #origin 
    params['tau']=tcycle
    params['xt']=xt #target
    params['n']=ncomm
    
    #time step loop
    nens=1000
    datset=[]
    datset2=[]
    tstampset=[]
    tstampset2=[]
    from tqdm import tqdm
    for i in tqdm(range(nens)):
        xs, tstamps, tresets = stochastic_trajectory_effective_resetting(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
        datset.append(np.mean(xs,axis=0))
        #print(tresets)
        tstampset.append(tstamps)
        xs2, tstamps2, tresets2 = stochastic_trajectory_group_resetting(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
        datset2.append(xs2)
        tstampset2.append(tstamps2)
        '''
        plt.plot(tstamps,datset[0])
        plt.scatter(tresets,datset[0][np.searchsorted(tstamps,tresets)])
        for j in range(ncomm):
            plt.plot(tstamps,xs[j],c='grey',alpha=0.2)
        plt.plot(tstamps2,datset2[0]) 
        plt.scatter(tresets2,np.array(datset2[0])[np.searchsorted(tstamps2,tresets2)])
        '''
    #plt.show()
    #exit()
    #datset=np.array(datset)
    #datset2=np.array(datset2)
    tstampfull=stamp_merge(tstampset)

    datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
    datset2full,tstamp2full=data_on_merged_stamp(datset2,tstampset2)
    
    mean=np.mean(datsetfull,axis=0)
    mean2=np.mean(datset2full,axis=0)
    #plt.xscale('log')
    plt.xlabel('time')
    plt.ylabel('frequency')
    plt.plot(tstampfull,mean,label='selection')
    plt.plot(tstamp2full,mean2,label='resetting')
    plt.legend()
    plt.hlines(xt,tstampfull[0],tstampfull[-1],linestyles='--',colors='black',zorder=20,label='Target')
    zetar=stationary_resetting(params,1)
    zetar2=stationary_resetting(params,-1)
    plt.hlines(zetar,tstampfull[0],tstampfull[-1],linestyles='--',colors='green',zorder=20,label='Bound,upper')
    plt.hlines(zetar2,tstampfull[0],tstampfull[-1],linestyles='--',colors='green',zorder=20,label='Bound,lower')
    plt.legend()
    #plt.savefig('reset_OUsample_poisson_ens10to1.png',dpi=300,bbox_inches='tight')
    plt.show()
   
    #Histogram in last time
    P,_,_=plt.hist(datsetfull[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    _,_,_=plt.hist(datset2full[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    plt.vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
    plt.vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
    plt.vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
    #plt.savefig('reset_OUsamp_poisson_ens10to1_dist.png',dpi=300,bbox_inches='tight')
    plt.show()
    #print(tdiff)
    #plt.plot(np.arange(len(tstamps)-1),tdiff)
    #plt.show()

def generate_data():
   
    #parameter setting
    mu=0.0
    r=1.0#0.0010
    s=2
    N0=1000
    ncomm=10
    tau=1

    deltat=0.01#/(r*N0)#0.01
    ncycle=15
    x0=0
    xt=100 # Just go maximum
    tend=30
    
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu
    params['tau']=tau
    params['xt']=xt #target
    params['n']=ncomm
    
    #time step loop
    nens=1000
    datset=[]
    datset2=[]
    tstampset=[]
    tstampset2=[]
    from tqdm import tqdm
    #for ncomm in tqdm([2,3]):#4,7,10,15,25,40,65,100,150,250,400,650,1000],desc='n'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    #for D in tqdm(np.arange(0.1,4.1,0.1),desc='D'):
    #for k in tqdm(np.arange(0.1,4.1,0.1),desc='k'):
    for logtau in tqdm(np.arange(-2,2.1,0.1),desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
        #params['n']=ncomm
        #params['th']=r
        #params['D']=D
        #params['th']=k
        params['tau']=10**logtau
        datset2=[]
        for i in tqdm(range(nens),desc='ensemble',leave=False):
            #xs, tstamps, tresets = stochastic_selecting_trajectory(x0,tend,deltat,xt,tcycle,params,
            #                OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
            #datset.append(np.mean(xs,axis=0))
            #print(tresets)
            #tstampset.append(tstamps)
            xs2, tstamps2, tresets2 = stochastic_trajectory_effective_resetting(x0,tend,deltat,xt,10**(-logtau),params,
                        OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama,resetting='Poisson')
            #xs2, tstamps2, treset2 = stochastic_trajectory_effective_resetting_v2(x0,0,tend,deltat,rate,params,
            #       drift,diffusion,resetting,method=step_Euler_Maruyama,resetting_process='Poisson')
            datset2.append(xs2[-1])
            #tstampset2.append(tstamps2)
        #tstampfull=stamp_merge(tstampset)

        #datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
        #datset2full,tstamp2full=data_on_merged_stamp(datset2,tstampset2)
    
        #np.savetxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm),datset2full[:,-1])#np.vstack((tstamp2full,datset2full)))
        np.savetxt('dat/resetting_trajectory_poisson_logtau%s_g%d_D%s_k%s_last.txt'%(logtau,ncomm,s,r),datset2)#np.vstack((tstamp2full,datset2full)))
    


if __name__=='__main__':
    #testrun()
    generate_data()
