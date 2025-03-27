import numpy as np
from SR_OUprocess_poisson import *

def stochastic_resetting_trajectory_singlepartial(x0,tend,deltat,xt,rate,params,
                    drift,diffusion,method=step_Euler_Maruyama,resetting='Poisson',**kwargs):
    # x0 : initial point
    # tend : end time point
    # deltat : regular time interval
    # xt : target
    # rate : resetting rate
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # method : solver. Default : step_Euler_Maruyama method
    # alpha : reset ratio
    
    xlr = x0 # last resetting point
    xprev = x0
    tregprev = 0 # previous time in regular time
    tprev = 0 # previous time including resetting
    tr=resetting_time(rate,resetting) # until next resetting time
    tr_preserve=tr
    xs=[x0]
    tstamps=[0]
    tresets=[0]
    a=params['alpha']
    rx=x0 # resetting point
    reset=False
    resetted=True
    while True:
        #determined resetting timing
        #if (tprev//tcycle != (tprev+deltat)//tcycle) and not resetted: # in a different cycle and not resetted from previous timestep
        if (tprev+tr <= tregprev+deltat): # if next resetting time comes before next regular time stamp and not resetted from previous timestep
            #dt=((tprev+deltat)//tcycle)*tcycle-tprev if dt!=0 else deltat
            dt = tr # run until resetting
            reset = True
        elif (tprev+tr > tregprev+deltat): # if next resetting time comes after next grid
            dt = tregprev+deltat-tprev # run until next time grid
            reset = False
        else: # not resetting point within grid
            dt = deltat
            reset = False
        #reset=False
        
        #step
        #dx=step_Euler_Maruyama(drift,diffusion,xprev,dt,params)
        dx=method(drift,diffusion,xprev,dt,params)
    
        #update
        #xnow=np.clip(xprev+dx,0,1)
        xnow=xprev+dx
        tnow=tprev+dt
        xprev=xnow
        tprev=tnow
        resetted=False
        tr = tr - dt # remaining time until resetting is decreases
        
        #save
        xs.append(xnow)
        tstamps.append(tnow)
    
        #resetting
        if reset:
            #xnow=np.clip(resetting_point(xnow,xlr,params),0,1)
            #print(xnow)
            xnow= xnow-a*(xnow-rx)#resetting_point(xnow,xlr,tr_preserve,params)
            #var=func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['r'],0,params['s'])
            
            #dynamics start from reset point
            xlr=xnow 
            xprev=xnow
            tprev=tnow
           
            #save after resetting
            xs.append(xnow)
            tstamps.append(tnow)
            
            resetted=True
            tresets.append(tnow)
            tr=resetting_time(rate,resetting) # remaining time to next resetting
            tr_preserve=tr 
        else:
            tregprev=tnow
        #finish loop
        if tnow>tend:
            break
    return xs,tstamps,tresets

def test():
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
    tend=100#tcycle*ncycle
    x0=0.0 #initial
    xt=100000.0 #target
    
    params={}
    params['r']=r
    params['s']=s
    params['mu']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['ncomm']=ncomm
    params['alpha']=0.4
    
    #time step loop
    nens=10000
    datset=[]
    datset2=[]
    tstampset=[]
    tstampset2=[]
    from tqdm import tqdm
    for i in tqdm(range(nens)):
        xs, tstamps, tresets = stochastic_resetting_trajectory_singlepartial(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion,method=step_Euler_Maruyama,resetting='Poisson')
        datset.append(xs)#np.mean(xs,axis=0))
        #print(tresets)
        tstampset.append(tstamps)
       
        #if i<3:
        #    plt.plot(tstamps,xs)#datset[0])
        #    plt.vlines(tresets,1,5,ls=':',colors='black')
        #plt.scatter(tresets,datset[0][np.searchsorted(tstamps,tresets)])
        #for j in range(ncomm):
        #    plt.plot(tstamps,xs[j],c='grey',alpha=0.2)
        #plt.plot(tstamps2,datset2[0]) 
        #plt.scatter(tresets2,np.array(datset2[0])[np.searchsorted(tstamps2,tresets2)])
        
    #plt.show()
    #exit()
    #datset=np.array(datset)
    #datset2=np.array(datset2)
    #tstampfull=stamp_merge(tstampset)

    #print(tstampfull)
    #datsetfull,tstampfull=data_on_merged_stamp(datset,tstampset)
    
    #mean=np.mean(datsetfull,axis=0)
    #plt.xscale('log')
    #plt.xlabel('time')
    #plt.ylabel('frequency')
    #plt.plot(tstampfull,mean,label='selection')
    #plt.legend()
    #plt.savefig('reset_OUsample_poisson_ens10to1.png',dpi=300,bbox_inches='tight')
    #plt.show()
    #Histogram in last time
    
    swarmmax=np.max(datset[:,-1].reshape(ncomm,int(nens/ncomm)),axis=0)
    P,_,_=plt.hist(swarmmax,density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    #P,_,_=plt.hist(datsetfull[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    #_,_,_=plt.hist(datset2full[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    #plt.vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
    #plt.vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
    #plt.vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
    #plt.savefig('reset_OUsamp_poisson_ens10to1_dist.png',dpi=300,bbox_inches='tight')
    plt.show()
    #print(tdiff)
    #plt.plot(np.arange(len(tstamps)-1),tdiff)
    #plt.show()

if __name__=='__main__':
   test() 
