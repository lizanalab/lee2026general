import numpy as np
from analytic_results import sig2c_th_v2 as func_var
import scipy.stats as st

def self_consistency_equation(x,params):
    fx=resetting_point(x,x,params)
    return fx

#random walk with position dependent diffusion and drift
# dx=sx(1-x)dt+\sqrt(2D\delta t)\xi
# D=x(1-x)/N0

def resetting_point(x,xlr,params):
    mean=xlr*np.exp(-params['r']*params['tau'])+params['mu']*(1-np.exp(-params['r']*params['tau']))
    var=params['s']/params['r']*(1-np.exp(-2*params['r']*params['tau']))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['r'],params['mu'],params['s'])
    #parameter for gen_ev_st

    unitnorm=st.norm()
    phi1=unitnorm.ppf(1-float(1./params['ncomm'])) 
    phi2=unitnorm.ppf(1-float(1./(np.exp(1)*params['ncomm']))) 
    g=params['ncomm']
    signfactor=np.sign(x-params['xt']) # +1 when now>target -> Min , -1 when now<target -> Max
    #Sample from a maximal value distribution : Symmetric original population
    genext=st.genextreme(0,loc=phi1,scale=(phi2-phi1)).rvs()
    xr=mean+np.sqrt(var)*genext*(-signfactor)
    return xr

def OU_drift(x,params,**kwargs):
    return params['r']*(params['mu']-x)

def OU_diffusion(x,params,**kwargs):
    return params['s']

def OU_diffusion_mean(x,params,**kwargs):
    return params['s']/params['ncomm']

def stationary_resetting(params,sign):
    const=np.sqrt(np.log(params['ncomm']))
    numer=params['mu']*(1-np.exp(-params['r']*params['tau']))+sign*const*np.sqrt(params['s']/params['r']*(1-np.exp(-2*params['r']*params['tau'])))
    dinom=1-np.exp(-params['r']*params['tau'])
    return numer/dinom

def step_Euler_Maruyama(drift,diffusion,x,dt,params,**kwargs):
    #Euler_maruyama method
    #drift : function
    #diffusion : function
    #x : position now
    #dt : time step
    #**kwargs : parameter arguements
    
    M=drift(x,params,**kwargs)
    V=diffusion(x,params,**kwargs)
    xi=np.random.normal()
    dx=M*dt+np.sqrt(2*np.fabs(V)*dt)*xi
    return dx

def stochastic_resetting_trajectory(x0,tend,deltat,xt,tcycle,params,
                    drift,diffusion,method=step_Euler_Maruyama,**kwargs):
    # x0 : initial point
    # tend : end time point
    # deltat : time interval
    # xt : target
    # tcycle : resetting period
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # method : solver. Default : step_Euler_Maruyama method

    xlr=x0 #last resetting point
    xprev=x0
    tprev=0
    xs=[x0]
    tstamps=[0]
    reset=False
    resetted=True
    while True:
        
        #determined resetting point 
        if (tprev//tcycle != (tprev+deltat)//tcycle) and not resetted: # in a different cycle and not resetted from previous timestep
            dt= ((tprev+deltat)//tcycle)*tcycle-tprev if dt!=0 else deltat
            reset=True
        
        else: # not resetting point
            dt=deltat
            reset=False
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
        
        #save
        xs.append(xnow)
        tstamps.append(tnow)
    
        #resetting
        if reset:
            #xnow=np.clip(resetting_point(xnow,xlr,params),0,1)
            #print(xnow)
            xnow=resetting_point(xnow,xlr,params)
            var=func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['r'],0,params['s'])
            
            #dynamics start from reset point
            xlr=xnow 
            xprev=xnow
            tprev=tnow
           
            #save after resetting
            xs.append(xnow)
            tstamps.append(tnow)
            
            resetted=True
    
        #finish loop
        if tnow>tend:
            break
    return xs,tstamps

def stochastic_selecting_trajectory(x0,tend,deltat,xt,tcycle,params,
                    drift,diffusion,method=step_Euler_Maruyama,**kwargs):
    # x0 : initial point
    # tend : end time point
    # deltat : time interval
    # xt : target
    # tcycle : resetting period
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # method : solver. Default : step_Euler_Maruyama method

    xlr=x0 #last resetting point
    xprev=np.ones(params['ncomm'])*x0
    xnow=np.ones(params['ncomm'])*x0
    tprev=0
    xs=[np.copy(xprev)]
    tstamps=[0]
    reset=False
    resetted=True
    while True: #total time step loop
        
        #determined resetting point 
        if (tprev//tcycle != (tprev+deltat)//tcycle) and not resetted: # in a different cycle and not resetted from previous timestep
            dt= ((tprev+deltat)//tcycle)*tcycle-tprev if dt!=0 else deltat
            reset=True
        
        else: # not resetting point
            dt=deltat
            reset=False
        #reset=False
        
        #step for individuals
        #dx=step_Euler_Maruyama(drift,diffusion,xprev,dt,params)
        for comm in range(params['ncomm']):
            dx=method(drift,diffusion,xprev[comm],dt,params)
    
            #update
            #xnow=np.clip(xprev+dx,0,1)
            xnow[comm]=xprev[comm]+dx
            xprev[comm]=xnow[comm]
        
            #save
        xs.append(np.copy(xnow))
    
        tnow=tprev+dt
        tprev=tnow
        tstamps.append(tnow)
       
        resetted=False
        #resetting
        if reset:
            #xnow=np.clip(resetting_point(xnow,xlr,params),0,1)
            xreset=np.min(xnow) if np.mean(xnow)>xt else np.max(xnow)#resetting_point(xnow,xlr,params)
            #var=func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['r'],0,params['s'])
            
            #dynamics start from reset point
            
            xlr=xreset 
            xprev=np.ones(params['ncomm'])*xreset
            tprev=tnow
           
            #save after resetting
            xs.append(np.copy(xprev))
            tstamps.append(tnow)
            
            resetted=True
    
        #finish loop
        if tnow>tend:
            break

    return np.array(xs).T,tstamps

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
    ncycle=10
    tend=tcycle*ncycle
    x0=10.0 #initial
    xt=-5.0 #target
    
    params={}
    params['r']=r
    params['s']=s
    params['mu']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['ncomm']=ncomm
    
    #time step loop
    #print(tend,tcycle)
    nens=1000
    datset=[]
    datset2=[]
    for i in range(nens):
        xs, tstamps = stochastic_selecting_trajectory(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion,method=step_Euler_Maruyama)
        datset.append(np.mean(xs,axis=0))
        xs2, tstamps2 = stochastic_resetting_trajectory(x0,tend,deltat,xt,tcycle,params,
                        OU_drift,OU_diffusion_mean,method=step_Euler_Maruyama)
        datset2.append(xs2)
        #plt.scatter(tstamps,xs,c='grey',alpha=0.2)
        #for j in range(ncomm):
        #    plt.plot(tstamps,xs[j],c='grey',alpha=0.2)
        #plt.plot(*zip(*xrs))
    datset=np.array(datset)
    datset2=np.array(datset2)
    mean=np.mean(datset,axis=0)
    mean2=np.mean(datset2,axis=0)
    #plt.xscale('log')
    plt.xlabel('time')
    plt.ylabel('frequency')
    plt.plot(tstamps,mean,label='selection')
    plt.plot(tstamps,mean2,label='resetting')
    plt.legend()
    plt.hlines(xt,tstamps[0],tstamps[-1],linestyles='--',colors='black',zorder=20,label='Target')
    zetar=stationary_resetting(params,1)
    zetar2=stationary_resetting(params,-1)
    plt.hlines(zetar,tstamps[0],tstamps[-1],linestyles='--',colors='green',zorder=20,label='Bound,upper')
    plt.hlines(zetar2,tstamps[0],tstamps[-1],linestyles='--',colors='green',zorder=20,label='Bound,lower')
    plt.legend()
    plt.savefig('reset_OUsample_ens10to-5.png',dpi=300,bbox_inches='tight')
    plt.show()
    
    #Histogram in last time
    P,_,_=plt.hist(datset[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    _,_,_=plt.hist(datset2[:,-1],density=True,bins=30,alpha=0.3)#np.linspace(0,0.2,30),density=True)
    plt.vlines(xt,0,np.max(P),colors='black',linestyles='--',zorder=20) 
    plt.vlines(mean[-1],0,np.max(P),colors='blue',linestyles='--',zorder=20) 
    plt.vlines(mean2[-1],0,np.max(P),colors='red',linestyles='--',zorder=20) 
    plt.savefig('reset_OUsamp_ens10to-5_dist.png',dpi=300,bbox_inches='tight')
    plt.show()
    #print(tdiff)
    #plt.plot(np.arange(len(tstamps)-1),tdiff)
    #plt.show()

if __name__=='__main__':
    testrun()
