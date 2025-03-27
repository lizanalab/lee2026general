import numpy as np
import scipy.stats as st

from SDEsolve import step_Euler_Maruyama
from ResettingPoint import *

###########
#
# Routines for stochastic trajectories
#
###########

### Effective dynamcis

def stochastic_trajectory_effective_resetting(x0,tend,deltat,xt,rate,params,
                    drift,diffusion,method=step_Euler_Maruyama,resetting='Poisson',**kwargs):
    # x0 : initial point
    # tend : end time point
    # deltat : regular time interval
    # xt : target
    # rate : resetting rate
    # params : system parameter
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # method : solver. Default : step_Euler_Maruyama method

    xlr = x0 # last resetting point
    xprev = x0
    tregprev = 0 # previous time in regular time
    tprev = 0 # previous time including resetting
    tr=resetting_time(rate,resetting) # until next resetting time
    tr_preserve=tr
    xs=[x0]
    tstamps=[0]
    tresets=[0]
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
            xnow=resetting_point(xnow,xlr,tr_preserve,params)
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

def stochastic_trajectory_effective_resetting_v2(x0,t0,tf,dt,params,
                    drift,diffusion,resetting,method=step_Euler_Maruyama,resetting_process='Poisson',**kwargs):
    # x0 : initial point
    # t0 : initial time
    # tf : final time
    # dt : time interval
    # rate : resetting rate
    # params : system parameter, used fo drift, diffusion, resetting_function
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # resetting : resetting point distribution function
    # method : solver. Default : step_Euler_Maruyama method
    # resetting_process : resetting time process
    # Return regular time steps

    xlr = x0 # last resetting point
    tlr = 0 # last resetting time
    xprev = x0
    tregprev = 0 # previous time in regular time
    tprev = 0 # previous time including resetting
    xs=[x0]
    tstamps=[0]
    tresets=[0]
    rate=params['r']
    reset=False
    resetted=True
    while True:
        
        #check resetting during r*dt
        reset=True if np.random.random()<rate*dt else False
       
        #step
        #dx=step_Euler_Maruyama(drift,diffusion,xprev,dt,params)
        if reset:
            xnow=resetting(xprev,tprev,xlr,tlr,params)
            xlr=xnow
            tlr=tprev+dt
        else:
            dx=method(drift,diffusion,xprev,dt,params)
            #update
            #xnow=np.clip(xprev+dx,0,1)
            xnow=xprev+dx
        tnow=tprev+dt
        
        #save
        xs.append(xnow)
        tstamps.append(tnow)
       
        #prepare next cycle
        xprev=xnow
        tprev=tnow
         
        if tnow>tf-t0:
            break
    return xs,tstamps,tresets



### Particle group dynamics

def stochastic_trajectory_group_resetting(x0,tend,deltat,xt,rate,params,
                    drift,diffusion,method=step_Euler_Maruyama,resetting='Constant',**kwargs):
    # x0 : initial point
    # tend : end time point
    # deltat : regular time interval
    # xt : target
    # rate : resetting rate
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # method : solver. Default : step_Euler_Maruyama method

    xlr=x0 #last resetting point
    xprev=np.ones(params['n'])*x0
    xnow=np.ones(params['n'])*x0
    tregprev = 0 # previous time in regular time
    tprev=0
    tr=resetting_time(rate,resetting) # until next resetting time
    xs=[np.copy(xprev)]
    tstamps=[0]
    tresets=[0]
    reset=False
    resetted=True
    while True: #total time step loop
        
        #determined resetting point 
        #if (tprev//tcycle != (tprev+deltat)//tcycle) and not resetted: # in a different cycle and not resetted from previous timestep
        if (tprev+tr <= tregprev+deltat): # if next resetting time comes before next regular time stamp and not resetted from previous timestep
            #dt= ((tprev+deltat)//tcycle)*tcycle-tprev if dt!=0 else deltat
            dt = tr # run until resetting
            reset=True
        
        elif (tprev+tr > tregprev+deltat): # if next resetting time comes after next grid
            dt = tregprev+deltat-tprev # run until next time grid
            reset = False
        
        else: # not resetting point
            dt=deltat
            reset=False
        #reset=False
        
        #step for individuals
        #dx=step_Euler_Maruyama(drift,diffusion,xprev,dt,params)
        for comm in range(params['n']):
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
        tr = tr - dt # remaining time until resetting is decreases
        
        #resetting
        if reset:
            #xnow=np.clip(resetting_point(xnow,xlr,params),0,1)
            xreset=0#np.min(xnow) if np.mean(xnow)>xt else np.max(xnow)#resetting_point(xnow,xlr,params)
            #var=func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['r'],0,params['s'])
            
            #dynamics start from reset point
            
            xlr=xreset 
            xprev=np.ones(params['n'])*xreset
            tprev=tnow
           
            #save after resetting
            xs.append(np.copy(xprev))
            tstamps.append(tnow)
            
            resetted=True
            tresets.append(tnow) #Save resetting time
            tr=resetting_time(rate,resetting) # remaining time to next resetting
             
        else:
            tregprev=tnow
    
        #finish loop
        if tnow>tend:
            break

    return np.array(xs).T,tstamps,tresets

def stochastic_trajectory_group_resetting_v2(x0,t0,tf,dt,params,
                    drift,diffusion,resetting_point,method=step_Euler_Maruyama,resetting_process='Poisson',**kwargs):
    # x0 : initial point
    # t0 : initial time
    # tf : final time
    # dt : time interval
    # rate : resetting rate
    # params : system parameter, used fo drift, diffusion, resetting_function
    # drift : drift term function of SDE
    # diffusion : diffusion term function of SDE
    # resetting : resetting point distribution function. put (x,t,xlr,tlr,params)
    # method : solver. Default : step_Euler_Maruyama method
    # resetting_process : resetting time process
    # Return regular time steps

    
    xlr=x0 #last resetting point
    tlr=0 #last resetting time
    xprev=np.ones(params['n'])*x0
    xnow=np.ones(params['n'])*x0
    rate=params['r']
    tregprev = 0 # previous time in regular time
    tprev=0
    #tr=resetting_time(rate,resetting) # until next resetting time
    xs=[np.copy(xprev)]
    tstamps=[0]
    tresets=[0]
    reset=False
    resetted=True
    while True: #total time step loop
        
        #check resetting during r*dt
        reset=True if np.random.random()<rate*dt else False
        
        #step for individuals
        #dx=step_Euler_Maruyama(drift,diffusion,xprev,dt,params)
        if reset:
            xnow=resetting_point(xprev,tprev,xlr,tlr,params)
            xlr=xnow
            tlr=tprev+dt
        else:
            for comm in range(params['n']):
                dx=method(drift,diffusion,xprev[comm],dt,params)
    
                #update
                #xnow=np.clip(xprev+dx,0,1)
                xnow[comm]=xprev[comm]+dx
        tnow=tprev+dt
        
        #save
        xs.append(np.copy(xnow))
        tstamps.append(tnow)
    
        for comm in range(params['n']):
            xprev[comm]=xnow[comm]
        tprev=tnow
      

        #finish loop
        if tnow>tf-t0:
            break

    return np.array(xs).T,tstamps,tresets

###########
#
# Routines for time stamp merging. 
#
#   Use stamp_merget to merge time stamp and data_on_merged_stamp later
#
###########

def stamp_merge(tsset):
    tsmerge=np.array([])
    for ts in tsset:
        tsmerge=np.append(tsmerge,ts)
    tsmerge=np.sort(np.unique(tsmerge))
    return tsmerge

def data_on_merged_stamp(datset,tsset):
    tstampfull=stamp_merge(tsset)
    ldat=len(datset)
    datsetfull=np.zeros((ldat,len(tstampfull)))
    for i in range(ldat):
        indices= np.searchsorted(tstampfull,tsset[i])
        datsetfull[i][indices]=datset[i]
        notindice=np.delete(np.arange(len(tstampfull)).astype(int),indices)
        for j in notindice: # for the other's resetting time
            datsetfull[i][j]=datsetfull[i][j-1] # Same with previous one
            
    return datsetfull,tstampfull
