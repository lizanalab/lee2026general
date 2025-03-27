########
#
# Terms in Ornstein-Uhlenbeck process 
#
# Random walk dynamics in potential V=theta*(x-x0)^2/2
#
# Diffusion coefficient D, number of searchers n
#
########

import numpy as np
import scipy.stats as st

def OU_drift(x,params,**kwargs):
    # drift = theta * (x0-x)
    return params['th']*(params['x0']-x)

def OU_diffusion(x,params,**kwargs):
    return params['D']

def OU_diffusion_mean(x,params,**kwargs):
    return params['D']/params['n']

def OU_mean(x0,t,params):
    return (x0-params['x0'])*np.exp(-params['th']*t)+params['x0']

def OU_var(t,params):
    return params['D']*(1.-np.exp(-2*params['th']*t))/params['th']

def OU_propagator(x,x0,t,params):
    return st.norm.pdf(x,loc=OU_mean(x0,t,params),scale=np.sqrt(OU_var(t,params))) 
def OU_cpropagator(x,x0,t,params):
    return st.norm.cdf(x,loc=OU_mean(x0,t,params),scale=np.sqrt(OU_var(t,params))) 

def get_params():
    #Routine for basic setting of parameters
    mu=0.0
    r=1.0#0.0010
    s=2
    N0=1000
    ncomm=10
    tcycle=1#np.log(ncomm+1)/r

    deltat=0.01#/(r*N0)#0.01
    dt=deltat
    ncycle=15
    tend=tcycle*ncycle
    tau=tcycle
    tmax=dt*1000
    x0=0.0 #initial
    xt=10.0 #target
    
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu #center of potential
    params['tau']=tcycle #typical resetting time
    params['r']=1./tcycle
    params['n']=ncomm

    return params
