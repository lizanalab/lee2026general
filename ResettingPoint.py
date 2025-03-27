########
#
# Routines related stochastic resetting
#
########

import numpy as np
import scipy.stats as st

def resetting_time(rate,sampling='Constant'):
    if sampling=='Constant':
        dtr=1./rate
    elif sampling=='Poisson':
        dtr=np.random.exponential(scale=1./rate)

    return dtr

###########
#
# Resetting point sampling - Effective center of mass
#
###########

def resetting_point(x,xlr,tau,params):
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))
    var=params['D']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
    #parameter for gen_ev_st

    unitnorm=st.norm()
    phi1=unitnorm.ppf(1-float(1./params['n'])) 
    phi2=unitnorm.ppf(1-float(1./(np.exp(1)*params['n']))) 
    g=params['n']
    signfactor=np.sign(x-params['xt']) # +1 when now>target -> Min , -1 when now<target -> Max
    #Sample from a maximal value distribution : Symmetric original population
    genext=st.genextreme(0,loc=phi1,scale=(phi2-phi1)).rvs()
    xr=mean+np.sqrt(var)*genext*(-signfactor)
    return xr

def Gumbel_jump(x,t,xlr,tlr,params):
    tau=t-tlr
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))
    var=params['D']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
    #parameter for gen_ev_st

    unitnorm=st.norm()
    phi1=unitnorm.ppf(1-float(1./params['n'])) 
    phi2=unitnorm.ppf(1-float(1./(np.exp(1)*params['n']))) 
    g=params['n']
    #Sample from a maximal value distribution : Symmetric original population
    genext=st.genextreme(0,loc=(mean+phi1*np.sqrt(var)),scale=np.sqrt(var)/phi1).rvs()
    xr=mean+np.sqrt(var)*genext
    return genext

    
from scipy.stats import rv_continuous
class maximum_value_distribution(rv_continuous):
    '''
    maximum value distribution
        loc = mean of original distribution
        scale = variance of original distribuion
    '''
    
    def __init__(self,niid,**kwargs):
        super().__init__(**kwargs)
        self.niid=niid

    def _cdf(self,x):
        return np.power(st.norm.cdf(x),self.niid)

def max_value_jump(x,t,xlr,tlr,params):
    tau=t-tlr
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))
    var=params['D']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
    #parameter for gen_ev_st

    return maximum_value_distribution(params['n']).rvs(loc=mean,scale=np.sqrt(var))

def Gaussian_jump(x,t,xlr,tlr,params): # must be identical with OU
    tau=t-tlr
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))
    var=params['D']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
   
    return st.norm(loc=mean,scale=np.sqrt(var)).rvs()

def Gaussian_jump(x,t,xlr,tlr,params): # must be identical with OU
    tau=t-tlr
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))+params['th']*tau
    var=params['D']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
   
    return st.norm(loc=mean,scale=np.sqrt(var)).rvs()


###########
#
# Resetting point sampling - all particles
#
###########

def reshuffle(x,t,xlr,tlr,params):
    tau=t-tlr
    mean=xlr*np.exp(-params['th']*tau)+params['x0']*(1-np.exp(-params['th']*tau))
    var=params['D']/params['n']/params['th']*(1-np.exp(-2*params['th']*tau))#func_var(xlr,xlr*(1-xlr)/params['N0'],params['N0'],params['tau'],params['th'],params['x0'],params['D'])
    
    return st.norm(loc=mean,scale=np.sqrt(var)).rvs(size=len(x))

def select_random(x,t,xlr,tlr,params):
    
    return np.ones(shape=len(x))*np.random.choice(x)
def select_random_withshift(x,t,xlr,tlr,params):
    
    return np.ones(shape=len(x))*np.random.choice(x)+1
def select_random_withconstsp(x,t,xlr,tlr,params):
    
    return np.ones(shape=len(x))*np.random.choice(x)+params['th']*(t-tlr)

def select_max(x,t,xlr,tlr,params):
    return np.ones(shape=len(x))*np.max(x)
