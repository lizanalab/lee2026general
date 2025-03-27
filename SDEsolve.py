########
#
# Stochastic differential equation solver
#
########

import numpy as np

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
