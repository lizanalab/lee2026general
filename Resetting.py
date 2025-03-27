########
#
# Routines related stochastic resetting
#
########

import numpy as np

def resetting_time(rate,sampling='Constant'):
    if sampling=='Constant':
        dtr=1./rate
    elif sampling=='Poisson':
        dtr=np.random.exponential(scale=1./rate)

    return dtr
