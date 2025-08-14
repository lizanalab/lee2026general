import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import norm
import scipy.special as scp
import os
import sys
#-----------
N = int(sys.argv[1])
r = float(sys.argv[2])
k = 1.0
D = 2.0
#----
bn = norm.ppf(1.-1./N, loc=0.0, scale=1.0)
an = 1./bn
gamma = np.euler_gamma

const = bn + gamma*an
#-----
mean = const * np.sqrt(D/k) * r**2 / (2.*k*(r+k)) * scp.beta(0.50, r/(2.*k))
moment2nd = 2.*D/(N*(r+2.*k)) + ( const**2 + np.pi**2 * an**2 / 6.  ) * D*r/(k*(r+2.*k))  + const**2*D*r**3 / (4.*k**3*(r+2.*k)) * scp.beta(0.50, r/(2.*k)) * scp.beta(0.5, (r+k)/(2.*k))
var = moment2nd - mean**2
#----
SCV = var/mean**2

wf=open("Theor.txt", 'a')
wf.write(f"{N:d}\t{r:.4e}\t\t{mean:.12e}\t{moment2nd:.12e}\t{SCV:.12e}\n")
wf.close()

