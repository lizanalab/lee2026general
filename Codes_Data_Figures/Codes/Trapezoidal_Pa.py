import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import norm
import scipy.special as sc
import os
import sys
# -----
N = int(sys.argv[1])
# -----
if N == 10:
	X = [0.075, 0.1, 0.14, 0.2, 0.27, 0.38, 0.54, 0.75, 1.0, 1.4, 2.0, 2.4, 2.7, 3.2, 3.8, 4.6, 5.4, 7.5, 10.0, 14.0, 20.0]
	rs = [0.2560*x for x in X]
elif N == 100:
	X = [0.038, 0.054, 0.075, 0.1, 0.14, 0.2, 0.27, 0.38, 0.54, 0.75, 1.0, 1.4, 2.0, 2.4, 2.7, 3.2, 3.8, 4.6, 5.4, 7.5, 10.0, 14.0, 20.0]
	rs = [0.1690*x for x in X]
elif N == 1000:
	X = [0.027, 0.038, 0.054, 0.075, 0.1, 0.14, 0.2, 0.27, 0.38, 0.54, 0.75, 1.0, 1.4, 1.7, 2.0, 2.4, 2.7, 3.2, 3.8, 4.6, 5.4, 7.5, 10.0, 14.0, 20.0]
	rs = [0.1620*x for x in X]
elif N == 10000:
	X = [0.027, 0.038, 0.054, 0.075, 0.1, 0.14, 0.2, 0.27, 0.38, 0.54, 0.75, 1.0, 1.4, 1.7, 2.0, 2.4, 2.7, 3.2, 3.8, 4.6, 5.4, 7.5, 10.0, 14.0, 20.0]
	rs = [0.1600*x for x in X]
else:
	print("Error")
# -----
k = 1.0
D = 2.0
# -----
bn = norm.ppf(1.-1./N, loc=0.0, scale=1.0)
an = 1./bn
gamma = np.euler_gamma
const = bn + gamma*an
# -----

dx =0.05
x0 = 200

if N == 10000:
	dx = 0.04
	x0 = 300
# -----
wf=open(f"Pa_ME_N{N:d}.txt", 'w')
for r in rs:
	File = f"./dist/P_r{r:.6e}_n{N:d}.txt"
	if os.path.exists(File):
		P = np.loadtxt(File)
		# -----
		Pa = (P[x0] + P[-1])/2.
		for n in range(x0+1,len(P)-1):
			Pa += P[n]
		Pa *= dx
		# -----
		mean = const * np.sqrt(D/k) * r**2 / (2.*k*(r+k)) * sc.beta(0.50, r/(2.*k))
		moment2nd = 2.*D/(N*(r+2.*k)) + ( const**2 + np.pi**2 * an**2 / 6.  ) * D*r/(k*(r+2.*k))  + const**2*D*r**3 / (4.*k**3*(r+2.*k)) * sc.beta(0.50, r/(2.*k)) * sc.beta(0.5, (r+k)/(2.*k))
		var = moment2nd - mean**2
		SCV = var/mean**2
		# -----
		wf.write(f"{r:.5e}\t{SCV:.12e}\t{Pa:.12e}\n")
wf.close()
