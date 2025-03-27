import numpy as np
import matplotlib.pyplot as plt

import scipy.optimize as opt
from SR import self_consistency_equation as sce

if __name__=='__main__':
    #parameter setting
    mu=1e-4
    r=0.5
    s=3.0e-2
    N0=1000
    ncomm=10
    tcycle=np.log(ncomm+1)/r
    deltat=1/(r*N0)#0.01
    ncycle=100
    tend=tcycle*ncycle
    x0=0.25 #initial
    xt=0.05 #target
    
    params={}
    params['r']=r
    params['s']=s
    params['mu']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=-100 #for decending
    params['ncomm']=ncomm
   
    xts=np.arange(0,1.0,0.05).round(2)
    xst=[]
    for x0 in np.arange(0,1.0,0.05).round(2):
        t,dat=np.loadtxt('dat/%.2f_AS_resetting.dat'%x0,unpack=True)
        xst.append(dat[-1])

    x1=opt.fsolve(sce,0.1,args=params)
    x2=opt.fsolve(sce,0.9,args=params)
    print(x1,x2)

    ax=plt.axes((0.1,0.1,0.3,0.3))
    ax.plot(xts,xst)
    ax.plot(xts,xts,ls=':',c='black')
    ax.hlines([x1,x2],0,1,ls='--',colors='black')
    ax.set_xlabel(r'$f_0=\hat{f}$')
    ax.set_ylabel(r'$\tilde{f}$')
    plt.savefig('SR_ACS_Stationoary_position_sc.png',bbox_inches='tight',dpi=300)
    plt.show()
