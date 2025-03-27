###
# Test IMplicite-EXplicite method in FDM
###

import numpy as np
import scipy as sc
import scipy.special as spc
import scipy.stats as st
import matplotlib.pyplot as plt
from tqdm import tqdm


from Op_Diff_OU import *

from Op_Reset_OU import *

def get_pdf_evolution_reset_poisson_v2(x0,tmax,dt,xgrid,params):
    #support only regular grid, recommand odd in len(xgrid)
    #x0 is a single value, so the distribution is peak at the closet interval
    #No resetting
   
    tau=params['tau']

    nx=len(xgrid)
    dx=np.diff(xgrid)[0] 
    y0=np.zeros(len(xgrid))
    ixi=np.searchsorted(xgrid,x0)#-1
    y0[ixi]=1/(xgrid[1]-xgrid[0])
    r0=np.copy(y0)

    diag=sc.sparse.csr_matrix(sc.sparse.eye(nx))
    OpDx=Op_drift_mat(xgrid,params)
    OpD2=Op_diffusion_mat(xgrid,params)

    OpFP=OpDx+OpD2
    OpL=diag-dt*OpFP
    #K=st.gumbel_r.pdf(X,M,sig*an)

    OpRi=Op_resetting_mat(tmax,dt,xgrid,params) # Reset kernel tensor K(x|x',\tau)
    OpRo=1./tau*sc.sparse.csr_matrix(sc.sparse.eye(nx)) # reset out
    simpx=(np.arange(nx)%2)*2+2 # Kernel for x' integraion using simpson 1/2 rule
    simpx[0]=1
    simpx[-1]=1
    
    P=np.array([y0])
    Pr=np.array([r0])

    Pprev=y0
    Prprev=r0
    RPprev=np.zeros(len(y0)) #now, reset probability
    first=True
    
    import matplotlib.pyplot as plt
    nt=int(tmax/dt)
    norm=[1]
    mean=[x0]
    std=[0]
    tstamp=[0]
    first=True
    for i in tqdm(range(nt),leave=False,desc='Time - Resetting distribution '):
        Prprev=np.zeros(len(y0)) 
        prev=np.zeros(len(y0)) 
        if first: # only one resetting coule be happend, so Ky0 is the distribution
            
            tmpKPrprev=OpRi[0].dot(Pr[-1])*0.5*dx
            tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[0][:,1:-1].dot(Pr[-1,1:-1])) #integral in x' using midpoint rule
            normality=np.sum(tmpKPrprev[:-1])*dx
            #print('normality in x',normality)
            
            #tmpKPrprev=tmpKPrprev/tau#/normality) #times Phi[n']
            #tmpKPrprev= tmpKPrprev*dt # now it is same with Pr(x,t+dt)=int_0..t+dt dtau int dx K(x,x',tau)Pr[x',t+dt-tau]
            #normality=np.sum(tmpKPrprev[:-1])*dx
            Pr=np.vstack((Pr,tmpKPrprev))#/normality)) #keep normality by hand
            
            first=False

        else: #over Tau 
            tmpKPrprevs=[] #for explicite part 
            for j in range(min(i+1,len(OpRi))): #index n' for tau, 0...n-1
                    
                #x integration
                #tmpRPprevin=OpRi[j].dot(np.multiply(P[-j-1],simpx))*dx/3. #integral in x' using simpsion rule on K[n',j,j']P[n-n',j']
                #tmpRPprevin=OpRi[j][:,:-1].dot(P[-j-1,:-1])*dx #integral in x' using leftpoint rule
                tmpKPrprev=OpRi[j].dot(Pr[-j-1])*0.5*dx
                tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[j][:,1:-1].dot(Pr[-j-1,1:-1])) #integral in x' using midpoint rule
                #tmpKPrrevin=tmpPrprev[:,np.newaxis]-(0.5*dx*OpRi[j][:,-1]*P[-j-1,-1])[:] #integral in x' using trapezoidal rule
                    
                normality=np.sum(tmpKPrprev[:-1])*dx
                #print('normality in x,normality)
                tmpKPrprevs.append(tmpKPrprev*np.exp(-dt*j/tau)/tau) #times Phi[n']
                #if i%int(nt/10)==0:
                #    plt.show()
    
            #tau integration
            #integral in tau using trapezoidal rule on Phi[n']KP[n',j]  
            KPrprev=0.5*(tmpKPrprevs[0]+tmpKPrprevs[-1])+ (np.sum(tmpKPrprevs[1:-1],axis=0) if i>1 else 0)
            KPrprev=KPrprev*dt  
            #KPrprev=1/(1.-np.exp(-dt*i/tau))/tau*KPrprev*dt #normalize for short time 
   
            # 'bare resetting' term
            tmpKPrprev=OpRi[i].dot(Pr[-i-1])*0.5*dx
            tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[j][:,1:-1].dot(Pr[-j-1,1:-1])) #integral in x' using midpoint rule
            KPrprev=KPrprev+tmpKPrprev*np.exp(-dt*i/tau)
            
            # now it is same with Pr(x,t+dt)=int_0..t+dt dtau int dx K(x,x',tau)Pr[x',t+dt-tau]
    
            #check normality of Pr
            normality=np.sum(KPrprev[:-1])*dx
            #print('normal after integration',normality)
            Pr=np.vstack((Pr,KPrprev))#/normality))
            #print('normality of integrals', np.sum(RPprev[:-1])*dx)

    #ODE part
    RPprev=np.zeros(len(y0))
    first=True
    for i in tqdm(range(nt),leave=False,desc='Time'):
        if not first: 
            RPprev=Pr[i]/tau-OpRo.dot(Pprev)
        #normality test
        rhs=Pprev+dt*RPprev #For Implicite part
        pnext=sc.sparse.linalg.spsolve(OpL,rhs) 
        normnext=np.sum(pnext[:-1])*dx
        #print('normality of pnext', np.sum(pnext[:-1])*dx)
   
        #simple check with endpoint rule
        norm.append(np.sum(pnext)*(xgrid[1]-xgrid[0]))
        mean.append(np.dot(pnext,xgrid)*dx)
        std.append(np.dot(pnext,xgrid**2)*dx-mean[-1]**2)

        P=np.vstack((P,pnext/normnext))
        tstamp.append(tstamp[-1]+dt)

        #if i%10==0:
        #    plt.plot(xgrid,pnext)
        
        Pprev=pnext
        first=False

    #plt.ylim(ymin=0,ymax=5)
    #plt.show()

    #plt.plot(tstamp,norm)
    #plt.show()
    #plt.plot(tstamp,mean)
    #plt.show()
    #plt.plot(tstamp,std)
    #plt.show()

    sol={
            't' : np.array(tstamp),
            'P' : np.array(P),
            'Pr' : np.array(Pr),
            'norm' : np.array(norm),
            'xbar' : np.array(mean),
            'std' : np.array(std),
    }
    
    return sol

def get_pdf_evolution_reset_poisson(x0,tmax,dt,xgrid,params):
    #support only regular grid, recommand odd in len(xgrid)
    #x0 is a single value, so the distribution is peak at the closet interval
    #No resetting
   
    tau=params['tau']

    nx=len(xgrid)
    dx=np.diff(xgrid)[0] 
    y0=np.zeros(len(xgrid))
    ixi=np.searchsorted(xgrid,x0)#-1
    y0[ixi]=1/(xgrid[1]-xgrid[0])

    diag=sc.sparse.csr_matrix(sc.sparse.eye(nx))
    OpDx=Op_drift_mat(xgrid,params)
    OpD2=Op_diffusion_mat(xgrid,params)

    OpFP=OpDx+OpD2
    OpL=diag-dt*OpFP
    #K=st.gumbel_r.pdf(X,M,sig*an)

    OpRi=Op_resetting_mat(tmax,dt,xgrid,params) # Reset kernel K(x|x',\tau)\phi(tau)
    OpRo=1./tau*sc.sparse.csr_matrix(sc.sparse.eye(nx)) # reset out
    simpx=(np.arange(nx)%2)*2+2 # Kernel for x' integraion using simpson 1/2 rule
    simpx[0]=1
    simpx[-1]=1
    
    P=np.array([y0])

    Pprev=y0
    RPprev=np.zeros(len(y0))
    first=True
    
    import matplotlib.pyplot as plt
    nt=int(tmax/dt)
    norm=[1]
    mean=[x0]
    std=[0]
    tstamp=[0]
    for i in tqdm(range(nt),leave=False,desc='Time'):
        if not first:
            tmpPprev=[] #for explicite part 
            RPprev=np.zeros(len(y0)) 
            for j in range(min(i+1,len(OpRi))): #index n' for tau, 0...n-1
                #tmpRPprevin=OpRi[j].dot(np.multiply(P[-j-1],simpx))*dx/3. #integral in x' using simpsion rule on K[n',j,j']P[n-n',j']
                #tmpRPprevin=OpRi[j][:,:-1].dot(P[-j-1,:-1])*dx #integral in x' using leftpoint rule
                tmpRPprevin=OpRi[j].dot(P[-j-1])*0.5*dx
                tmpRPprevin=tmpRPprevin+(0.5*dx*OpRi[j][:,1:-1].dot(P[-j-1,1:-1]))
                #tmpRPprevin=tmpRPprevin[:,np.newaxis]-(0.5*dx*OpRi[j][:,-1]*P[-j-1,-1])[:] #integral in x' using trapezoidal rule
                
                #if i%int(nt/10)==0:
                    #fig,ax=plt.subplots(1,3)
                    #ax[0].plot(xgrid,P[-j-1])
                    #ax[1].imshow(OpRi[j])
                    #ax[2].plot(xgrid,tmpRPprevin)
                    #plt.show()
                #    plt.plot(xgrid,tmpRPprevin)
                #    plt.plot(xgrid,P[-j-1],alpha=0.5,ls=':')
                
                normality=np.sum(tmpRPprevin[:-1])*dx
                tmpPprev.append(tmpRPprevin*np.exp(-dt*j/tau)/tau)#/normality) #times Phi[n']
            #if i%int(nt/10)==0:
            #    plt.show()
            #integral in tau using trapezoidal rule on Phi[n']KP[n',j]  
            RPprev=0.5*(tmpPprev[0]+tmpPprev[-1])+ (np.sum(tmpPprev[1:-1],axis=0) if i>1 else 0) 
            RPprev=1/(1.-np.exp(-dt*i/tau))/tau*RPprev*dt
            #print('normality of integrals', np.sum(RPprev[:-1])*dx)
            RPprev=RPprev-OpRo.dot(Pprev)
        #normality test
        rhs=Pprev+dt*RPprev #For Implicite part
        pnext=sc.sparse.linalg.spsolve(OpL,rhs) 
        normnext=np.sum(pnext[:-1])*dx
        #print('normality of pnext', np.sum(pnext[:-1])*dx)
   
        #simple check with endpoint rule
        norm.append(np.sum(pnext)*(xgrid[1]-xgrid[0]))
        mean.append(np.dot(pnext,xgrid)*dx)
        std.append(np.dot(pnext,xgrid**2)*dx-mean[-1]**2)

        P=np.vstack((P,pnext/normnext))
        tstamp.append(tstamp[-1]+dt)

        #if i%10==0:
        #    plt.plot(xgrid,pnext)
        
        Pprev=pnext
        first=False

    #plt.ylim(ymin=0,ymax=5)
    #plt.show()

    #plt.plot(tstamp,norm)
    #plt.show()
    #plt.plot(tstamp,mean)
    #plt.show()
    #plt.plot(tstamp,std)
    #plt.show()

    sol={
            't' : np.array(tstamp),
            'P' : np.array(P),
            'norm' : np.array(norm),
            'xbar' : np.array(mean),
            'std' : np.array(std),
    }

    return sol

def get_pdf_evolution_FP(x0,tmax,dt,xgrid,params):
    #support only regular grid, recommand odd in len(xgrid)
    #x0 is a single value, so the distribution is peak at the closet interval
    #Poisson resetting

    tau=params['tau']

    nx=len(xgrid)
    dx=np.diff(xgrid)[0] 
    y0=np.zeros(len(xgrid))
    ixi=np.searchsorted(xgrid,x0)#-1
    y0[ixi]=1/(xgrid[1]-xgrid[0])

    diag=sc.sparse.csr_matrix(sc.sparse.eye(nx))
    OpDx=Op_drift_mat(xgrid,params)
    OpD2=Op_diffusion_mat(xgrid,params)

    OpFP=OpDx+OpD2
    OpL=diag-dt*OpFP

    P=np.array([y0])
    tstamp=[0]
    Pprev=y0
    from tqdm import tqdm
    nt=int(tmax/dt)
    for i in tqdm(range(nt)):
        
        pnext=sc.sparse.linalg.spsolve(OpL,Pprev) 

        P=np.vstack((P,pnext))
        tstamp.append(tstamp[-1]+dt)
        
        Pprev=pnext

    sol={
            't' : np.array(tstamp),
            'P' : np.array(P),
    }

    return sol




def test_reset_kernel():

    #parameter setting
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
    x0=0.0 #initial
    xt=5.0 #target
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['n']=ncomm

    xgrid=np.arange(-10,10,0.05)
    nx=len(xgrid)
    y0=np.zeros(len(xgrid))
    ixi=np.searchsorted(xgrid,0)#-1
    y0[ixi]=1./(xgrid[1]-xgrid[0])

    i=10
    Rt=resetting_max_mat_t(i*dt,dt,xgrid,params) #K(x|x',tau)
    params['n']=1000
    R2t=resetting_max_mat_t(i*dt,dt,xgrid,params) #K(x|x',tau)

    for Rtx in Rt.T[::20]:
        plt.plot(xgrid,Rtx)
        #print('normality',np.sum(Rtx))
    for Rtx in R2t.T[::20]:
        plt.plot(xgrid,Rtx)
        #print('normality',np.sum(Rtx))

    #plt.vlines(xgrid[::10],0,0.1)
    plt.show()
    
    plt.matshow(Rt)
    plt.show()
    plt.matshow(R2t)
    plt.show()

    return

def test_fp():

    #parameter setting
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
    x0=0.0 #initial
    xt=5.0 #target
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['n']=ncomm

    dx=0.05
    xgrid=np.arange(-10,10+0.5*dx,dx)
    sol=get_pdf_evolution_reset_poisson(x0,tmax,dt,xgrid,params)
   
    '''

    import matplotlib.pyplot as plt
    for i,t in enumerate(range(nt)[::int(nt/10)]):
        plt.plot(xgrid,P[i])

    plt.show()
    '''
    return P

def test_fp_reset():
    import matplotlib.pyplot as plt

    #parameter setting
    mu=0.0
    r=1.0#0.0010
    s=2
    N0=1000
    ncomm=100
    tcycle=1#np.log(ncomm+1)/r

    deltat=0.01#/(r*N0)#0.01
    dt=deltat
    ncycle=15
    tend=tcycle*ncycle
    tmax=dt*500
    x0=0.0 #initial
    xt=10.0 #target
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['n']=ncomm

    dx=0.05
    xgrid=np.arange(-10,10+0.5*dx,dx)

    #sol2=get_pdf_evolution_FP(x0,tmax,dt,xgrid,params)

    #plt.plot(xgrid,sol2['P'][-1],label='w/o reset')
    for ncomm in [10]:#,14,16,18,20]:
        params['n']=ncomm

        sol=get_pdf_evolution_reset_poisson_v2(x0,tmax,dt,xgrid,params)
        print(sol)
    
        plt.plot(xgrid,sol['P'][-1],label='n=%d'%ncomm)
        plt.plot(xgrid,sol['Pr'][-1],label='n=%d'%ncomm)

    plt.xlabel('x')
    plt.ylabel('P(x)')
    plt.ylim(ymin=0,ymax=1)
    plt.legend()
    
    plt.show()

    for i in range(len(sol['t']))[::20]:
        plt.plot(xgrid,sol['P'][i],label='n=%d'%ncomm)
    plt.show()
        
    return 

def generate_data():
    import matplotlib.pyplot as plt

    #parameter setting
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
    tau=1#tcycle
    tmax=dt*1000
    x0=0.0 #initial
    xt=10.0 #target
    params={}
    params['th']=r
    params['D']=s
    params['x0']=mu
    params['N0']=N0
    params['tau']=tau#tcycle
    params['xt']=xt #target
    params['n']=ncomm
    import OrnUhl as OU
    params=OU.get_params()

    dx=0.05
    xgrid=np.arange(-20,20+0.5*dx,dx)

    #taus=np.arange(0,10,0.2)
    ncomms=[4,7,10,15,25,40,65,100,150,250,400,650,1000]
    rs=10**(np.arange(-2,2,0.1))
    
    #ncomms=[7]
    from tqdm import tqdm
    from tqdm.contrib.itertools import product
    #for tau in tqdm(taus,desc='tau'):#[12,14,16,18,20]:
    #for r,n in product(rs,ncomms,desc='r,n'):#[12,14,16,18,20]:
    for n in tqdm(ncomms,desc='n'):#[12,14,16,18,20]:
        params['n']=n
        for r in tqdm(rs,desc='r',leave=False):
            params['tau']=1/r+1e-16
            params['r']=r
            #params['th']=k
            #params['D']=D


            sol=get_pdf_evolution_reset_poisson_v2(x0,10,dt,xgrid,params)
    
            np.savetxt('dat/resetting_theory_poisson_r%.3f_n%d_k%s_D%s_last.txt'%(tau,params['r'],params['n'],params['th'],params['D']),sol['P'][-1])#np.vstack((tstamp2full,datset2full)))
            #with open('th_eff_fig2_fixn100_v2_x01.pkl','wb') as f:
            #    pickle.dump(sol,f)
        del sol

    return 

if __name__=='__main__':
    #test_fp()
    #test_fp_reset()
    #test_reset_kernel()

    generate_data()
