###
# Resetting operators 
###


import numpy as np
import scipy as sc
import scipy.special as spc
import scipy.stats as st
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

warnings.filterwarnings('error',category=RuntimeWarning)

def fast_gumbel_r_pdf(x,loc,scale):
    # Gumbel distribution for safe exponenciation
    # customized routine based on scipy.stats.rv_continue.pdf
    # filter |x|>30 for too small or too large, which could be replaced by additional epsilon factor 

    z=(x-loc)/(scale+1e-16) # Nan prevent

    pdfz=np.empty_like(z)
    mask_zero=(z>34) | (z<=3.6)

    pdfz[mask_zero]=0

    mask_eval=~mask_zero
    zz=z[mask_eval]
    pdfz[mask_eval]=np.exp(-zz-np.exp(-zz))

    #pdfz=np.where( (z<=30) & (z>=-3.6), np.exp(-z-np.exp(-z))/(scale+1e-16),0) # now confined between 0 to exp(30) ~ 10^14
    #pdfz=np.where( (z<=34) & (z>=-3.6), np.exp(-z-np.exp(-z))/(scale+1e-16),0) # now confined between 0 to exp(30) ~ 10^14
    #expz=np.where(z>30, 0, np.where(z<-30,np.exp(30),np.exp(-z)))
    #logpdf=z+expz
    #pdfz=np.where(logpdf>30, 0, np.where(logpdf<-30,np.exp(30),np.exp(-logpdf)/(scale+1e-16))) # now confined between 0 to exp(30) ~ 10^14

    #print(z[np.where(np.isnan(pdfz))[0][0]])
    return pdfz


def Op_resetting_mat(tmax,k,xgrid,params,logeps=30,memmax=5000000,onfly=False):
    # eps is a boundary to deterimine no-resetting region with approximatly exp(-eps)<1e-16
    #k is time step size
    #memmax=10000000 : 16GB
    #return Resetting kernal operator in tensor form. 
    #time steps will be taken upto the all factors in exponential will be resonalble enough, so collec x<30 for e^x

    theta = params['th']
    tau = params['tau'] # 1/r= : mean resetting time
    n = params['n']
    D = params['D']
    r = 1./tau
    h=xgrid[1]-xgrid[0]
    nx=len(xgrid)

    nmax=int(tmax/k)
    
    n=0
    R=[]
    R2=[]
    nx=len(xgrid)
    '''    
    if onfly==False:
        #estimate memory size first
        estn=np.min(int(logeps/k),nmax)
        estmem=nx**2*estn
        onfly=True if estmem>memmax else False
    '''
    while k*n<logeps or n<=nmax: 
        #Rt=resetting_gauss_mat_t_land(n*k,k,xgrid,params)#,onfly=onfly)
        #Rt=resetting_max_mat_t_land(n*k,k,xgrid,params)#,onfly=onfly)
        Rt=resetting_Gumbel_mat_t_land(n*k,k,xgrid,params)#,onfly=onfly)

        R.append(Rt)#*(r*np.exp(-r*(n)*k)))
        n=n+1
         
    return R#np.array(R)

def resetting_max_mat_t(t,dt,xgrid,params,onfly=False):
    if onfly==False:
        return resetting_max_mat2_t_land(t,dt,xgrid,params)


def resetting_Gumbel_mat_t_land(t,dt,xgrid,params):
    # generate K(x|x';tau)-G(x|x';tau) in x grid
    theta = params['th']
    tau = params['tau'] # 1/r= : mean resetting time
    n = params['n']
    D = params['D']
    r = 1/tau
    h=xgrid[1]-xgrid[0]
    nx=len(xgrid)
    
    if t==0:
        return np.eye(nx)/h
   
    # shift/scale factor for Gumbel distribution
    #bn=np.sqrt(2*np.log(n)-np.log(np.log(n))-np.log(4*np.pi))
    bn=st.norm().ppf(1.-1./n)
    an=1./bn

    mu=xgrid*(np.exp(-t*theta)) # Mean of OU process
    sig=np.sqrt(D/theta*(1.0-np.exp(-2*theta*t))) # std of OU process
    #print(n,an,bn,sig)
   
    M,X=np.meshgrid(mu+sig*bn,xgrid)
    
    #K=st.gumbel_r.pdf(X,M,sig*an)
    K=fast_gumbel_r_pdf(X,M,sig*an)
    SpK=sc.sparse.csr_matrix(K)
    #for i in range(len(K.T)):
        #sumK=np.sum(K[:,i])
        #K[:,i]=K[:,i]/h # Normalized due to boundary
        #K[:,i]=K[:,i]/np.sum(K[:,i])/h # Normalized due to boundary

    return SpK

def resetting_max_mat_t_land(t,dt,xgrid,params):
    # generate K(x|x';tau)-G(x|x';tau) in x grid
    theta = params['th']
    tau = params['tau'] # 1/r= : mean resetting time
    n = params['n']
    D = params['D']
    r = 1/tau
    h=xgrid[1]-xgrid[0]
    nx=len(xgrid)
    
    if t==0:
        return np.eye(nx)/h
   
    mu=xgrid*(np.exp(-t*theta)) # Mean of OU process
    sig=np.sqrt(D/theta*(1.0-np.exp(-2*theta*t))) # std of OU process
    #print(n,an,bn,sig)
   
    M,X=np.meshgrid(mu,xgrid)
   
    #get pdf and cdf 
    pdf=st.norm.pdf(X,loc=M,scale=sig)
    cdf=st.norm.cdf(X,loc=M,scale=sig)

    K=n*np.power(cdf,n-1)*pdf
    K=np.where(K>1e-8,K,0)
    
    SpK=sc.sparse.csr_matrix(K)
    #for i in range(len(K.T)):
        #sumK=np.sum(K[:,i])
        #K[:,i]=K[:,i]/h # Normalized due to boundary
        #K[:,i]=K[:,i]/np.sum(K[:,i])/h # Normalized due to boundary

    return SpK

def resetting_gauss_mat_t_land(t,dt,xgrid,params):
    # generate K(x|x';tau)-G(x|x';tau) in x grid
    theta = params['th']
    tau = params['tau'] # 1/r= : mean resetting time
    n = params['n']
    D = params['D']
    r = 1/tau
    h=xgrid[1]-xgrid[0]
    nx=len(xgrid)
    
    if t==0:
        return np.eye(nx)/h
   
    mu=xgrid*(np.exp(-t*theta)) # Mean of OU process
    sig=np.sqrt(D/theta*(1.0-np.exp(-2*theta*t))) # std of OU process
    #print(n,an,bn,sig)
   
    M,X=np.meshgrid(mu+theta*t,xgrid)
   
    #get pdf and cdf 
    pdf=st.norm.pdf(X,loc=M,scale=sig)

    pdf=np.where(pdf>1e-8,pdf,0)
    
    SpK=sc.sparse.csr_matrix(pdf)
    #for i in range(len(K.T)):
        #sumK=np.sum(K[:,i])
        #K[:,i]=K[:,i]/h # Normalized due to boundary
        #K[:,i]=K[:,i]/np.sum(K[:,i])/h # Normalized due to boundary

    return SpK

def resetting_prop_mat_t(t,dt,xgrid,params):
    # generate G(x|x';tau) in x grid
    theta = params['th']
    tau = params['tau'] # 1/r= : mean resetting time
    n = params['n']
    D = params['D']
    r = 1/tau
    h=xgrid[1]-xgrid[0]
    nx=len(xgrid)
   
    mu=xgrid*(np.exp(-t*theta)) # Mean of OU process
    sig=np.sqrt(D/n/theta*(1.0-np.exp(-2*theta*t))) # std of OU process
   
    # G
    Mu,GX=np.meshgrid(mu,xgrid)
    G=st.norm.pdf(GX,Mu,sig)
    #normalization
    for i in range(len(G.T)):
        G[:,i]=G[:,i]/np.sum(G[:,i])/h
        
    return G
  
