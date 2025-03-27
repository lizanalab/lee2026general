import numpy as np
import scipy as sc
import scipy.stats as st
import scipy.special as sp

def integrand(tau,t,params):
    theta=params['th']
    r=1./params['tau']
    
    f1=np.exp(-(theta+r)*tau)
    f2=np.cosh(r*t)
    f3=np.exp(-r*(t-tau))*np.sqrt(1-np.exp(-2*theta*(t-tau)))

    return f1*f2*f3

def get_integrands(t0,tf,dt,params):
    ts=np.arange(t0,tf+0.5*dt,dt)
    ints=integrand(ts,tf,params)
    return ints

def integral(t0,tf,dt,params):
    
    theta=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']

    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=r*r*(bn+np.euler_gamma*an)*np.sqrt(D/theta)

    integrands=get_integrands(t0,tf,dt,params)
    
    riemann=(np.sum(integrands)-0.5*integrands[0]-0.5*integrands[-1])*dt

    return riemann*const
    
def stationary_solution(params):

    theta=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']
    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=(bn+np.euler_gamma*an)*np.sqrt(D/theta)

    numer=(theta+r)*r*r*sp.gamma(0.5*r/theta)*np.sqrt(np.pi)
    denom=((theta+r)**2-r**2)*4*theta*sp.gamma(0.5*r/theta+1.5)


    return numer*const/denom


def stationary_solution_v2(params):

    theta=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']
    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=(bn+np.euler_gamma*an)*np.sqrt(D/theta)

    #xs=r**2/theta**2/4*const*np.sqrt(0.5*np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)
    xs=r**2/2./theta/(theta+r)*const*sp.beta(0.5,r/2./theta)
    #xs=r*(r+2*theta)/8/theta**2*const*np.sqrt(np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)

    return xs
def stationary_solution_2ndmoment(params):

    k=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']
    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=(bn+np.euler_gamma*an)*np.sqrt(D/k)

    t1=2*D/n/(r+2*k)
    t2=D*r/k/(r+2*k)*(np.pi**2*an**2/6.+(bn+np.euler_gamma*an)**2)
    t3_1=D*r/k/(r+2*k)*(bn+np.euler_gamma*an)**2*r**2/4./k**2
    t3_2=sp.beta(0.5,r/2./k)*sp.beta(0.5,0.5+r/2./k)
    #xs=r**2/theta**2/4*const*np.sqrt(0.5*np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)
    #xs=r*(r+2*theta)/8/theta**2*const*np.sqrt(np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)

    return t1+t2+t3_1*t3_2
def stationary_resetting(params):

    theta=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']
    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=(bn+np.euler_gamma*an)*np.sqrt(D/theta)

    #xs=r**2/theta**2/4*const*np.sqrt(0.5*np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)
    xs=r/2./theta*const*sp.beta(0.5,r/2./theta)
    #xs=r*(r+2*theta)/8/theta**2*const*np.sqrt(np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)

    return xs

def stationary_solution_v2man(params):

    theta=params['th']
    r=1./params['tau']
    D=params['D']
    n=params['n']
    bn=st.norm().ppf(1.-1./n)
    an=1./bn
    const=(bn+np.euler_gamma*an)*np.sqrt(2*D/theta)

    xs=r**2/theta**2/4*const*np.sqrt(0.5*np.pi)*sp.gamma(0.5*r/theta)/sp.gamma(0.5*r/theta+1.5)

    return xs

def run():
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
    params['mu']=mu
    params['N0']=N0
    params['tau']=tcycle
    params['xt']=xt #target
    params['n']=ncomm

    import matplotlib.pyplot as plt

    t0=0
    tf=15
    dt=0.01
    ts=np.arange(t0,tf+0.5*dt,dt)
    xt=[0]
    for i in ts[1:]: 
        xt.append(integral(t0,i,dt,params))

    plt.plot(ts,xt)
    plt.show()

    taus=np.arange(0.2,10,0.2)
    xtau=[]
    xsttau=[]
    for tau in taus:
        params['tau']=tau

        xtau.append(integral(t0,tf,dt,params))
        xsttau.append(stationary_solution(params))

    plt.plot(taus,xtau)
    plt.plot(taus,xsttau)
    plt.show()
    
    ns=[4,7,10,15,25,40,65,100,150,250,400,650,1000]
    xn=[]
    xstn=[]
    params['tau']=1#tcycle
    for n in ns:
        params['n']=n

        xn.append(integral(t0,tf,dt,params))
        xstn.append(stationary_solution(params))

    plt.plot(ns,xn)
    plt.plot(ns,xstn)
    plt.show()
    

if __name__=='__main__':
    run()
