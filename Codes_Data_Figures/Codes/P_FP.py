import numpy as np
import scipy as sc
import scipy.special as sp
import scipy.stats as st
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os
#----------
def Gumbel_pdf_safe(x, mu, beta):
    z = (x - mu) / beta
    z_clipped = np.clip(z, -700, 700)  # prevent overflow in exp

    # compute exp(-z) safely
    ez = np.exp(-z_clipped)
    pdf = np.exp(-z_clipped - ez) / beta

    return pdf
#----------
def Op_drift_mat(xgrid,params):
	# OpDx = d/dx[x *]
	#return Operator with csr sparse matrix format
	# Using 5 point stencil

	#generate sparse matrix in COO format
	r=params['th']
	nx=len(xgrid)
	h=xgrid[1]-xgrid[0]
	OpD_lil=sc.sparse.lil_matrix((nx,nx))
	#----	
	for ix,_ in enumerate(xgrid):
		# find loc in x
		if ix < 2 : #first two
			#forward
			OpD_lil[ix,ix]=-25/12./h*xgrid[ix]*r
			OpD_lil[ix,ix+1]=48/12./h*xgrid[ix+1]*r
			OpD_lil[ix,ix+2]=-36/12./h*xgrid[ix+2]*r
			OpD_lil[ix,ix+3]=16/12./h*xgrid[ix+3]*r
			OpD_lil[ix,ix+4]=-3/12./h*xgrid[ix+4]*r

		elif ix > nx-3: # Last two
			#backward
			OpD_lil[ix,ix]=25/12./h*xgrid[ix]*r
			OpD_lil[ix,ix-1]=-48/12./h*xgrid[ix-1]*r
			OpD_lil[ix,ix-2]=36/12./h*xgrid[ix-2]*r
			OpD_lil[ix,ix-3]=-16/12./h*xgrid[ix-3]*r
			OpD_lil[ix,ix-4]=3/12./h*xgrid[ix-4]*r
		else:
			#central
			OpD_lil[ix,ix-2]=1/12./h*xgrid[ix-2]*r
			OpD_lil[ix,ix-1]=-8/12./h*xgrid[ix-1]*r
			OpD_lil[ix,ix+1]=8/12./h*xgrid[ix+1]*r
			OpD_lil[ix,ix+2]=-1/12./h*xgrid[ix+2]*r

	#Convert to CSR
	OpDx = OpD_lil.tocsr()

	return OpDx
#----------
def Op_diffusion_mat(xgrid,params):
	# OpD2 = d2/dx2
	#return Operator with csr sparse matrix format

	#generate sparse matrix in COO format
	D=params['D']/(params['n']+0.)
	nx=len(xgrid)
	h=xgrid[1]-xgrid[0]
	h=h**2
	OpD_lil=sc.sparse.lil_matrix((nx,nx))
   
	for ix,_ in enumerate(xgrid):
		# find loc in x
		if ix < 2 : #first two
			#forward
			OpD_lil[ix,ix]=-15/4./h*D
			OpD_lil[ix,ix+1]=-77/6./h*D
			OpD_lil[ix,ix+2]=107/6./h*D
			OpD_lil[ix,ix+3]=-13./h*D
			OpD_lil[ix,ix+4]=61/12./h*D
			OpD_lil[ix,ix+5]=-5/6./h*D

		elif ix > nx-3: # Last two
			#backward
			OpD_lil[ix,ix]=-15/4./h*D
			OpD_lil[ix,ix-1]=-77/6./h*D
			OpD_lil[ix,ix-2]=107/6./h*D
			OpD_lil[ix,ix-3]=-13./h*D
			OpD_lil[ix,ix-4]=61/12./h*D
			OpD_lil[ix,ix-5]=-5/6./h*D
		
		else:
			#central
			OpD_lil[ix,ix-2]=-1/12./h*D
			OpD_lil[ix,ix-1]=16/12./h*D
			OpD_lil[ix,ix]=-30/12./h*D
			OpD_lil[ix,ix+1]=16/12./h*D
			OpD_lil[ix,ix+2]=-1/12./h*D

	#Convert to CSR
	OpD2 = OpD_lil.tocsr()

	return OpD2
#----------
def resetting_Gumbel_mat_t_land(t,dt,xgrid,params):
	# generate K(x|x';tau)-G(x|x';tau) in x grid
	k = params['th']
	tau = params['tau'] # 1/r= : mean resetting time
	n = params['n']
	D = params['D']
	r = params['r']
	h=xgrid[1]-xgrid[0]
	nx=len(xgrid)
	
	if t==0:
		return np.eye(nx)/h
   
	# shift/scale factor for Gumbel distribution
	bn=st.norm().ppf(1.-1./n)
	an=1./bn

	mu = xgrid*(np.exp(-t*k)) # Mean of OU process
	sig = np.sqrt(D/k*(1.0 - np.exp(-2.*k*t))) # std of OU process
   
	M, X = np.meshgrid(mu+sig*bn, xgrid)
	#----
	K = Gumbel_pdf_safe(X, M, sig*an)
	SpK=sc.sparse.csr_matrix(K)

	return SpK
#----------
def Op_resetting_mat(tmax,k,xgrid,params,onfly=False):
	# eps is a boundary to deterimine no-resetting region with approximatly exp(-eps)<1e-16
	#k is time step size
	#return Resetting kernal operator in tensor form. 
	#time steps will be taken upto the all factors in exponential will be resonalble enough, so collec x<threshold for e^x

	theta = params['th']
	tau = params['tau'] # 1/r= : mean resetting time
	n = params['n']
	D = params['D']
	r = params['r']
	h=xgrid[1]-xgrid[0]
	nx=len(xgrid)

	nmax=int(tmax/k)
	
	n=0
	R=[]
	R2=[]
	nx=len(xgrid)

	while n <= nmax: 
		Rt = resetting_Gumbel_mat_t_land(n*k,k,xgrid,params)
		R.append(Rt)
		n=n+1
		 
	return R
#----------
def get_pdf_evolution_reset_poisson(x0,tmax,dt,xgrid,params):
	#support only regular grid, recommand odd in len(xgrid)
	#x0 is a single value, so the distribution is peak at the closet interval
	#No resetting
	tau=params['tau']
	r=params['r']

	nx=len(xgrid)
	dx=np.diff(xgrid)[0] 
	y0=np.zeros(len(xgrid))
	ixi=np.searchsorted(xgrid,x0)#-1
	y0[ixi]= 1./(xgrid[1]-xgrid[0])
	r0=np.copy(y0)

	diag=sc.sparse.csr_matrix(sc.sparse.eye(nx))
	OpDx=Op_drift_mat(xgrid,params)
	OpD2=Op_diffusion_mat(xgrid,params)

	OpFP=OpDx+OpD2
	OpL=diag-dt*OpFP

	OpRi = Op_resetting_mat(tmax,dt,xgrid,params) # Reset kernel tensor K(x|x',\tau)
	OpRo = r*sc.sparse.csr_matrix(sc.sparse.eye(nx)) # reset out

	#-----
	simpx=(np.arange(nx)%2)*2+2 # Kernel for x' integraion using simpson 1/2 rule
	simpx[0]=1
	simpx[-1]=1
	
	P=np.array([y0])
	Pr=np.array([r0])

	Pprev=y0
	Prprev=r0
	RPprev=np.zeros(len(y0)) #now, reset probability
	first=True
	
	nt=int(tmax/dt)

	first=True

	for i in range(nt):
		Prprev=np.zeros(len(y0)) 
		prev=np.zeros(len(y0)) 
		if first: # only one resetting coule be happend, so Ky0 is the distribution
			
			tmpKPrprev=OpRi[0].dot(Pr[-1])*0.5*dx
			tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[0][:,1:-1].dot(Pr[-1,1:-1])) #integral in x' using midpoint rule
			normality=np.sum(tmpKPrprev[:-1])*dx
			
			Pr=np.vstack((Pr,tmpKPrprev))#/normality)) #keep normality by hand
			
			first=False

		else: #over Tau 
			tmpKPrprevs=[] #for explicite part 
			for j in range(min(i+1,len(OpRi))): #index n' for tau, 0...n-1
					
				#x integration
				tmpKPrprev=OpRi[j].dot(Pr[-j-1])*0.5*dx
				tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[j][:,1:-1].dot(Pr[-j-1,1:-1])) #integral in x' using midpoint rule
					
				normality=np.sum(tmpKPrprev[:-1])*dx
				tmpKPrprevs.append(tmpKPrprev*np.exp(-dt*j/tau)/tau) #times Phi[n']
	
			#tau integration
			#integral in tau using trapezoidal rule on Phi[n']KP[n',j]  
			KPrprev=0.5*(tmpKPrprevs[0]+tmpKPrprevs[-1])+ (np.sum(tmpKPrprevs[1:-1],axis=0) if i>1 else 0)
			KPrprev=KPrprev*dt  
   
			# 'bare resetting' term
			tmpKPrprev=OpRi[i].dot(Pr[-i-1])*0.5*dx
			tmpKPrprev=tmpKPrprev+(0.5*dx*OpRi[j][:,1:-1].dot(Pr[-j-1,1:-1])) #integral in x' using midpoint rule
			KPrprev=KPrprev+tmpKPrprev*np.exp(-dt*i/tau)
			
			# now it is same with Pr(x,t+dt)=int_0..t+dt dtau int dx K(x,x',tau)Pr[x',t+dt-tau]
			#check normality of Pr
			normality=np.sum(KPrprev[:-1])*dx
			Pr=np.vstack((Pr,KPrprev))

	#ODE part
	RPprev=np.zeros(len(y0))
	first=True

	for i in range(nt):
		if not first: 
			RPprev=Pr[i]/tau-OpRo.dot(Pprev)
		#normality test
		rhs=Pprev+dt*RPprev #For Implicite part
		pnext=sc.sparse.linalg.spsolve(OpL,rhs) 
		normnext=np.sum(pnext[:-1])*dx
   
		P=np.vstack((P,pnext/normnext))

		Pprev=pnext
		first=False

	sol={
			'P' : np.array(P)
	}
	return sol

#----------
def generate_data(N):
	#parameter setting
	N = int(sys.argv[1])

	path = f"./Dist_N{N:d}"
	if os.path.isdir(path) == False:
		os.mkdir(path)

	mu=0.0 #Potential Center
	dt=0.010
	tmax=dt*1500
	x0=1.0 #Initial

	k=1.0
	D=2.0
	
	params={}
	params['n'] = N
	params['th'] = k
	params['D'] = D
	params['x0'] = mu #center of potential

	dx = 0.050
	xgrid = np.arange(-10,30+0.5*dx, dx)
	if N == 10000:
		dx = 0.04
		xgrid = np.arange(-16,48+0.5*dx, dx)
	xind=int(len(xgrid)/4.)

	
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


	for r in tqdm(rs, desc='r',leave=False):
		params['r']=r
		params['tau']=1./r

		sol = get_pdf_evolution_reset_poisson(x0,tmax,dt,xgrid,params)
		P = sol['P'][-1]
		np.savetxt(f'./Dist_N{N:d}/P_FP_r{r:.6e}_N{N:d}.txt', P)

	del sol
	return 

#----------
if __name__=='__main__':
	generate_data()
