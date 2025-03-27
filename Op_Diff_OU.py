###
# Differential terms in OU process 
###

import numpy as np
import scipy as sc
import scipy.special as spc
import scipy.stats as st
import matplotlib.pyplot as plt
from tqdm import tqdm

def Op_drift_mat(xgrid,params,boundary='open'):
    if boundary=='periodic':
        return Op_drift_mat_p(xgrid,params)
    elif boundary=='open':
        return Op_drift_mat_o(xgrid,params)

def Op_diffusion_mat(xgrid,params,boundary='open'):
    if boundary=='periodic':
        return Op_diffusion_mat_p(xgrid,params)
    elif boundary=='open':
        return Op_diffusion_mat_o(xgrid,params)


#open
def Op_drift_mat_o(xgrid,params):
    # OpDx = d/dx[x *]
    #return Operator with csr sparse matrix format
    # Using 5 point stencil

    #generate sparse matrix in COO format
    r=params['th']
    nx=len(xgrid)
    h=xgrid[1]-xgrid[0]
    OpD_lil=sc.sparse.lil_matrix((nx,nx))
   
    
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

#open boundary
def Op_diffusion_mat_o(xgrid,params):
    # OpD2 = d2/dx2
    #return Operator with csr sparse matrix format

    #generate sparse matrix in COO format
    D=params['D']/params['n']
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

#periodic boundary
def Op_diffusion_mat_p(xgrid,params):
    # OpD2 = d2/dx2
    #return Operator with csr sparse matrix format

    #generate sparse matrix in COO format
    D=params['D']/params['n']
    nx=len(xgrid)
    h=xgrid[1]-xgrid[0]
    h=h**2
    OpD_lil=sc.sparse.lil_matrix((nx,nx))
   
    for ix,_ in enumerate(xgrid):
        # find loc in x
        OpD_lil[ix,ix-2]=-1/12./h*D
        OpD_lil[ix,ix-1]=16/12./h*D
        OpD_lil[ix,ix]=-30/12./h*D
        OpD_lil[ix,(ix+1)%nx]=16/12./h*D
        OpD_lil[ix,(ix+2)%nx]=-1/12./h*D

    #Convert to CSR
    OpD2 = OpD_lil.tocsr()

    return OpD2

def Op_drift_mat_p(xgrid,params):
    # OpDx = d/dx[x *]
    #return Operator with csr sparse matrix format
    # Using 5 point stencil

    #generate sparse matrix in COO format
    r=params['th']
    nx=len(xgrid)
    h=xgrid[1]-xgrid[0]
    OpD_lil=sc.sparse.lil_matrix((nx,nx))
   
    
    for ix,_ in enumerate(xgrid):
        #central
        OpD_lil[ix,ix-2]=1/12./h*xgrid[ix-2]*r
        OpD_lil[ix,ix-1]=-8/12./h*xgrid[ix-1]*r
        OpD_lil[ix,(ix+1)%nx]=8/12./h*xgrid[(ix+1)%nx]*r
        OpD_lil[ix,(ix+2)%nx]=-1/12./h*xgrid[(ix+2)%nx]*r

    #Convert to CSR
    OpDx = OpD_lil.tocsr()

    return OpDx
