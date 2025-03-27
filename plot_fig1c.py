#preset factors for figure sizes
cm=1./2.54 #inch to cm
sizein={'inch':1,'cm':cm}
preset_width={'aps1c':3+3/8.,'aps1.5c':5+1/16.,'aps2c':6+6/8.,'screen':13} 
preset_fontsize={'aps1c':12,'aps1.5c':12,'aps2c':12,'screen':12} 

import matplotlib.pyplot as plt

display='aps1c'
unit='inch'
width=preset_width[display] * sizein[unit]
plt.rcParams.update({'font.size':preset_fontsize[display]})

fig,ax=plt.subplots(3,1,figsize=(width/2,width))

####### Write plot code here
import numpy as np
import scipy.stats as st
from scipy.interpolate import interp1d

n=10

xs=np.linspace(-5,5,100)
dx=np.diff(xs)[0]

pdf0=st.norm.pdf(xs)
cdf0=st.norm.cdf(xs)
#samps0=np.random.normal(size=n)
samps0=np.random.uniform(low=-2,high=2,size=n)

pdf1=n*np.power(cdf0,n-1)*pdf0
cdf1=np.cumsum(pdf1)*dx
samps1=max(samps0)#cdf1inv(np.random.random())


M,X=np.meshgrid(xs,xs)
Gs=st.norm.pdf(X,loc=M)
pdf2=np.dot(Gs,pdf1)*dx
cdf2=np.cumsum(pdf2)*dx
cdf2inv=interp1d(cdf2,xs,kind='linear', fill_value="extrapolate")
samps2=cdf2inv(np.random.random(n))


ax[2].plot(xs,pdf0,c='black')
ax[2].scatter(samps0,np.zeros(n),c='black',s=6)
ax[2].spines['top'].set_visible(False)
ax[2].spines['left'].set_visible(False)
ax[2].spines['right'].set_visible(False)
ax[2].set_xticks([0])
ax[2].set_yticks([])

ax[1].plot(xs,pdf1,c='black')
ax[1].scatter(samps1,np.zeros(1),c='black',s=6)
ax[1].spines['top'].set_visible(False)
ax[1].spines['left'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].set_xticks([])
ax[1].set_yticks([])

ax[0].plot(xs,pdf2,c='black')
ax[0].spines['top'].set_visible(False)
ax[0].spines['left'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].scatter(samps2,np.zeros(n),c='black',s=6)
ax[0].set_xticks([])
ax[0].set_yticks([])


fig.tight_layout()

name='figs/fig1c'
formatter='svg'
plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
