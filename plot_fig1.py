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

fig,ax=plt.subplots(2,1,figsize=(width/2,width))

####### Write plot code here
import numpy as np
import scipy.stats as st
from scipy.interpolate import interp1d

xs=np.linspace(-3,3,100)
dx=np.diff(xs)[0]
y=0.5*xs**2

ax[0].plot(xs,y,c='black')
ax[0].vlines(0,0,max(y),colors='black')
ax[0].spines['top'].set_visible(False)
ax[0].spines['left'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].scatter(2.5,0.5*2.5**2+1,c='black',s=16)
ax[0].set_ylim(ymin=0)
ax[0].set_xticks([0])
ax[0].set_yticks([])

ax[1].axis('off')

fig.tight_layout()

name='figs/fig1a'
formatter='svg'
plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
