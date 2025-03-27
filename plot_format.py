#preset factors for figure sizes
cm=1./2.54 #inch to cm
sizein={'inch':1,'cm':cm}
preset_width={'aps1c':3+3/8.,'aps1.5c':5+1/16.,'aps2c':6+6/8.,'screen':13} 
preset_fontsize={'aps1c':10,'aps1.5c':10,'aps2c':10,'screen':12} 

import matplotlib.pyplot as plt

display='aps1c'
unit='inch'
width=preset_width[display] * sizein[unit]
plt.rcParams.update({'font.size':preset_fontsize[display]})

fig,ax=plt.subplots(1,2,figsize=(width,width))

####### Write plot code here

fig.tight_layout()

name='name'
formatter='png'
plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter)
plt.show()
