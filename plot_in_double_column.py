import matplotlib as mpl
mpl.RcParams({'font.size':9})

import matplotlib.pyplot as plt

cm=1./2.54 #inch to cm
cw=3+3/8. #column width in APS

fig,ax=plt.subplots(1,2,figsize=(cw,cw/2))

####### Write plot code here

fig.tight_layout()
plt.show()
