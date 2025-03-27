#preset factors for figure sizes
cm=1./2.54 #inch to cm
sizein={'inch':1,'cm':cm}
preset_width={'aps1c':3+3/8.,'aps1.5c':5+1/16.,'aps2c':6+6/8.,'screen':13} 
preset_fontsize={'aps1c':10,'aps1.5c':10,'aps2c':10,'screen':12} 

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider,Button

display='aps1c'
unit='inch'
width=preset_width[display] * sizein[unit]
plt.rcParams['figure.dpi'] = 300
plt.rcParams.update({'font.size':preset_fontsize[display],'font.family':'Times New Roman','mathtext.fontset':'cm'})
fig,ax=plt.subplots(1,2,figsize=(width,width/1.5))

ax[0].annotate(r'(a)',xy=(-0.30,1.05),xycoords='axes fraction')
ax[1].annotate(r'(b)',xy=(-0.15,1.05),xycoords='axes fraction')

####### Write plot code here
from SR_mean_theor import *
from OrnUhl import get_params
from scipy.integrate import simpson

#fig a
ncomm=10
datt=[]
theot=[]
taus=np.arange(0.2,10,0.2)
logtaus=np.arange(-2,1.1,0.1)
xtau=[]
xsttau=[]
params=get_params()
t0=0
tf=15
dt=0.01


dx=0.05
xgridex=np.arange(-20,20+0.5*dx,dx)
posxind=np.argwhere(xgridex>0)[:,0]

print('plot r')
Par=[]
cv2r=[]
#for tau in taus[2:]:#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
for logtau in np.arange(-2,1.1,0.1):#,desc='tau'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['tau']=10**(logtau)
    #datt.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    dat=np.loadtxt('dat/resetting_trajectory_poisson_logtau%s_g%d_D%s_k%s_last.txt'%(logtau,ncomm,params['D'],params['th']))#,datset2)#np.vstack((tstamp2full,datset2full)))
    print(dat.shape)
    x=np.mean(dat)
    x2=np.mean(dat**2)
    cv2r.append((x2)/x**2)
    Par.append(np.sum(dat>0)/len(dat))

print('plot n')
tau=1
params['tau']=tau
ncomms=[4,7,10,15,25,40,65,100,150,250,400,650,1000]
Pan=[]
cv2n=[]
for ncomm in ncomms:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    #datn.append(np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm)))
    dat=np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_last.txt'%(tau,ncomm))
    x=np.mean(dat)
    x2=np.mean(dat**2)
    cv2n.append(x2/x**2)
    Pan.append(np.sum(dat>0)/len(dat))


print('plot D')

PaD=[]
cv2D=[]
Ds=np.arange(0.1,4.1,0.1)
ncomm=10
params['n']=ncomm
for D in Ds:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['D']=D
    dat=np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_D%s_last.txt'%(tau,ncomm,D))
    x=np.mean(dat)
    x2=np.mean(dat**2)
    cv2D.append(x2/x**2)
    PaD.append(np.sum(dat>0)/len(dat))

print('plot k')

Pak=[]
cv2k=[]
ks=np.arange(0.1,4.1,0.1)
ncomm=10
D=2
params['D']=D
params['n']=ncomm
for k in ks:#,desc='ncomm'):#tqdm(np.arange(0,5,0.2),desc='tau'):
    params['th']=k
    dat=np.loadtxt('dat/resetting_trajectory_poisson_r%s_g%d_D%s_k%s_last.txt'%(tau,ncomm,D,k))
    x=np.mean(dat)
    x2=np.mean(dat**2)
    cv2k.append(x2/x**2)
    Pak.append(np.sum(dat>0)/len(dat))

cv2r=np.array(cv2r)
cv2n=np.array(cv2n)
cv2D=np.array(cv2D)
cv2k=np.array(cv2k)


#ax.scatter(cv2r-1,Par,s=2,label=r'varying $r$',c='C0')
#ax.scatter(cv2n-1,Pan,s=2,label=r'varying $n$',c='C1')
#ax.scatter(cv2D-1,PaD,s=2,label=r'varying $D$',c='C2')
#ax.scatter(cv2k-1,Pak,s=2,label=r'varying $k$',c='C3')

#plot using numerical theory
dx=0.05
xgrid=np.arange(-20,20+0.5*dx,dx)
xind=int(len(xgrid)/2)
params=get_params()
#ncomms=np.array([10,15,25,40,65,100,150,250,400,650,1000])
ncomms=np.array([10,100,1000])
rs=10**(np.arange(-2,2,0.1))
from tqdm import tqdm

sc=[]
rc=[]
scvs=[]
Pas=[]
lines=[]
for n in tqdm(ncomms,desc='n'):#[12,14,16,18,20]:
    datt=[]
    xst=[]
    xst2=[]
    Pa=[]
    params['n']=n
    for r in tqdm(rs,desc='r',leave=False):
        params['tau']=1/r+1e-16
        params['r']=r
            
        datt.append(np.loadtxt('dat/resetting_theory_poisson_r%.3f_n%d_k%s_D%s_last.txt'%(params['r'],params['n'],params['th'],params['D'])))#np.vstack((tstamp2full,datset2full)))
        #ax.plot(xgrid[:xind],datt[-1][:xind])
        #print('normtest',simpson(datt[-1],dx=dx))
        Pa.append(1-np.sum(datt[-1][:xind])*dx)
        xst.append(stationary_solution_v2(params))
        xst2.append(stationary_solution_2ndmoment(params))

    Pa=np.array(Pa)
    xst=np.array(xst)
    xst2=np.array(xst2)
    scv=(xst2-xst**2)/xst**2

    #plt.show()
    #ax.scatter(scv,Pa,s=2,label=r'varying $r$')
    ax[1].plot(rs,Pa,label=r'$n=%d$'%n)#,lw=0.5)#,s=2,label=r'varying $r$')
    ax[0].plot(scv,Pa,label=r'$n=%d$'%n)#,lw=0.5)#,s=2,label=r'varying $r$')
    #tgt=scv[np.argwhere(1-Pa<1e-4)[:,0]]
    tgt=rs[np.argwhere(1-Pa<1e-4)[:,0]]
    if len(tgt) == 0:
        print('empty')
        #sc.append(0)
        rc.append(0)
    else:
        rc.append(min(tgt))
        #sc.append(max(tgt))
   
    Pas.append(Pa)
    #scvs.append(scv)
#print(sc)
#plt.show()
#sc=np.array(sc)
rc=np.array(rc)
print(rc)
Pas=np.array(Pas)
#scvs=np.array(scvs)
#plt.xscale('log')
ax[1].set_xlabel(r'$r$')
ax[0].set_xlabel(r'$\sigma_\zeta^2/\langle\zeta\rangle^2_s$')
ax[0].set_ylabel(r'$P_a$')
ax[1].set_xscale('log')
ax[0].set_xscale('log')
#ax.set_yscale('log')
ax[0].set_yticks([0.5,0.6,0.7,0.8,0.9,1],labels=[0.5,0.6,0.7,0.8,0.9,1])
ax[1].set_yticks([0.5,0.6,0.7,0.8,0.9,1],labels=[])
ax[0].legend(frameon=False,handlelength=0.5)
#ax[0].annotate(r'$n=10$',xy=(0.1,0.1),xycoords='axes fraction',color='C0')
#ax[0].annotate(r'$n=100$',xy=(0.1,0.1),xycoords='axes fraction',color='C1')
#ax[0].annotate(r'$n=1000$',xy=(0.1,0.1),xycoords='axes fraction',color='C2')
#ax.vlines(sc[-1],0.5,1)
#ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
ax[1].set_ylim(ymin=0.5,ymax=1)
ax[0].set_ylim(ymin=0.5,ymax=1)
fig.tight_layout()
#plt.show()
name='figs/fig4_v3'

formatter='svg'
plt.savefig(name+'.'+formatter,dpi=300,bbox_inches='tight',format=formatter,transparent=True)
plt.show()
exit()
sccands=[0]#sc[-1]*(np.arange(0.5,1,0.01))
xN=1/np.log(ncomms)

f=lambda x,a,b,c: a*x**b+c
flin=lambda x,a,b: b*x+a
from scipy.optimize import curve_fit
os=5
P,_=curve_fit(f, xN, rc,p0=[0.1,0.1,0.1])
#P,_=curve_fit(flin,xN,rc,p0=[0.1,0.1])

print(P)

ax.plot(np.arange(0.05,max(xN),0.01),f(np.arange(0.05,max(xN),0.01),P[0],P[1],P[2]))
#ax.plot(np.arange(0,max(xN),0.01),np.exp(flin(np.arange(0,max(xN),0.01),P[0],P[1],P[2]))+os)
#ax.plot(np.arange(0,max(xN),0.01),flin(np.arange(0,max(xN),0.01),P[0],P[1]))
ax.plot(xN,rc)

plt.show()

#exit()
fig.subplots_adjust(left=.25, bottom=.25)

axa = fig.add_axes([0.25, 0.1, 0.65, 0.03])
a_slider = Slider(
                ax=axa,
                label='a',
                valmin=-3,
                valmax=3,
                valinit=0
            )
axb = fig.add_axes([0.25, 0.0, 0.65, 0.03])
b_slider = Slider(
                ax=axb,
                label='b',
                valmin=-3,
                valmax=3,
                valinit=0
            )

#fig,ax=plt.subplots(1,1,figsize=(width,width/1.5))
scrit=sc[-1]*0.95 #0.95 times of last value
print(scrit)
a=0.1
b=0.1

def fnc(x):
    return np.log(1+x)

#initial plot
lines=[]
for i,n in enumerate(ncomms):#,desc='n'):#[12,14,16,18,20]:
   l,=ax.plot(fnc(scvs[i]-scrit),Pas[i]-1,lw=0.5)
   lines.append(l)
ax.set_xscale('log')

sc=[]
def update(val):
    for i,n in enumerate(ncomms):
        lines[i].set_xdata(fnc((scvs[i]-scrit)*np.power(np.log(n),b_slider.val)))
        lines[i].set_ydata((Pas[i]-1)*np.power(np.log(n),a_slider.val))
    #ax.set_xlim(xmax=max((scvs-scrit)*np.power(np.log(n),b_slider.val)))
    #ax.set_ylim(ymin=min(Pas-1)*np.power(np.log(n),a_slier.val))
    fig.canvas.draw_idle()

# register the update function with each slider
a_slider.on_changed(update)
b_slider.on_changed(update)

#ax.set_yscale('log')
plt.show()

