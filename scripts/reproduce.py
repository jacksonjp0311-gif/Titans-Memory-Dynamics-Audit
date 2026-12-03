"""Generate all diagnostic numerical results and figures without network access."""
from pathlib import Path
import sys, json, csv, platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dynamics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fractions import Fraction as F

ROOT=Path(__file__).resolve().parents[1]

def main():
    results=ROOT/'results'; figures=ROOT/'figures'
    results.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    reset=[{'prior':i,'next':float(step(F(i),F(0),F(1),F(0),F(1,4),lambda x:2*x)[0])} for i in [-2,-1,0,1,2]]
    seq,_=trajectory(F(0),[F(0)]*8,[F(1,4)]*8,lambda m,i:2*(m-1))
    frozen,_=trajectory(F(0),[F(0)]*8,[F(1,4)]*8,lambda m,i:2*(m-1),chunk_size=2)
    roots=np.linalg.eigvals(transition(.9,.5,.9))
    assert np.max(np.abs(roots.imag)) < 1e-12
    eig=np.sort(roots.real).tolist()
    report={'schema':'titans-audit-results-v1','reset':reset,'chunk':{'sequential':[str(x) for x in seq],'frozen_b2':[str(x) for x in frozen]},'stability':{'alpha':.9,'eta':.5,'theta':.9,'h':2,'eigenvalues':eig,'jury_margins':jury(.9,.5,.9).tolist(),'half_loss_radius':float(max(abs(np.linalg.eigvals(transition(.9,.5,.9,h=1)))))}}
    (results/'examples.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    rows=[]
    histories={}
    for h in [1.,2.]:
        z=np.array([1.,0.]); hist=[]
        A=transition(.9,.5,.9,h)
        for t in range(61):
            rows.append([t,h,*z]); hist.append(np.linalg.norm(z)); z=A@z
        histories[h]=hist
    with (results/'stability_trajectories.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['step','curvature','memory','momentum']); w.writerows(rows)
    grid=[]
    for alpha in np.linspace(0,1,41):
        for theta in np.linspace(0,1.2,49):
            grid.append([float(alpha),float(theta),.5,float(max(abs(np.linalg.eigvals(transition(alpha,.5,theta))))),*jury(alpha,.5,theta).tolist()])
    with (results/'stability_grid.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['alpha','theta','eta','spectral_radius','jury_1','jury_2','jury_3']);w.writerows(grid)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    axs[0].plot([x['prior'] for x in reset],[x['next'] for x in reset],'o-',color='#b14b40',label='decay + gradient')
    axs[0].axhline(0,color='#167875',ls='--',label='explicit zero reset')
    axs[0].set(xlabel='Prior memory',ylabel='Next memory',title='A | Old-state dependence');axs[0].legend(fontsize=8)
    axs[1].plot(range(9),list(map(float,seq)),'o-',label='sequential')
    axs[1].plot(range(9),list(map(float,frozen)),'s--',label='frozen, b=2')
    axs[1].set(xlabel='Update',ylabel='Memory',title='B | Distinct trajectories');axs[1].legend(fontsize=8)
    for h,hist in histories.items():axs[2].semilogy(range(61),hist,label=f'curvature h={h:g}')
    axs[2].set(xlabel='Update',ylabel='State norm',title='C | Loss convention matters');axs[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(figures/'diagnostics.png',dpi=180);fig.savefig(figures/'diagnostics.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    data=np.array(grid); im=ax.scatter(data[:,0],data[:,1],c=data[:,3],s=12,vmin=0,vmax=1.5,cmap='viridis')
    x=np.linspace(0,1,100);ax.plot(x,(2-x)*1.5/2,color='#be3b32',label='strict stability boundary')
    ax.set(xlabel='Forgetting alpha',ylabel='Step theta',title='Quadratic subsystem: eta=0.5, curvature=2')
    fig.colorbar(im,ax=ax,label='Spectral radius');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figures/'stability_boundary.png',dpi=180);plt.close(fig)
    import reportlab, fitz
    env={'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'matplotlib':matplotlib.__version__,'reportlab':reportlab.Version,'pymupdf':fitz.VersionBind}
    (results/'environment.json').write_text(json.dumps(env,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
