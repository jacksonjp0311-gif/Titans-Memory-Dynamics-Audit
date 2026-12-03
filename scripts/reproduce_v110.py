"""Deterministic synthetic chunk sweeps and exact certificates; no network."""
from pathlib import Path
import sys,json,csv
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.chunk_stability import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def write_csv(name,header,rows):
    with (ROOT/'results'/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def certificate_record(q):
    B=frozen_scalar(F(4,5),F(1,5),q,4)
    residual=[[F(i==j,4)-sum(B[k][i]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    leading=residual[0][0]
    det=residual[0][0]*residual[1][1]-residual[0][1]*residual[1][0]
    assert leading>0 and det>0
    return {'q':str(q),'B':[[str(x) for x in row] for row in B],'residual':[[str(x) for x in row] for row in residual],'leading_minor':str(leading),'determinant':str(det),'positive_definite_exact':True}

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    rows=[]
    for a in [0.,.8,1.]:
        for eta in [0.,.5]:
            for b in [1,2,4,8,16,32]:
                for q in np.linspace(0,2,81):
                    B=np.array(frozen_scalar(a,eta,float(q),b))
                    S=sequential_scalar(a,eta,float(q),b)
                    rb=float(max(abs(np.linalg.eigvals(B))))
                    rs=float(max(abs(np.linalg.eigvals(S))))
                    rows.append([a,eta,b,float(q),rb,rs,*jury_matrix(B).tolist()])
    write_csv('chunk_grid.csv',['retention_a','eta','b','q','frozen_radius','sequential_radius','jury_1','jury_2','jury_3'],rows)
    cert={'parameters':{'a':'4/5','eta':'1/5','theta':'1/20','b':4,'H_spectrum':['1','2']},'P':[['1','0'],['0','1']],'rho_squared':'1/4','endpoint_checks':[certificate_record(q) for q in [F(1,20),F(1,10)]],'continuum_argument':'B(q) affine; matrix convexity of B.T P B. See paper Equation 17.'}
    (ROOT/'results/common_certificate.json').write_text(json.dumps(cert,indent=2)+'\n',encoding='utf-8')
    # Token and endpoint trajectories: same synthetic zero-target quadratic.
    traces=[]
    for name,q,frozen in [('sequential',.75,False),('frozen',.75,True),('frozen_safeguard',.2,True)]:
        m,s=1.,0.
        traces.append([name,0,m,s,q])
        for t in range(1,49):
            if (t-1)%4==0:baseline=m
            s=-q*(baseline if frozen else m);m=m+s
            traces.append([name,t,m,s,q])
    write_csv('chunk_trajectories.csv',['algorithm','token','memory','momentum','q'],traces)
    # A certified time-varying multidimensional trajectory, H fixed per chunk.
    z=np.array([1.,-.3,.2,.1]);cert_rows=[]
    for k in range(25):
        norm=float(np.linalg.norm(z));cert_rows.append([k,*z,norm,.5**k*np.linalg.norm([1.,-.3,.2,.1])])
        angle=.37*k;U=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        H=U@np.diag([1.+.4*(k%2),2.-.2*(k%3)])@U.T
        B=augmented_chunk([.2]*4,[.2]*4,[.05]*4,[H]*4,True)
        assert np.linalg.norm(B,2)<.5+1e-12
        z=B@z
    write_csv('certified_rotating_trajectory.csv',['chunk','m1','m2','s1','s2','norm','proven_bound'],cert_rows)
    thresholds=[]
    for b in range(1,65):
        for a in [0.,.8,1.]:thresholds.append([a,b,(1+a**b)/geom(a,b),a+1])
    write_csv('step_thresholds.csv',['a','b','frozen_q_upper','sequential_q_upper'],thresholds)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for a,color in [(0.,'#777777'),(.8,'#176b89'),(1.,'#bc573d')]:
        subset=[x for x in thresholds if x[0]==a]
        axs[0].plot([x[1] for x in subset],[x[2] for x in subset],label=f'frozen a={a:g}',color=color)
    axs[0].axhline(2,color='#bc573d',ls=':',label='sequential a=1')
    axs[0].set(xlabel='Chunk length b',ylabel='Strict upper threshold on q=theta*h',title='No momentum: exact step limits');axs[0].legend(fontsize=8)
    for name in ['sequential','frozen','frozen_safeguard']:
        subset=[x for x in traces if x[0]==name and x[1]%4==0]
        axs[1].semilogy([x[1]//4 for x in subset],[abs(x[2]) for x in subset],'o-',label=name.replace('_',' '))
    axs[1].set(xlabel='Completed chunk (b=4)',ylabel='Absolute memory',title='Synthetic trajectories; a=1, eta=0');axs[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/chunk_stability.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    qvals=np.linspace(.01,1.5,80);bvals=np.arange(1,33)
    radius=np.array([[max(abs(np.linalg.eigvals(np.array(frozen_scalar(.8,.5,float(q),int(b)))))) for q in qvals] for b in bvals])
    im=axs[0].imshow(np.log10(np.maximum(radius,1e-4)),origin='lower',aspect='auto',extent=[qvals[0],qvals[-1],.5,32.5],cmap='coolwarm',vmin=-1,vmax=1)
    axs[0].contour(qvals,bvals,radius,levels=[1.],colors='black',linewidths=1)
    axs[0].set(xlabel='Effective step q',ylabel='Chunk length b',title='Frozen map radius; a=.8, eta=.5')
    fig.colorbar(im,ax=axs[0],label='log10 spectral radius; black = 1')
    axs[1].semilogy([x[0] for x in cert_rows],[x[-2] for x in cert_rows],'o-',label='rotating Hessian trajectory')
    axs[1].semilogy([x[0] for x in cert_rows],[x[-1] for x in cert_rows],'--',label='proved bound: (1/2)^k norm(z0)')
    axs[1].set(xlabel='Chunk',ylabel='Augmented Euclidean norm',title='Exact common-norm certificate family');axs[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/momentum_certificate.png',dpi=180);plt.close(fig)
    summary={'scope':'synthetic quadratics only','grid_rows':len(rows),'certified_boundary_rate':.5,'certificate_exact_rational':True,'legacy_archive_sha256':'e1c4f1205fd2dfe00af4e6af5f8c2784a43d96247f92a47249fabf544d6301bd','new_claims_of_trained_Titans_instability':False}
    (ROOT/'results/summary_v110.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
