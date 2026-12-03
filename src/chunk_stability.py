"""Synthetic quadratic maps. Finite sums avoid singular geometric quotients."""
import numpy as np

def geom(x, b):
    if not isinstance(b,int) or b < 1:
        raise ValueError('chunk length must be a positive integer')
    return sum(x**j for j in range(b))

def coefficients(a, eta, b):
    G = geom(eta,b)
    C = sum(a**(b-j)*eta**j for j in range(1,b+1))
    D = sum(a**(b-j)*geom(eta,j) for j in range(1,b+1))
    return G,C,D

def frozen_scalar(a, eta, q, b):
    G,C,D=coefficients(a,eta,b)
    return [[a**b-q*D,C],[-q*G,eta**b]]

def sequential_scalar(a, eta, q, b):
    A=np.array([[a-q,eta],[-q,eta]],dtype=float)
    return np.linalg.matrix_power(A,b)

def jury_matrix(B):
    B=np.asarray(B,dtype=float)
    T=np.trace(B);D=np.linalg.det(B)
    return np.array([1-T+D,1+T+D,1-D])

def frozen_no_momentum(a,q,b):
    return a**b-q*geom(a,b)

def scalar_loop(a,eta,q,b,m=1,s=0,frozen=True,target=0):
    baseline=m
    for _ in range(b):
        gradient=q*((baseline if frozen else m)-target)
        s=eta*s-gradient
        m=a*m+s
    return m,s

def augmented_chunk(alphas,etas,thetas,hessians,frozen):
    """Boundary map for token-varying symmetric quadratics, or sequential map."""
    if not (len(alphas)==len(etas)==len(thetas)==len(hessians)):
        raise ValueError('equal schedule lengths required')
    d=len(hessians[0]);I=np.eye(d);Z=np.zeros((d,d))
    if frozen:
        lift=np.block([[I,Z],[Z,I],[I,Z]])
        for alpha,eta,theta,H in zip(alphas,etas,thetas,hessians):
            H=np.asarray(H)
            L=np.block([[(1-alpha)*I,eta*I,-theta*H],
                        [Z,eta*I,-theta*H],[Z,Z,I]])
            lift=L@lift
        return lift[:2*d]
    result=np.eye(2*d)
    for alpha,eta,theta,H in zip(alphas,etas,thetas,hessians):
        H=np.asarray(H)
        A=np.block([[(1-alpha)*I-theta*H,eta*I],[-theta*H,eta*I]])
        result=A@result
    return result

def frozen_vector_loop(m,s,alphas,etas,thetas,hessians):
    m=m.copy();s=s.copy();r=m.copy()
    for alpha,eta,theta,H in zip(alphas,etas,thetas,hessians):
        s=eta*s-theta*(H@r);m=(1-alpha)*m+s
    return np.concatenate([m,s])

def solve_lyapunov(B):
    """Solve P-B.T P B=I; candidate only, checked separately."""
    B=np.asarray(B,dtype=float);d=len(B)
    operator=np.eye(d*d)-np.kron(B.T,B.T)
    P=np.linalg.solve(operator,np.eye(d).reshape(-1,order='F')).reshape((d,d),order='F')
    return (P+P.T)/2

def certificate_margin(B,P,r_squared):
    residual=r_squared*P-np.asarray(B).T@P@np.asarray(B)
    return float(np.linalg.eigvalsh((residual+residual.T)/2).min())

def variable_no_momentum_bound(alphas,thetas,mus,Ls):
    a=[1-x for x in alphas];weights=[]
    A=1.
    for x in a:A*=x
    for i,theta in enumerate(thetas):
        weight=theta
        for x in a[i+1:]:weight*=x
        weights.append(weight)
    lower=sum(w*mu for w,mu in zip(weights,mus))
    upper=sum(w*L for w,L in zip(weights,Ls))
    return A,lower,upper,max(abs(A-upper),abs(A-lower))
