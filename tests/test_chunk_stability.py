import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from fractions import Fraction as F
import numpy as np
from src.chunk_stability import *

def matvec(B,z):
    return tuple(sum(x*y for x,y in zip(row,z)) for row in B)

def exact_certificate(q):
    B=frozen_scalar(F(4,5),F(1,5),q,4)
    residual=[[F(i==j,4)-sum(B[k][i]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    minor=residual[0][0]
    determinant=residual[0][0]*residual[1][1]-residual[0][1]*residual[1][0]
    return B,residual,minor,determinant

class ChunkTests(unittest.TestCase):
    def test_original_momentum_unroll_exact(self):
        alphas=[F(1,3),F(1),F(0),F(1,2)]
        etas=[F(1,2),F(0),F(1,3),F(1)]
        thetas=[F(1,4)]*4
        m0,s0=F(2),F(-1);m,s=m0,s0;states=[];gradients=[]
        for alpha,eta,theta in zip(alphas,etas,thetas):
            g=2*(m-1);gradients.append(g)
            s=eta*s-theta*g;m=(1-alpha)*m+s;states.append(s)
        def prod(xs):
            v=F(1)
            for x in xs:v*=x
            return v
        explicit_s=prod(etas)*s0-sum(t*prod(etas[i+1:])*g for i,(t,g) in enumerate(zip(thetas,gradients)))
        explicit_m=prod([1-a for a in alphas])*m0+sum(prod([1-a for a in alphas[i+1:]])*v for i,v in enumerate(states))
        self.assertEqual((explicit_m,explicit_s),(m,s))

    def test_state_dependent_gate_jacobian(self):
        # Check original Equation 2's outer products independently.
        z=np.array([.3,-.2]);eps=1e-6
        def gates(z):return .2+.01*z[0],.3+.02*z[1],.1+.03*z[0]
        def fun(z):
            m,s=z;alpha,eta,theta=gates(z)
            sn=eta*s-theta*2*m
            return np.array([(1-alpha)*m+sn,sn])
        m,s=z;alpha,eta,theta=gates(z)
        ds=eta*np.array([0.,1.])-theta*2*np.array([1.,0.])+s*np.array([0.,.02])-2*m*np.array([.03,0.])
        dm=(1-alpha)*np.array([1.,0.])-m*np.array([.01,0.])+ds
        expected=np.array([dm,ds])
        numerical=np.column_stack([(fun(z+eps*e)-fun(z-eps*e))/(2*eps) for e in np.eye(2)])
        np.testing.assert_allclose(numerical,expected,atol=1e-10)

    def test_exact_frozen_map_grid(self):
        for a in [F(0),F(1,2),F(1)]:
            for eta in [F(0),F(1,2),F(1)]:
                for q in [F(0),F(1,4),F(3,2)]:
                    for b in range(1,8):
                        B=frozen_scalar(a,eta,q,b)
                        for z in [(F(1),F(0)),(F(-2),F(3))]:
                            self.assertEqual(matvec(B,z),scalar_loop(a,eta,q,b,*z))

    def test_affine_target_exact(self):
        a,eta,q,b=F(2,3),F(1,3),F(2,7),5
        G,C,D=coefficients(a,eta,b)
        m,s=matvec(frozen_scalar(a,eta,q,b),(F(3),F(-2)))
        self.assertEqual((m+q*F(4)*D,s+q*F(4)*G),scalar_loop(a,eta,q,b,F(3),F(-2),target=F(4)))

    def test_sequential_power(self):
        for a in [0.,.5,1.]:
            for eta in [0.,.5,1.]:
                for b in [1,2,4,7]:
                    expected=scalar_loop(a,eta,.3,b,.7,-.2,frozen=False)
                    np.testing.assert_allclose(sequential_scalar(a,eta,.3,b)@np.array([.7,-.2]),expected,atol=1e-10)

    def test_one_token_coincides(self):
        for a,eta,q in [(0.,0.,0.),(.3,.5,.9),(1.,1.,.2)]:
            np.testing.assert_allclose(frozen_scalar(a,eta,q,1),sequential_scalar(a,eta,q,1),atol=1e-12)

    def test_no_momentum_exact_threshold(self):
        for a in [F(0),F(1,4),F(3,4),F(1)]:
            for b in range(1,8):
                threshold=(1+a**b)/geom(a,b)
                self.assertEqual(frozen_no_momentum(a,threshold,b),-1)
                self.assertLess(abs(frozen_no_momentum(a,threshold*F(3,4),b)),1)
                self.assertGreater(abs(frozen_no_momentum(a,threshold*F(5,4),b)),1)

    def test_no_retention_and_no_decay(self):
        for b in range(1,8):
            self.assertEqual(frozen_no_momentum(F(0),F(2,3),b),F(-2,3))
            self.assertEqual(frozen_no_momentum(F(1),F(1,b),b),0)
            self.assertEqual(frozen_no_momentum(F(1),F(0),b),1)

    def test_chunk_length_monotonic_threshold(self):
        for a in [F(1,4),F(1,2),F(3,4),F(1)]:
            thresholds=[(1+a**b)/geom(a,b) for b in range(1,11)]
            self.assertTrue(all(x>y for x,y in zip(thresholds,thresholds[1:])))

    def test_normalization_rescaling(self):
        # theta_sq=1/8,h_sq=2 equals theta_half=1/4,h_half=1
        self.assertEqual(frozen_scalar(F(3,4),F(1,3),F(1,8)*2,4),frozen_scalar(F(3,4),F(1,3),F(1,4),4))

    def test_sequential_stable_frozen_unstable(self):
        self.assertEqual(F(1,4)**4,F(1,256))
        self.assertEqual(frozen_no_momentum(F(1),F(3,4),4),-2)
        self.assertEqual(frozen_no_momentum(F(1),F(1,4),4),0)

    def test_Taylor_bound(self):
        for b in range(1,9):
            for q in [0.,.01,.1,.5,1.]:
                error=abs((1-q)**b-(1-b*q))
                self.assertLessEqual(error,b*(b-1)*q*q/2+1e-12)

    def test_determinant_identity_exact(self):
        for a in [F(0),F(1,2),F(1)]:
            for eta in [F(0),F(1,2),F(1)]:
                for b in range(1,7):
                    G,C,D=coefficients(a,eta,b)
                    E=C*G-D*eta**b
                    self.assertEqual(E,sum(a**(b-j)*sum(eta**k for k in range(j,b)) for j in range(1,b+1)))
                    q=F(2,7);B=frozen_scalar(a,eta,q,b)
                    self.assertEqual(B[0][0]*B[1][1]-B[0][1]*B[1][0],a**b*eta**b+q*E)

    def test_frozen_jury_grid(self):
        for a in [0.,.2,.8,1.]:
            for eta in [0.,.2,.8,1.]:
                for q in [0.,.05,.3,.9,1.5]:
                    for b in [1,2,4,7]:
                        B=frozen_scalar(a,eta,q,b)
                        rho=max(abs(np.linalg.eigvals(np.array(B))))
                        if abs(rho-1)<1e-8:continue
                        self.assertEqual(bool(np.all(jury_matrix(B)>0)),bool(rho<1))

    def test_zero_retention_momentum(self):
        for eta in [0.,.5,1.]:
            for b in [1,2,4]:
                B=np.array(frozen_scalar(0.,eta,.3,b))
                np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(B)),np.sort_complex([0,eta**b-.3*geom(eta,b)]),atol=1e-10)

    def test_full_persistence_not_strictly_stable(self):
        for b in range(1,7):
            B=frozen_scalar(F(1),F(1),F(1,4),b)
            D=B[0][0]*B[1][1]-B[0][1]*B[1][0]
            self.assertGreaterEqual(D,1)

    def test_exact_common_certificate(self):
        for q in [F(1,20),F(1,10)]:
            B,residual,minor,determinant=exact_certificate(q)
            self.assertGreater(minor,0)
            self.assertGreater(determinant,0)

    def test_certificate_continuum_numerical_control(self):
        for q in np.linspace(.05,.1,101):
            self.assertGreater(certificate_margin(frozen_scalar(.8,.2,float(q),4),np.eye(2),.25),0)

    def test_lift_noncommuting_hessians_and_zero_retention(self):
        Hs=[np.array([[2.,.4],[.4,1.]]),np.diag([1.,3.]),np.array([[1.,-.3],[-.3,2.]])]
        self.assertGreater(np.linalg.norm(Hs[0]@Hs[1]-Hs[1]@Hs[0]),0)
        alphas=[.2,1.,0.];etas=[.3,.2,.5];thetas=[.03,.1,.05]
        z=np.array([1.,-.4,.3,-.2])
        for frozen in [True,False]:
            mapped=augmented_chunk(alphas,etas,thetas,Hs,frozen)@z
            if frozen:expected=frozen_vector_loop(z[:2],z[2:],alphas,etas,thetas,Hs)
            else:
                m,s=z[:2].copy(),z[2:].copy()
                for alpha,eta,theta,H in zip(alphas,etas,thetas,Hs):
                    s=eta*s-theta*H@m;m=(1-alpha)*m+s
                expected=np.concatenate([m,s])
            np.testing.assert_allclose(mapped,expected,atol=1e-10)

    def test_variable_spectral_bound(self):
        Hs=[np.array([[2.,.4],[.4,1.]]),np.diag([1.,3.])]
        alphas=[.1,.2];thetas=[.05,.07]
        mus=[np.linalg.eigvalsh(H).min() for H in Hs];Ls=[np.linalg.eigvalsh(H).max() for H in Hs]
        A,l,u,r=variable_no_momentum_bound(alphas,thetas,mus,Ls)
        Fmap=augmented_chunk(alphas,[0.,0.],thetas,Hs,True)[:2,:2]
        self.assertLessEqual(np.linalg.norm(Fmap,2),r+1e-12)
        self.assertLess(r,1)

    def test_rotating_hessians_common_norm(self):
        for angle in np.linspace(0,3.14,21):
            U=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            H=U@np.diag([1.,2.])@U.T
            Fmap=augmented_chunk([.2]*4,[.2]*4,[.05]*4,[H]*4,True)
            self.assertLess(np.linalg.norm(Fmap,2),.5)

    def test_lyapunov_solution_independent_residual(self):
        B=np.array(frozen_scalar(.8,.2,.075,4))
        P=solve_lyapunov(B)
        self.assertGreater(np.linalg.eigvalsh(P).min(),0)
        np.testing.assert_allclose(P-B.T@P@B,np.eye(2),atol=1e-10)

    def test_strict_factors_need_not_vanish(self):
        value=F(1)
        for k in range(1,101):value*=1-F(1,(k+1)**2)
        self.assertEqual(value,F(102,202))
        self.assertGreater(value,F(1,2))

    def test_clipped_innovation_bound(self):
        a,eta,theta,G=.8,.4,.3,2.
        m=np.array([2.,-1.]);s=np.array([.5,.3])
        m0,s0=np.linalg.norm(m),np.linalg.norm(s)
        Smax=s0+theta*G/(1-eta)
        for t in range(1,101):
            g=G*np.array([np.cos(t),np.sin(t)])
            s=eta*s-theta*g;m=a*m+s
            self.assertLessEqual(np.linalg.norm(s),eta**t*s0+theta*G/(1-eta)+1e-12)
            self.assertLessEqual(np.linalg.norm(m),a**t*m0+Smax/(1-a)+1e-12)

if __name__=='__main__':unittest.main()
