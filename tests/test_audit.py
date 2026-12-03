import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from fractions import Fraction as F
import numpy as np
from src.dynamics import *

class AuditTests(unittest.TestCase):
    def test_reset_counterexample_exact(self):
        for m in [F(-2),F(0),F(1),F(3)]:
            self.assertEqual(step(m,F(7),F(1),F(0),F(1,4),lambda x:2*x),( -m/2,-m/2))

    def test_reset_positive_control_and_stale_momentum(self):
        for m in [-5.,2.]:
            self.assertEqual(step(m,7.,1.,0.,0.,lambda x:2*x),(0.,0.))
        self.assertEqual(step(0.,2.,1.,.5,0.,lambda x:2*x),(1.,1.))

    def test_jacobian_finite_difference(self):
        H=np.array([[2.,.3],[.3,4.]])
        def fun(z):
            m,s=z[:2],z[2:]
            return np.concatenate(step(m,s,.9,.5,.9,lambda x:H@x))
        z=np.array([.2,.4,-.7,.3]); eps=1e-6
        numerical=np.column_stack([(fun(z+eps*v)-fun(z-eps*v))/(2*eps) for v in np.eye(4)])
        np.testing.assert_allclose(numerical,jacobian(H,.9,.5,.9),atol=1e-9,rtol=1e-9)

    def test_chunk_counterexample_exact(self):
        args=(F(0),[F(0)]*2,[F(1,4)]*2,lambda m,i:2*(m-1))
        self.assertEqual(trajectory(*args)[0][-1],F(3,4))
        self.assertEqual(trajectory(*args,chunk_size=2)[0][-1],F(1))

    def test_chunk_one_matches_sequential(self):
        args=(.3,[.1]*5,[.2]*5,lambda m,i:2*(m-i))
        self.assertEqual(trajectory(*args)[0],trajectory(*args,chunk_size=1)[0])

    def test_unrolling_zero_decay_multichunk(self):
        alphas=[F(1,4),F(1),F(0),F(1,2),F(1)]
        thetas=[F(1,5)]*5
        for chunk in [None,1,2,3]:
            states,gradients=trajectory(F(2),alphas,thetas,lambda m,i:2*(m-i),chunk)
            for t in range(1,6):
                self.assertEqual(unroll(F(2),alphas[:t],thetas[:t],gradients[:t]),states[t])

    def test_endpoint(self):
        self.assertEqual([chunk_start(i,3) for i in range(1,8)],[0,0,0,3,3,3,6])
        self.assertEqual(3-3%3,3) # printed formula disagrees with preceding endpoint 0

    def test_matrix_rectangular(self):
        W=np.arange(6.).reshape(2,3)/5
        K=np.arange(12.).reshape(3,4)/7
        V=np.arange(8.).reshape(2,4)/9
        weights=np.array([.1,.2,0.,.4])
        direct=sum(2*w*np.outer(W@K[:,i]-V[:,i],K[:,i]) for i,w in enumerate(weights))
        np.testing.assert_allclose(weighted_matrix_gradient(W,K,V,weights),direct,atol=1e-12)
        with self.assertRaises(ValueError):
            np.diag(weights)@(W@K-V)@K.T

    def test_left_weights_wrong_even_square(self):
        W=np.array([[1.,2.],[3.,4.]])
        K=np.array([[1.,3.],[2.,1.]])
        V=np.zeros((2,2)); w=[.2,.8]
        correct=weighted_matrix_gradient(W,K,V,w)
        wrong=2*np.diag(w)@(W@K-V)@K.T
        self.assertFalse(np.allclose(correct,wrong))

    def test_eigen_example_and_loss_control(self):
        A=transition(.9,.5,.9)
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(A)),[-1.1567764362830022,-.0432235637169978],atol=1e-12)
        self.assertAlmostEqual(np.trace(A),-1.2)
        self.assertAlmostEqual(np.linalg.det(A),.05)
        self.assertGreater(max(abs(np.linalg.eigvals(A))),1)
        self.assertLess(max(abs(np.linalg.eigvals(transition(.9,.5,.9,h=1)))),1)

    def test_jury_grid(self):
        for alpha in [0.,.1,.5,.9,1.]:
            for eta in [0.,.1,.5,.9,1.]:
                for theta in [0.,.1,.4,.9,1.2]:
                    rho=max(abs(np.linalg.eigvals(transition(alpha,eta,theta))))
                    if abs(rho-1)<1e-9: continue
                    self.assertEqual(bool(np.all(jury(alpha,eta,theta)>0)),bool(rho<1))

    def test_boundary(self):
        self.assertAlmostEqual(max(abs(np.linalg.eigvals(transition(.9,.5,.825)))),1)

    def test_switched_product(self):
        A=np.array([[.5,2.],[0.,.5]])
        B=A.T
        self.assertEqual(max(abs(np.linalg.eigvals(A))),.5)
        self.assertEqual(max(abs(np.linalg.eigvals(B))),.5)
        self.assertGreater(max(abs(np.linalg.eigvals(B@A))),1)

if __name__=='__main__': unittest.main()
