"""Independent audit recurrences; no third-party implementation code."""
import numpy as np

def step(m, s, alpha, eta, theta, grad):
    new_s = eta * s - theta * grad(m)
    return (1 - alpha) * m + new_s, new_s

def transition(alpha, eta, theta, h=2.):
    a, q = 1-alpha, theta*h
    return np.array([[a-q, eta], [-q, eta]], dtype=float)

def jacobian(hessian, alpha, eta, theta):
    H = np.asarray(hessian, dtype=float)
    I = np.eye(len(H))
    return np.block([[(1-alpha)*I-theta*H, eta*I],[-theta*H, eta*I]])

def jury(alpha, eta, theta, h=2.):
    a, q = 1-alpha, theta*h
    return np.array([alpha*(1-eta)+q, (2-alpha)*(1+eta)-q, 1-eta*a])

def chunk_start(t, b):
    if t < 1 or b < 1:
        raise ValueError('one-based token and positive chunk size required')
    return b*((t-1)//b)

def product(values):
    result = 1
    for x in values:
        result *= x
    return result

def unroll(m0, alphas, thetas, gradients):
    a = [1-x for x in alphas]
    return product(a)*m0 - sum(t*product(a[i+1:])*g for i,(t,g) in enumerate(zip(thetas,gradients)))

def trajectory(m0, alphas, thetas, gradient, chunk_size=None):
    states, gradients = [m0], []
    for i,(alpha,theta) in enumerate(zip(alphas,thetas)):
        baseline = states[i] if chunk_size is None else states[chunk_start(i+1,chunk_size)]
        g = gradient(baseline, i)
        gradients.append(g)
        states.append((1-alpha)*states[-1]-theta*g)
    return states, gradients

def weighted_matrix_gradient(W, K, V, weights, factor=2.):
    return factor*(W@K-V)@np.diag(weights)@K.T
