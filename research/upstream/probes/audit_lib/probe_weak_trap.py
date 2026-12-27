import numpy as np
from scipy.integrate import quad
f = lambda t: np.sin(3*t) + 0.5*np.cos(t)
df = lambda t: 3*np.cos(3*t) - 0.5*np.sin(t)
print("Alternative (not upstream): trapezoid rule on -u*phi' over the same grid-aligned cell, p=4")
for N in [51, 101, 201, 401, 801]:
    t = np.linspace(0,2,N); h=t[1]-t[0]
    a = t[N//3]; m = int(round(0.4/h)); b = t[N//3+m]; c=(a+b)/2; H=(b-a)/2
    s = t[N//3:N//3+m+1]; x=(s-c)/H
    dphi = 4*(1-x**2)**3*(-2*x)/H
    g = -f(s)*dphi; tr = h*(g.sum()-0.5*(g[0]+g[-1]))
    ex = quad(lambda r: df(r)*(1-((r-c)/H)**2)**4, a, b, epsabs=1e-15, epsrel=1e-14)[0]
    print(f" N={N}: trapezoid err {abs(tr-ex):.2e}")
