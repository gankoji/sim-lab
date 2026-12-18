import numpy, scipy, sympy, pandas, pyarrow, h5py
from math import sin
import matplotlib.pyplot as plt

nsteps = 1000
dt = 0.01
damp = 1
l = 1
g = 9.81

t0 = 0.1
tp0 = 0

def integrate_step(f, df):
    return f + dt*df

def calc_tpp(t, tp):
    return -g/l*sin(t) - damp*tp

def yp(t, y):
    return [y[1], -g/l*sin(y[0]) - damp*y[1]]

def main():
    sol = scipy.integrate.solve_ivp(yp, [0, 10], [t0, 0], rtol=1e-6)
    
    times = [0]
    ts = [t0]
    tps = [tp0]
    tpps = [0]
    
    for i in range(1,nsteps):
        tm = times[i-1]
        t = ts[i-1]
        tp = tps[i-1]
        tpp = calc_tpp(t, tp)
        tp = integrate_step(tp, tpp)
        t = integrate_step(t, tp)
        ts.append(t)
        tps.append(tp)
        tpps.append(tpp)
        times.append(tm+dt)

    plt.figure()
    plt.plot(times, ts)


    plt.plot(sol.t, sol.y[0,:])
    plt.show()
    
main()
