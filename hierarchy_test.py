import scipy
import matplotlib.pyplot as plt

import models.pendulum

p = models.pendulum.Pendulum(1, 1)

sol = scipy.integrate.solve_ivp(p.yp, [0,10], [0.1, 0], rtol=1e-6)

plt.plot(sol.t, sol.y[0,:])
plt.show()
