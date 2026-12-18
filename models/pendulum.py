from math import sin
from .constants.constants import g

class Pendulum:
    def __init__(self, length, damping):
        self.l = length
        self.b = damping
        
    def yp(self, t, y):
        return [y[1], -g/self.l*sin(y[0]) - self.b*y[1]]
