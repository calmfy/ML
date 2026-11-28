import sys, csv, math, io, contextlib
sys.dont_write_bytecode = True
R = sys.argv[1]
sys.path.insert(0, R + "/src")
import numpy as np
from scipy.integrate import solve_ivp
from lib.Algorithms import Algo
from lib.physics import Physics
G = 9.81
def algo(func, mu=0.1, v=(1., 1.), p=(2., 2.), dt=1e-3, lim=(-1e9, 1e9), ylim=(-1e9, 1e9)):
    return Algo(3, mu, None, v[0], v[1], func, dt, list(lim), list(ylim), 1, False, p[0], p[1])
def run(a, method, n):
    m = getattr(a, method)
    for k in range(n): out = m(k)
    return np.array(out, float)  # x y z ax ay vx vy

print("1. constructor argument order, sim.py")
p = Physics(1, 9.81, 0.1); print("   g, mu, step =", p.g, p.mu, p.step)
v0 = 10/3.6
def stop(g, mu, dt=1e-4):
    v, x = v0, 0.0
    while v > 0: x += v*dt; v -= mu*g*dt
    return x
print("   flat stopping distance: intended %.3f m, as coded %.3f m" % (stop(9.81, .1), stop(1, 9.81)))

print("2. friction at rest, flat surface")
a = algo("0*x", v=(0., 0.), p=(0., 0.), dt=0.06)
o = run(a, "euler", 1); print("   after 1 step: ax=%.3f vx=%.4f (expected 0, 0)" % (o[3], o[5]))
vs = []
for k in range(1, 200): vs.append(a.euler(k)[5])
print("   vx range over 199 more steps:", min(vs), max(vs))

print("3. diagonal friction, flat")
o = run(algo("0*x", v=(3., 4.)), "euler", 1)
print("   |a| = %.4f, expected mu*g = %.4f ; a/v components %.4f %.4f" % (math.hypot(o[3], o[4]), .981, o[3]/3, o[4]/4))

print("4. frictionless dynamics on z=sin x+cos y")
def rhs(t, s):
    x, y, u, w = s
    fx, fy = math.cos(x), -math.sin(y)
    curv = -math.sin(x)*u*u - math.cos(y)*w*w
    c = -(G + curv)/(1 + fx*fx + fy*fy)
    return [u, w, c*fx, c*fy]
def energy(x, y, u, w):
    return .5*(u*u + w*w + (math.cos(x)*u - math.sin(y)*w)**2) + G*(math.sin(x) + math.cos(y))
E0 = energy(2, 2, 1, 1)
for T in (0.5, 2.0):
    ref = solve_ivp(rhs, (0, T), [2, 2, 1, 1], rtol=1e-12, atol=1e-12).y[:, -1]
    print("   T=%.1f reference x,y = %.5f %.5f, dE = %.2e" % (T, ref[0], ref[1], energy(*ref) - E0))
    for dt in (1e-3, 1e-4, 1e-5):
        o = run(algo("np.sin(x)+np.cos(y)", mu=0, dt=dt), "heuns", round(T/dt))
        print("     code dt=%g: x,y = %.5f %.5f  pos.err=%.4f  dE=%.4f J/kg" % (dt, o[0], o[1], math.hypot(*(o[:2]-ref[:2])), energy(o[0], o[1], o[5], o[6]) - E0))

print("5. self-convergence, mu=0.1, T=0.5")
fine = run(algo("np.sin(x)+np.cos(y)", dt=0.5/400000), "heuns", 400000)[:2]
print("   fine heuns dt=1.25e-6:", fine)
for m in ("euler", "heuns"):
    e = []
    for n in (5, 10, 20, 40, 80):
        e.append(np.linalg.norm(run(algo("np.sin(x)+np.cos(y)", dt=0.5/n), m, n)[:2] - fine))
    print("  ", m, ["%.3e" % q for q in e], "orders", [round(math.log2(e[i]/e[i+1]), 3) for i in range(4)])
refs = {}
for name in ("src/data/data_3.0517578125e-06.csv", "src/data/data_5.960464477539063e-09.csv", "data_2.9802322387695314e-09.csv"):
    r = next(csv.DictReader(open(R + "/" + name))); q = np.array([float(r["x"]), float(r["y"])])
    refs[name] = q
    print("   cached %-42s dist to fine = %.3e" % (name, np.linalg.norm(q - fine)))
k = list(refs); print("   |ref(3e-6) - ref(6e-9)| = %.3e" % np.linalg.norm(refs[k[0]] - refs[k[1]]))

print("6. walls: slope z=-x pushes body into wall x=1")
for dt in (0.06, 0.01):
    a = algo("-x", mu=0.1, v=(1., 0.), p=(0.5, 0.), dt=dt, lim=(0, 1))
    xs = [a.euler(k)[0] for k in range(int(30/dt))]
    out = [x for x in xs if x >= 1]
    tail = xs[-int(5/dt):]
    print("   dt=%g: max x=%.4f, share of steps outside=%.2f, last 5 s x in [%.4f, %.4f]" % (dt, max(xs), len(out)/len(xs), min(tail), max(tail)))
