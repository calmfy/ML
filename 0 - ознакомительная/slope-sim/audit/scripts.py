import sys, io, contextlib, csv, builtins
sys.dont_write_bytecode = True
R=sys.argv[1]; sys.path.insert(0,R+"/src")
import matplotlib; matplotlib.use("Agg")
import numpy as np, runpy
def sim(script, answers):
    it=iter(answers); builtins.input=lambda *a: next(it)
    with contextlib.redirect_stdout(io.StringIO()):
        g=runpy.run_path(R+"/src/"+script)
        for t in range(300): g["animate"](t)
    return g
for mu,m in ((0.0,1),(0.5,1),(0.1,100)):
    g=sim("3dsim.py",["n",str(mu),str(m),"0.01","10"])
    s=g["animate"].__globals__
    print("3dsim mu=%s m=%s -> x,y=%.6f %.6f | Physics g=%s mu=%s"%(mu,m,s["x_sim"][-1],s["y_sim"][-1],s["p"].g,s["p"].mu))
g=sim("sim.py",["n"]); s=g["animate"].__globals__
print("sim.py frames",s["i"],"x=%.3f m  t=%.1f s  v_end=%.3f  len x_vec %d"%(s["x_sim"][-1],s["i"]*s["dt"],s["v"][-1],len(s["x_vec"])))
print("sim.py v last 6:",[round(float(v),3) for v in s["v"][-6:]], "max x", round(float(max(s["x_sim"])),3))
print("sim.py x_vec[:4]",s["x_vec"][:4],"y_vec[:3]",s["y_vec"][:3])
