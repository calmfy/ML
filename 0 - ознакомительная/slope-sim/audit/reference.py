import sys
sys.dont_write_bytecode = True
R=sys.argv[1]; sys.path.insert(0,R+"/src")
import numpy as np
from lib.Algorithms import Algo
for h in (1e-2,1e-3,1e-4,1e-5,1e-6):
    n=163840
    a=Algo(3,.1,None,1.,1.,"np.sin(x)+np.cos(y)",0.5/n,[1,10],[1,10],1,False,2,2); a.fun.h=h
    for k in range(n): o=a.heuns(k)
    q=np.array(o[:2]); print(h,q, "dist to cached3e-6 %.2e"%np.linalg.norm(q-[2.937137927642456,2.996847134478538]))
