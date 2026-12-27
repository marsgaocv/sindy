import sys,time; sys.path.insert(0,'/home/mars/sindy/prototypes/backend_pilot')
import numpy as np, torch, data, np_proto as npp, torch_proto as tp
torch.set_num_threads(1)
t,X=data.make("lorenz",1024,128,3,0.01,7); h=0.01
E,par,var=npp.poly_terms(3,2,True)
torch.zeros(1,device='cuda'); torch.cuda.synchronize()
for dt in (torch.float64, torch.float32):
    xs=[];fs=[];os_=[]
    for r in range(9):
        torch.cuda.synchronize(); t0=time.perf_counter(); Xg=torch.as_tensor(np.asarray(X),dtype=dt,device='cuda'); torch.cuda.synchronize(); xs.append(time.perf_counter()-t0)
        t0=time.perf_counter(); Xi=tp.stlsq(tp.poly_features(Xg,par,var),tp.fd1(Xg,h,axis=-2),0.1,0.05,20)[0]; torch.cuda.synchronize(); fs.append(time.perf_counter()-t0)
        t0=time.perf_counter(); Xi.cpu(); os_.append(time.perf_counter()-t0)
    m=lambda a: 1e3*np.median(a[2:])
    print(dt,"transfer_in ms per repeat",[round(1e3*v,2) for v in xs],"median(after 2)",round(m(xs),3),"fit",round(m(fs),2),"out",round(m(os_),3),"inclusive",round(m(xs)+m(fs)+m(os_),2), "A3 ratio vs 83.9ms", round(83.91/(m(xs)+m(fs)+m(os_)),2))
