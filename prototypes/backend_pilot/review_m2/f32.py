import sys; sys.path.insert(0,'/home/mars/sindy/prototypes/backend_pilot')
import numpy as np, data, np_proto as npp, loop_ref
for (sysn,B,T,D,thr) in [("lorenz",1,2048,3,0.1),("lorenz",16,128,3,0.1),("oscillator",1,2048,2,0.05)]:
    t,X=data.make(sysn,B,T,D,0.01,7); h=0.01
    E,par,var=npp.poly_terms(D,2,True)
    ref=loop_ref.fit_independent(X,h,E,thr,0.05,20)
    def rel(a): d=np.abs(a-ref); return float((d/np.maximum(np.abs(ref),1e-12)).max()), float(((np.abs(a)>0)==(np.abs(ref)>0)).mean())
    X32=X.astype(np.float32)
    th=npp.poly_features(X32,par,var); dX=npp.fd1(X32,np.float32(h),axis=-2)
    a=npp.stlsq(th,dX,thr,0.05,20)[0].astype(np.float64)
    b=npp.stlsq_lstsq(th,dX,thr,0.05,20).astype(np.float64)
    # f64 fit on f32-rounded data: isolates input quantisation
    X3=X32.astype(np.float64); c=npp.stlsq(npp.poly_features(X3,par,var),npp.fd1(X3,h,axis=-2),thr,0.05,20)[0]
    G=np.swapaxes(th,1,2)@th
    print(sysn,B,T,"normal-eq f32",rel(a),"QR-lstsq f32",rel(b),"f64 fit on f32-rounded data",rel(c),"cond(Theta)~%.2g"%np.linalg.cond(th[0].astype(np.float64)))
