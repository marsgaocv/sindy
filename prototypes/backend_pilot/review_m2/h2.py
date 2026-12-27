import sys, time, torch
th=int(sys.argv[1]); ridge=float(sys.argv[2]); B=int(sys.argv[3]); P=int(sys.argv[4]); D=int(sys.argv[5])
torch.set_num_threads(th)
N=128
g=torch.Generator().manual_seed(0)
Th=torch.randn(B,N,P,generator=g,dtype=torch.float64)
G=Th.transpose(1,2)@Th + ridge*torch.eye(P,dtype=torch.float64)
A=G[:,None].expand(B,D,P,P).contiguous()
rhs=torch.randn(B,D,P,1,dtype=torch.float64)
t0=time.perf_counter(); c,info=torch.linalg.solve_ex(A,rhs)
print(f"threads={th} ridge={ridge} B={B} P={P} D={D}: {time.perf_counter()-t0:.3f}s singular={int((info!=0).sum())}/{info.numel()} maxabs={float(c.abs().max()):.3g}", flush=True)
