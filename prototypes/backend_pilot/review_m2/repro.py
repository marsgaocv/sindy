"""H-0002 reproducer: batched torch.linalg.solve_ex / pinv timing at N intra-op threads.
Usage: OMP_NUM_THREADS=t taskset -c ... python repro_h0002.py <threads> <cpu|cuda> <float64|float32> <B>
Observed 2026-12-26 (torch 2.5.1+cu121): t=1 -> solve_ex 0.061 s; t=8 -> oneMKL DLASWP errors, no result in 600 s."""
import sys, time, torch, numpy as np
torch.set_num_threads(int(sys.argv[1])); dev=sys.argv[2]; dt=getattr(torch,sys.argv[3]); B=int(sys.argv[4])
P,D,N=153,16,128
g=torch.Generator().manual_seed(0)
Th=torch.randn(B,N,P,generator=g,dtype=torch.float64).to(dev,dt)
G=Th.transpose(1,2)@Th
A=G[:,None].expand(B,D,P,P).contiguous()
rhs=torch.randn(B,D,P,1,dtype=torch.float64).to(dev,dt)
def t(f):
    if dev=='cuda': torch.cuda.synchronize()
    t0=time.perf_counter(); r=f()
    if dev=='cuda': torch.cuda.synchronize()
    return time.perf_counter()-t0, r
ts,(c,info)=t(lambda: torch.linalg.solve_ex(A,rhs))
print(f"threads={sys.argv[1]} {dev} {sys.argv[3]} B={B}: solve_ex {ts:.3f}s singular={int((info!=0).sum())}/{info.numel()}")
tp,_=t(lambda: torch.linalg.pinv(A))
print(f"   pinv {tp:.3f}s")
An=A.cpu().double().numpy()
t0=time.perf_counter(); np.linalg.pinv(An); print(f"   numpy pinv (same batch) {time.perf_counter()-t0:.3f}s")
