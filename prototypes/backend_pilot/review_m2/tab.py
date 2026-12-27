import json,glob,os,sys
runs=sys.argv[1:]
for r in runs:
    d=glob.glob(f"/home/mars/sindy/results/runs/{r}*")[0]
    print("=====",os.path.basename(d))
    rows=[]
    for f in glob.glob(d+"/cases/*.json"):
        j=json.load(open(f)); c=j["case"]["grid"].get("cell"); m=j.get("metrics") or {}; t=j.get("timings") or {}
        rows.append((c,j["status"],j.get("failure_reason"),m,t,j.get("extra"),j["provenance"].get("threads_env"),j["provenance"].get("cuda_visible_devices")))
    for c,s,fr,m,t,e,te,cv in sorted(rows,key=lambda x:str(x[0])):
        keys=["fit_s","fit_transfer_inclusive_s","transfer_in_s","transfer_out_s","rollout_s","predict_s","import_torch_s","device_init_s"]
        tt={k:round(t[k]*1e3,4) for k in keys if k in t}
        mm={k:m[k] for k in ["P","N","B","underdetermined","stlsq_iters","coef_max_rel_diff_vs_loop","support_agree_frac_vs_loop","support_exact_traj_frac_vs_loop","exact_recovery","rollout_max_abs_diff_vs_np64_rk4","peak_rss_mb","peak_device_bytes","n_active"] if k in m}
        print(c,s,fr if fr else "",tt,mm, (e or {}).get("torch_threads"),te,cv)
