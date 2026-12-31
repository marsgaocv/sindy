# Next

**M8f final follow-up (D-0046): E1 implemented, re-frozen (FREEZE_MANIFEST_v3, round 3) and
VERIFIED (re-review); Phase D alpha study done (default kept).** Report
results/reports/m8f_followup_report.md; M9 readiness docs/reviews/M9_READINESS.md. Pushed to GitHub
main with tag checkpoint/m8f-e1-verified (see report). STOPPED for the user's review. Do not start
M9, touch sealed data, release or run RSI-I trials. Open: M9 custody, hidden-evaluation scope,
cross-host policy, weak-form alpha default, lags="auto" long horizons (opt-in). Worktrees
e1-freeze2/e1-freeze3/e1-full3/perf-parent2/perf-cand2 can be removed with `git worktree remove`.

## Earlier state (M8f)
**M8f (D-0044/D-0045): Phase A merged and VERIFIED (re-review verified); Phase B and C studies done; no
default changed; local only, NOT pushed.** Report results/reports/m8f_report.md. Branch
rsi/continuous (eafd22494c+). Identity gate 4540/4540 bitwise vs M7 (results/m8f/identity), Full
suite 1246 passed 1 skipped (results/m8f/verify), timing results/m8f/perf (no slowdown flagged),
review research/upstream/reviews/M8f-A.md. Gate run data archived in
/home/mars/sindy_archive/worktree_runs/m8f-verify (checksums in runs_sha256.txt). STOPPED for the
user's review. Open decisions: E1 bundle re-freeze (rollout criterion for discovery, horizons
100/250/500 for forecasting tuning, report labels); delay lags="auto" horizons (guard or opt-in);
weak-form alpha="auto" opt-in and a units-free threshold study; reject wider delay search; push
of M8f. No push, sealed data, RSI-I, release or M9.

## Earlier state (M8d)
**M8d (D-0041): usability fixes verified; M8a–M8d pushed to GitHub main (see research/push/M8_PUSH_AUDIT.md).**
Report results/reports/m8d_report.md. STOPPED for discussion. Open decisions: E1 (U1/U3 defaults),
weak-form ridge scaling (U2), delay spacing and search space (U10), PDE simulate/tune/save (U8),
coefficient lookup API (U13), U11 remainder (needs adapter re-freeze). No release, PyPI,
notebooks, new studies, sealed data or M9. Worktrees .claude/worktrees/{m8b-identity,m8d-final,
m8d-full,m8b-head} can be removed with `git worktree remove` (registry patch is in
results/m8b/identity/final/adapters_registry_v2.patch).

## Earlier state (M8c)
**M8c usability evaluation (D-0040): delivered, not pushed. STOPPED for discussion.** Report:
docs/reviews/M8c_USABILITY_REPORT.md (findings U1–U17, P0: U1 discovery autotune drops true terms
under noise [E1], U2 weak-form defaults give a wrong plausible model, U3 tuned delay models diverge
silently, U4 all_pairs/pairing undocumented). Seven examples examples/01–07_*.py (all run, exit 0
with -W error::FutureWarning; figures in examples/figures/), evaluator notes results/m8c/notes/,
logs results/m8c/run_logs/. User-style venv /home/mars/.venvs/sindy-user (pip install . at
ade298b43 + matplotlib). No package changes. Do not fix, push, start M9, E1, controlled
experiments or touch sealed data until the user decides.

## Earlier state (M8b)
**M8b implementation (D-0039): API v2 implemented, verified (independent review round 4 at
184ea701a), not pushed.** Branch `rsi/continuous`. Identity gate 4540/4540 bitwise vs M7
(results/m8b/identity/final), Full suite 1157 passed 1 skipped, CI PASS, review record
research/upstream/reviews/M8b-impl.md, migration guide docs/MIGRATION_v2.md, contracts v0.6.
Post-verification nit commit d05c72684 (one error message + tests). Paired timing vs parent
(dd1cd203b) and M7: results/m8b/perf/. STOPPED for discussion. Do not push, start E1, run
controlled experiments or touch sealed data. F1 stays unmerged. Identity worktree
.claude/worktrees/m8b-identity holds the uncommitted v2 registry entries (patch in
results/m8b/identity/final/adapters_registry_v2.patch); remove it with `git worktree remove` once
no longer needed.

**M8b final design (D-0038): delivered, design only.** docs/reviews/M8b_API_V2_FINAL.md (API v2,
architecture, SLOC budget, gates, phases 0–6) and docs/reviews/M8b_EXECUTIVE_REPORT.md. Waiting for
the user's decisions E1 (tuning defaults), E2 (v2 freeze) and E3 (authorization of phases 0–3).
Do not implement, push or run controlled experiments before that. F1 stays unmerged.

**M8b (D-0036/D-0037): API and naming review delivered, proposal only.** docs/reviews/M8b_API_NAMING_REVIEW.md
(decisions K1–K13, open questions O-1..O-9, defects D1–D13 not fixed). Standalone design document for
the joint review: docs/reviews/M8b_API_DESIGN.md (17 use cases, 24 names, 50→24 mapping, O-1..O-9).
STOPPED for discussion. Do not
implement, rename, push or run controlled experiments until the user decides. F1 stays unmerged.

State: M0–M7 verified. M7 pushed: github main = tag checkpoint/m7-frozen = a089e5cd
(research/push/M7_PUSH_AUDIT.md, fresh clone verified). **M8a complete (D-0034), not pushed**:
branch `rsi/continuous` = M7 + M8a tooling + accepted A5; rejected attempts on `m8a/A1..A4`,
A4 also on `rsi/pareto`. Report: results/reports/m8a_report.md. STOPPED after 5 attempts (user
instruction); awaiting the user's analysis. Do not push M8a, start controlled RSI-I experiments,
or touch sealed data (no `purpose: test`, never read /home/mars/sindy_private).
Push needs the per-command `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"`.
On resume: `./h ci`; read D-0034 and results/reports/m8a_report.md.
**M8a follow-up complete (D-0035)**: F1 (A4+A5) gates pass but not eligible (fit 1.070 vs A5, likely
clock noise; not merged, branch m8a/F1-A4A5); A4 pde_grid flag = false positive; architecture proposal
research/m8a/ARCHITECTURE_PROPOSAL.md (not implemented). Report results/reports/m8a_followup_report.md.
STOPPED for joint analysis. Open: fit-focused re-measurement of F1, architecture open questions §6.

## Earlier state (M7)

State: M0–M6 verified. M6 pushed: github main = tag checkpoint/m6-verified = 2642ffe1
(research/push/M6_PUSH_AUDIT.md, fresh clone verified). **M6.5 + M7 active** on branch `work/m7`
(D-0029; plan docs/plans/M6.5.md). Stop before M8, before pushing M7, and before touching sealed
data (no `purpose: test`, never read /home/mars/sindy_private). Push needs the per-command
`GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"`.

Done: M6.5 (D-0030); M7 freeze v1 → independent review NOT VERIFIED (research/upstream/reviews/M7.md)
→ fixes merged (D-0031): bench protocol v2 frozen (92429efb, manifest v2 248594d1), v2 baselines
(ef8f3867, results/reports/m7_baseline_v2.md), RSI-I design v1 frozen, audits regenerated, perf
repeated baseline, F-0021/F-0022. docs/plans/M8.md is a PROPOSAL (not authorized).

M7 VERIFIED (D-0032; reviews/M7-rereview.md, M7-response.md); tag `checkpoint/m7-frozen` (local, not pushed).
STOPPED before M8 (user instruction). Awaiting the user: O-1 (M6.5 defaults → M7.1 re-freeze of
selected + history settings), RSI-I spend authorization and model versions, M8 authorization, M7 push.
M8 binding conditions: docs/plans/M8.md (RSI-I v1.1, perf H-8, OPT-16 erratum, INT-03 CI).
On resume: `./h ci`; read research/upstream/reviews/M7-response.md and docs/plans/M8.md.

## 2026-12-30 — M8d follow-up done; M8e awaiting review
- M8d follow-up (D-0042): GitHub CI fixed without skips; root cause glibc libm 2.27 vs 2.43 (pow/sin/cos 1 ulp) plus OpenBLAS kernel choice; main = e8a98cfb14, tag checkpoint/m8d-followup-verified (pushed). Diagnosis: research/m8d/CI_NUMERICS_DIAGNOSIS.md.
- M8e: seven executed notebooks on local branch work/m8e-notebooks (not pushed; worktree .claude/worktrees/agent-a03bd2dfb51674167). Awaiting user review before any push.
- Next: user review; open decisions from the M8d report (E1, U2 scaling, U8/U10/U13, U11 re-freeze, M9 reproducibility policy); local tag checkpoint/m8d-verified (47d0323262) still unpushed.
