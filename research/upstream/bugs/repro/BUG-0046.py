"""main: WeakSINDy.set_params(optimizer__threshold=...) does not reach the optimizer (CA-7.3.4)."""
from _common import header, result, not_applicable

ps = header("BUG-0046", "WeakSINDy.set_params ignores nested parameters")
if not hasattr(ps, "WeakSINDy"):
    not_applicable("WeakSINDy does not exist in this version")
m = ps.WeakSINDy(optimizer=ps.STLSQ(threshold=0.1))
m.set_params(optimizer__threshold=0.5)
print("independent expectation (sklearn nested-parameter contract): optimizer.threshold == 0.5")
print("optimizer.threshold =", m.optimizer.threshold, "| stray attribute optimizer__threshold =",
      getattr(m, "optimizer__threshold", "<absent>"))
result(m.optimizer.threshold != 0.5)
