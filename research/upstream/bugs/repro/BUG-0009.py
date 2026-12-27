"""SmoothedFiniteDifference instances share one mutable default smoother_kws dict (LD-C11)."""
from _common import header, result

ps = header("BUG-0009", "SmoothedFiniteDifference shares a mutable default smoother_kws")
a = ps.SmoothedFiniteDifference()
a.smoother_kws["window_length"] = 5
b = ps.SmoothedFiniteDifference()
print("independent expectation: a fresh instance has the documented default window_length=11")
print(f"after editing instance a: fresh instance b.smoother_kws = {b.smoother_kws}; "
      f"same object: {a.smoother_kws is b.smoother_kws}")
user = {"window_length": 7}
ps.SmoothedFiniteDifference(smoother_kws=user)
print(f"user dict after construction: {user} (mutated in place: {'axis' in user})")
result(a.smoother_kws is b.smoother_kws or b.smoother_kws.get("window_length") != 11)
