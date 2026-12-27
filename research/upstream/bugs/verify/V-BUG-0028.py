"""V-BUG-0028: integer input -> integer (truncated) output in FiniteDifference and CustomLibrary.
Independent check: hand-written float64 central difference / np.exp on float-cast data."""
import numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__, "numpy", np.__version__)
k = np.arange(8)
x = (k ** 2).reshape(-1, 1)            # int64
t = 3.0 * k                            # float time, derivative 2k/3 is non-integer
ref = (x[2:, 0] - x[:-2, 0]) / (t[2:] - t[:-2])   # 2nd-order central diff in float64
fd = ps.FiniteDifference(order=2)(x, t)
print("FD dtype", fd.dtype, "interior", np.asarray(fd)[1:-1, 0], "ref", ref)
fd_trunc = fd.dtype.kind in "iu" and not np.allclose(np.asarray(fd)[1:-1, 0], ref)
fdf = ps.FiniteDifference(order=2)(x.astype(float), t)
print("float input interior matches ref:", np.allclose(np.asarray(fdf)[1:-1, 0], ref))
lib = ps.CustomLibrary(library_functions=[lambda a: np.sin(a)], function_names=[lambda a: f"sin({a})"])
z = np.array([[1], [2], [3]])
out = lib.fit_transform(z)
print("CustomLibrary dtype", np.asarray(out).dtype, np.asarray(out).ravel(), "ref", np.sin(z.astype(float)).ravel())
cl_trunc = np.asarray(out).dtype.kind in "iu"
# SINDy end-to-end with integer x
model = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0))
xi = np.round(100 * np.exp(-0.1 * np.arange(50))).astype(int).reshape(-1, 1)
model.fit(xi, t=1.0); c_int = model.coefficients().copy()
model.fit(xi.astype(float), t=1.0); c_f = model.coefficients().copy()
print("SINDy coef int x:", c_int, " float x:", c_f)
e2e = not np.allclose(c_int, c_f, rtol=1e-2)
print("end-to-end SINDy coefficients differ int vs float:", e2e)
print("VERDICT-CHECK:", "CONFIRMS" if fd_trunc and cl_trunc and e2e else "PARTIAL")
