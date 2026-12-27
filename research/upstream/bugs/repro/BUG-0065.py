"""FROLS model-selection loss is summed over targets (cumsum on the wrong axis) (OP-B-2)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0065", "FROLS loss_ cumulates over targets instead of selection steps")
rng = np.random.default_rng(0)
X = rng.standard_normal((200, 3))
Y = np.c_[X @ [1.0, 0, 0], X @ [1.0, 2.0, 3.0]]
joint = ps.FROLS().fit(X, Y)
alone = ps.FROLS().fit(X, Y[:, 1:])
ERR = np.asarray(joint.ERR_global)
print("ERR_global (steps x targets):\n", np.round(ERR, 4))
print("loss_ joint:\n", np.round(joint.loss_, 4))
# Independent (mathematics): the loss of target k at step i must depend only on target k, and
# the residual fraction after i+1 selections is 1 - sum_{j<=i} ERR[j, k] (cumulative over steps).
resid = 1 - np.cumsum(ERR, axis=0)
print("independent residual fraction 1 - cumsum over steps:\n", np.round(resid, 4))
l_joint, l_alone = joint.loss_[:, 1], alone.loss_[:, 0]
print("target-1 loss fitted jointly:", np.round(l_joint, 4), "| fitted alone:", np.round(l_alone, 4))
mixes = not np.allclose(l_joint, l_alone)
over_targets = np.allclose(joint.loss_[:, 1] - joint.loss_[:, 0], ERR[:, 1])
result(mixes or over_targets, f"loss depends on other targets: {mixes}; cumsum over targets: {over_targets}")
