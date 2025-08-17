import numpy as np
from pulp import *
from typing import List, Tuple
from jmodt.config import cfg

def solve_mip(detections: List[Dict], tracks: List[Dict], x_cls: np.ndarray, x_aff: np.ndarray, x_se: np.ndarray) -> Tuple[List, List, List]:
    """Solve MIP for data association."""
    prob = LpProblem("Data_Association", LpMaximize)
    y_cls = [LpVariable(f"y_cls_{i}", cat="Binary") for i in range(len(detections))]
    y_aff = [[LpVariable(f"y_aff_{i}_{j}", cat="Binary") for j in range(len(tracks))] for i in range(len(detections))]
    y_se = [LpVariable(f"y_se_{i}", cat="Binary") for i in range(len(detections) + len(tracks))]
    
    # Objective
    c_cls = cfg.MIP_WEIGHTS['cls'] * (x_cls - 1)
    c_aff = cfg.MIP_WEIGHTS['aff'] * x_aff
    c_se = cfg.MIP_WEIGHTS['se'] * x_se
    C = np.concatenate([c_cls, c_aff.ravel(), c_se])
    prob += lpSum(C[i] * y for i, y in enumerate(y_cls + [y_aff[i][j] for i in range(len(detections)) for j in range(len(tracks))] + y_se))
    
    # Constraints
    for d in range(len(detections)):
        prob += y_cls[d] == lpSum(y_aff[d][k] for k in range(len(tracks))) + y_se[d]
    for k in range(len(tracks)):
        prob += y_cls[k] == lpSum(y_aff[d][k] for d in range(len(detections))) + y_se[len(detections) + k]
    
    prob.solve()
    return [v.varValue for v in y_cls], [[v.varValue for v in row] for row in y_aff], [v.varValue for v in y_se]