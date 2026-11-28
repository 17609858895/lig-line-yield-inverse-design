"""Parse the KIT LIG workbook into tidy tables. No values are altered."""
import openpyxl, pandas as pd, numpy as np, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "data"
OUT.mkdir(parents=True, exist_ok=True)
wb = openpyxl.load_workbook(ROOT / "datasets" / "Datasets.xlsx", read_only=True, data_only=True)

def rows(name):
    return [tuple(r) for r in wb[name].iter_rows(values_only=True)]

# A: training lines
A = pd.DataFrame([r[:7] for r in rows("A - Training lines")[3:] if isinstance(r[0], (int, float))],
                 columns=["idx", "P", "v", "D", "R", "W", "Q"]).astype(float)
A["sheet"] = "A"; A["mode"] = "grid"
# B: validation lines
rB = rows("B - Validation lines")
B1 = pd.DataFrame([r for r in rB[4:54] if isinstance(r[0], (int, float))],
                  columns=["idx", "P", "v", "D", "R_nn", "W_nn", "Q_nn", "R", "W", "Q"]).astype(float)
B1["sheet"] = "B"; B1["mode"] = "direct"
B2 = pd.DataFrame([r for r in rB[60:] if isinstance(r[0], (int, float))],
                  columns=["idx", "P", "v", "D", "R_set", "W_set", "Q_set", "R", "W", "Q"]).astype(float)
B2["sheet"] = "B"; B2["mode"] = "inverse"
# C rectangles
rC = rows("C - Validation rectangles")
def crow(r, mode):
    corrupt = isinstance(r[0], str)
    i = int(str(r[0]).split()[0])
    return dict(idx=i, P=r[1], v=r[2], D=r[3], Req_ref=r[4], Q_ref=r[5], Req=r[6], Q=r[7], corrupt=corrupt, mode=mode)
C = pd.DataFrame([crow(r, "direct") for r in rC[4:11] if r[0] is not None] +
                 [crow(r, "inverse") for r in rC[17:] if r[0] is not None])
C["sheet"] = "C"
# D: purely model outputs (no measurement)
rD = rows("D - Twofold control")
D1 = pd.DataFrame([r for r in rD[4:29] if isinstance(r[0], (int, float))],
                  columns=["idx", "P_set", "v_set", "D_set", "R_nn", "W_nn", "Q_nn", "P_nn", "v_nn", "D_nn"])
D2 = pd.DataFrame([r for r in rD[35:] if isinstance(r[0], (int, float))],
                  columns=["idx", "R_set", "W_set", "Q_set", "P_nn", "v_nn", "D_nn", "R_nn", "W_nn", "Q_nn"])
# E demonstrator
E = pd.DataFrame([r for r in rows("E - Demonstrator")[3:] if isinstance(r[0], (int, float))],
                 columns=["idx", "R_set", "W_set", "Q_set", "P", "v", "D", "R_nn", "W_nn", "Q_nn", "R", "W", "Q"]).astype(float)
E["sheet"] = "E"; E["mode"] = "inverse"

for n, d in dict(A=A, B_direct=B1, B_inverse=B2, C=C, D_runA=D1, D_runB=D2, E=E).items():
    d.to_csv(OUT / f"{n}.csv", index=False)
    print(n, d.shape)
