import sys, json
sys.argv = ['x', 'out_curve']
src = open('worked.py').read()
src = src[:src.index('H2 = hist(cal, W_REC)')]
exec(src)
K = H1.sum((1, 2))
rows = {}
for c in (3, 2, 6):
    r = []
    for tau in [0.10, 0.15, 0.175, 0.20, 0.25, 0.30, 0.40, 0.50, 0.565, 0.60, 0.675, 0.75]:
        k = int(round(tau * NB))
        N = int(H1[:, c, k:].sum()); TP = int(H1[c, c, k:].sum())
        # local precision in a band of +-0.025 around tau
        lo, hi = max(0, k - 5), min(NB, k + 5)
        Nb = H1[:, c, lo:hi + 1].sum(); Tb = H1[c, c, lo:hi + 1].sum()
        iou = TP / (N + K[c] - TP)
        r.append(dict(tau=tau, kept=N, correct=TP, truth=int(K[c]), iou=round(100 * iou, 2),
                      local_precision=round(float(Tb / Nb), 3) if Nb else None, target=round(iou / (1 + iou), 3)))
    rows[names[c]] = r
json.dump(dict(npx_per_tile=40000, tiles=len(cal), rows=rows), open('out/curve.json', 'w'), indent=1)
for k, v in rows.items():
    print(k)
    for x in v: print(x)
