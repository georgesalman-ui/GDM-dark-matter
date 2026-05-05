"""
GDM Rotation Curve Analysis — 166 SPARC Galaxies
Run: python3 gdm_analysis.py
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import curve_fit
import glob, os, warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":"serif","font.size":11,
    "axes.facecolor":"white","figure.facecolor":"white",
    "axes.edgecolor":"black","axes.labelcolor":"black",
    "xtick.color":"black","ytick.color":"black",
    "axes.grid":True,"grid.color":"#e0e0e0","grid.linewidth":0.5,
    "xtick.direction":"in","ytick.direction":"in",
    "xtick.top":True,"ytick.right":True,
    "xtick.minor.visible":True,"ytick.minor.visible":True,
    "legend.framealpha":1.0,"legend.edgecolor":"black",
})

# ── Constants ──────────────────────────────────────────────────────────────────
G    = 4.302e-6   # kpc (km/s)^2 / Msun
# GDM prediction: g0 = -c/2 * dc'/dr = 1.22e-8 cm/s^2 (from H0, no free params)
g0   = 3764.0     # (km/s)^2/kpc  [= 1.22e-8 cm/s^2]
Y_default = 0.50  # SPARC recommended stellar mass-to-light ratio

DATA_DIR = "./SPARC_data/"

print("="*60)
print("GDM ROTATION CURVE ANALYSIS")
print(f"g0 = {g0:.1f} (km/s)^2/kpc = 1.22e-8 cm/s^2 (from H0)")
print("="*60)

# ── Models ─────────────────────────────────────────────────────────────────────
def vbar2(vgas, vdisk, vbul, Yd, Yb=0.7):
    return vgas**2 + Yd*vdisk**2 + Yb*vbul**2

def v_GDM(r, vgas, vdisk, vbul, Yd, a0=None):
    """MOND simple interpolation with a0=g0 fixed from H0."""
    a = a0 if a0 is not None else g0
    gN   = np.maximum(vbar2(vgas, vdisk, vbul, Yd) / r, 1e-9)
    gtot = 0.5 * gN * (1.0 + np.sqrt(1.0 + 4.0*a/gN))
    return np.sqrt(np.maximum(gtot * r, 0.0))

def chi2r(vm, vo, ve, npar):
    return np.sum(((vo - vm)/ve)**2) / max(len(vo) - npar, 1)

# ── Read and fit all galaxies ──────────────────────────────────────────────────
files   = sorted(glob.glob(os.path.join(DATA_DIR, "*_rotmod.dat")))
print(f"\nFound {len(files)} galaxy files in {DATA_DIR}\n")

results = []

for i, fpath in enumerate(files):
    gname = os.path.basename(fpath).replace("_rotmod.dat", "")
    try:
        data  = np.loadtxt(fpath, comments="#")
        if data.ndim < 2 or len(data) < 5:
            continue

        r     = data[:, 0]
        vobs  = data[:, 1]
        verr  = np.maximum(data[:, 2], 2.0)
        vgas  = data[:, 3]
        vdisk = data[:, 4]
        vbul  = data[:, 5] if data.shape[1] > 5 else np.zeros_like(r)

        mask  = (r > 0) & (vobs > 0) & (verr > 0)
        if mask.sum() < 5:
            continue
        r, vobs, verr, vgas, vdisk, vbul = [x[mask] for x in
                                             [r, vobs, verr, vgas, vdisk, vbul]]

        # 1. GDM: g0 fixed, Upsilon = 0.5 (ZERO free parameters)
        v_g0 = v_GDM(r, vgas, vdisk, vbul, Y_default)
        c_g0 = chi2r(v_g0, vobs, verr, 0)

        # 2. GDM: g0 fixed, Upsilon fitted (1 free parameter)
        def f1(r, Yd):
            return v_GDM(r, vgas, vdisk, vbul, Yd)
        popt, _ = curve_fit(f1, r, vobs, p0=[Y_default],
                            sigma=verr, bounds=(0.01, 5.0), maxfev=3000)
        v_g1 = v_GDM(r, vgas, vdisk, vbul, popt[0])
        c_g1 = chi2r(v_g1, vobs, verr, 1)

        # 3. MOND: Upsilon AND a0 both fitted (2 free parameters)
        def f2(r, Yd, a0f):
            return v_GDM(r, vgas, vdisk, vbul, Yd, a0f)
        try:
            pm, _ = curve_fit(f2, r, vobs, p0=[popt[0], g0],
                              sigma=verr,
                              bounds=([0.01, 100.0], [5.0, 25000.0]),
                              maxfev=5000)
            v_m2 = v_GDM(r, vgas, vdisk, vbul, pm[0], pm[1])
            c_m2 = chi2r(v_m2, vobs, verr, 2)
            a0_fit = pm[1]
        except Exception:
            v_m2 = v_g1; c_m2 = c_g1; a0_fit = g0

        results.append({
            "name": gname, "n": len(r),
            "r": r, "vobs": vobs, "verr": verr,
            "vgas": vgas, "vdisk": vdisk, "vbul": vbul,
            "Yg0": Y_default, "Yg1": popt[0], "a0_fit": a0_fit,
            "v_g0": v_g0, "c_g0": c_g0,
            "v_g1": v_g1, "c_g1": c_g1,
            "v_m2": v_m2, "c_m2": c_m2,
        })

        print(f"[{i+1:3d}/{len(files)}] {gname:<20} "
              f"GDM-0par: {c_g0:5.2f}  "
              f"GDM-1par: {c_g1:5.2f}  "
              f"MOND-2par: {c_m2:5.2f}")

    except Exception as e:
        print(f"  SKIP {gname}: {e}")

# ── Summary statistics ─────────────────────────────────────────────────────────
c0 = np.array([r["c_g0"] for r in results])
c1 = np.array([r["c_g1"] for r in results])
c2 = np.array([r["c_m2"] for r in results])

print("\n" + "="*65)
print(f"RESULTS — {len(results)} SPARC galaxies")
print("="*65)
print(f"{'Model':<42} {'Median χ²':>9}  {'χ²<2':>7}  {'χ²<5':>7}")
print("-"*65)
for label, arr in [
    ("GDM  g0=H0,  Υ=0.5  (0 free params)", c0),
    ("GDM  g0=H0,  Υ fitted  (1 free param)", c1),
    ("MOND Υ+a0 fitted  (2 free params)", c2),
]:
    print(f"{label:<42} {np.median(arr):9.2f}  "
          f"{(arr<2).mean():7.1%}  {(arr<5).mean():7.1%}")

print("="*65)
print(f"\nGDM key result: g0 = 1.22e-8 cm/s^2 derived from H0 alone")
print(f"  Median chi2 (0 free params) = {np.median(c0):.2f}")
print(f"  vs MOND (2 free params)     = {np.median(c2):.2f}")
improvement = np.median(c2) / np.median(c0)
if improvement < 0.5:
    print(f"\n  MOND is {1/improvement:.1f}x better than GDM — model needs improvement")
elif improvement < 1.5:
    print(f"\n  GDM matches MOND quality — STRONG result for the paper!")
else:
    print(f"\n  GDM beats MOND — EXCEPTIONAL result!")

# ── Figure 1: Chi-squared histogram ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 15, 40)
cap  = 15
ax.hist(np.clip(c0, 0, cap), bins=bins, alpha=0.65, color="#d62728",
        label=f"GDM 0-param  median={np.median(c0):.2f}")
ax.hist(np.clip(c1, 0, cap), bins=bins, alpha=0.65, color="#2ca02c",
        label=f"GDM 1-param  median={np.median(c1):.2f}")
ax.hist(np.clip(c2, 0, cap), bins=bins, alpha=0.65, color="#1f77b4",
        label=f"MOND 2-param  median={np.median(c2):.2f}")
ax.axvline(1.0, color="black", ls="--", lw=1.5, label="χ²=1 (perfect fit)")
ax.set_xlabel(r"Reduced $\chi^2_\nu$  (clipped at 15)", fontsize=12)
ax.set_ylabel("Number of galaxies", fontsize=12)
ax.set_title(f"Fit quality across {len(results)} SPARC galaxies\n"
             r"GDM: $g_0 = 1.22\times10^{-8}$ cm s$^{-2}$ from $H_0$ only — zero free parameters",
             fontsize=11)
ax.legend(fontsize=10)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
plt.tight_layout()
fig.savefig("gdm_chi2_histogram.png", dpi=200, bbox_inches="tight")
print("\nSaved: gdm_chi2_histogram.png")

# ── Figure 2: GDM vs MOND scatter ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6.5))
cap2 = 20
ax.scatter(np.clip(c2, 0, cap2), np.clip(c0, 0, cap2),
           s=20, alpha=0.6, color="#d62728")
ax.plot([0, cap2], [0, cap2], "k--", lw=1.0, alpha=0.5, label="1:1")
frac_below = (c0 < c2).mean()
ax.text(0.05, 0.95,
        f"GDM better than MOND: {frac_below:.0%} of galaxies",
        transform=ax.transAxes, fontsize=11,
        color="#d62728", va="top", fontweight="bold")
ax.set_xlabel(r"MOND $\chi^2_\nu$ (2 free params)", fontsize=12)
ax.set_ylabel(r"GDM $\chi^2_\nu$ (0 free params)", fontsize=12)
ax.set_title("GDM (0 free params) vs MOND (2 free params)\n"
             "Below the line = GDM fits better", fontsize=11)
ax.legend(fontsize=10)
ax.set_xlim(0, cap2); ax.set_ylim(0, cap2)
plt.tight_layout()
fig.savefig("gdm_vs_mond.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_vs_mond.png")

# ── Figure 3: Radial Acceleration Relation (all galaxies) ─────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for res in results:
    gbar = vbar2(res["vgas"], res["vdisk"], res["vbul"], res["Yg0"]) / res["r"]
    gobs = res["vobs"]**2 / res["r"]
    ax.scatter(gbar, gobs, s=2, alpha=0.2, color="gray", zorder=2)
g_arr  = np.logspace(-1.5, 4.0, 300)
gcurve = 0.5 * g_arr * (1 + np.sqrt(1 + 4*g0/g_arr))
ax.plot(g_arr, g_arr,    "k:", lw=1.0, alpha=0.4, label="1:1 Newtonian")
ax.plot(g_arr, gcurve,   "r-", lw=2.8,
        label=r"GDM: $g=\frac{g_N}{2}[1+\sqrt{1+4g_0/g_N}]$")
ax.axvline(g0, color="green", ls=":", lw=1.0, alpha=0.6)
ax.axhline(g0, color="green", ls=":", lw=1.0, alpha=0.6)
ax.text(g0*1.1, 0.25, r"$g_0$", fontsize=10, color="green")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$g_\mathrm{bar}$ [(km/s)$^2$/kpc]", fontsize=12)
ax.set_ylabel(r"$g_\mathrm{obs}$ [(km/s)$^2$/kpc]", fontsize=12)
ax.set_title(f"Radial Acceleration Relation — {len(results)} SPARC galaxies\n"
             r"GDM prediction: $g_0$ fixed from $H_0$, zero free parameters",
             fontsize=11)
ax.legend(fontsize=10, loc="upper left")
plt.tight_layout()
fig.savefig("gdm_rar.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_rar.png")

# ── Figure 4: Best 9 rotation curves ──────────────────────────────────────────
best9 = sorted(results, key=lambda x: x["c_g1"])[:9]
fig, axes = plt.subplots(3, 3, figsize=(14, 11))
for ax, res in zip(axes.flat, best9):
    r = res["r"]
    ax.errorbar(r, res["vobs"], yerr=res["verr"],
                fmt="ko", ms=3.5, elinewidth=1.0, capsize=2,
                zorder=10, label="Observed")
    ax.plot(r, res["v_g0"], "r-",  lw=2.5,
            label=f"GDM 0-par  χ²={res['c_g0']:.2f}")
    ax.plot(r, res["v_g1"], "g--", lw=1.8,
            label=f"GDM 1-par  χ²={res['c_g1']:.2f}")
    ax.set_xlabel(r"$r$ (kpc)", fontsize=9)
    ax.set_ylabel(r"$v$ (km/s)", fontsize=9)
    ax.set_title(res["name"], fontsize=10)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_xlim(0, r.max()*1.05)
    ax.set_ylim(0, max(res["vobs"])*1.3)
fig.suptitle("9 Best-fit galaxies — GDM with Υ fitted", fontsize=12)
plt.tight_layout()
fig.savefig("gdm_best9.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_best9.png")

print("\nDONE! All results saved. Paste the table above into the chat.")
