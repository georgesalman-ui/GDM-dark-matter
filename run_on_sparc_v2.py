"""
========================================================
HOW TO GET THE SPARC DATA AND RUN THE GDM EXPERIMENT
========================================================

STEP 1 — Download the data (do this on YOUR computer)
------------------------------------------------------
Option A (direct zip, easiest):
  Open a browser and go to:
  http://astroweb.cwru.edu/SPARC/Rotmod_LTG.zip
  → This downloads a zip with 175 galaxy files

Option B (Zenodo mirror, if CWRU is down):
  https://doi.org/10.5281/zenodo.16284118
  → Click "Download" on Rotmod_LTG.zip

Option C (command line on your machine):
  wget http://astroweb.cwru.edu/SPARC/Rotmod_LTG.zip
  unzip Rotmod_LTG.zip

STEP 2 — Unzip
--------------
  You get 175 files named like:
    NGC3198_rotmod.dat
    NGC6503_rotmod.dat
    DDO154_rotmod.dat
    ... etc.

  Each file has columns:
    Rad[kpc]  Vobs[km/s]  errV  Vgas[km/s]  Vdisk[km/s]  Vbul[km/s]  SBdisk  SBbul

STEP 3 — Upload the zip here OR run this script locally
--------------------------------------------------------
  Either:
  (a) Upload the Rotmod_LTG.zip file in this chat → I run the full analysis
  (b) Run the script below on your own machine

========================================================
COMPLETE GDM ANALYSIS SCRIPT — PASTE AND RUN LOCALLY
========================================================
"""

SCRIPT = '''
import numpy as np
import matplotlib
matplotlib.use('Agg')   # change to TkAgg or Qt5Agg if you want live plots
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

# ── Constants ─────────────────────────────────────────────────────────────────
G  = 4.302e-6    # kpc (km/s)^2 Msun^-1
# GDM prediction for g0 from H0 (Eq.17 of paper):
g0 = 3764.0      # (km/s)^2/kpc  [= 1.22e-8 cm/s^2]

# ── Models ────────────────────────────────────────────────────────────────────
def vbar2(vgas, vdisk, vbul, Y_d, Y_b=0.7):
    return vgas**2 + Y_d*vdisk**2 + Y_b*vbul**2

def v_GDM(r, vgas, vdisk, vbul, Y_d, a0=g0, Y_b=0.7):
    """GDM: MOND simple interpolation with a0=g0 (fixed from H0)."""
    gN   = np.maximum(vbar2(vgas, vdisk, vbul, Y_d, Y_b) / r, 1e-9)
    gtot = 0.5 * gN * (1.0 + np.sqrt(1.0 + 4.0*a0/gN))
    return np.sqrt(np.maximum(gtot * r, 0.0))

def v_NFW(r, rho0, rs, vgas, vdisk, vbul, Y_d, Y_b=0.7):
    """NFW dark matter halo + baryons."""
    x    = np.maximum(r/rs, 1e-9)
    Mnfw = 4*np.pi * rho0 * rs**3 * (np.log(1+x) - x/(1+x)) * G
    return np.sqrt(np.maximum(Mnfw/r + vbar2(vgas,vdisk,vbul,Y_d,Y_b), 0.0))

def chi2r(vm, vo, ve, npar):
    return np.sum(((vo-vm)/ve)**2) / max(len(vo)-npar, 1)

# ── Read all SPARC files ──────────────────────────────────────────────────────
# CHANGE THIS PATH to where you unzipped the data:
DATA_DIR = "./SPARC_data/"          # ← adjust as needed
Y_disk_default = 0.50               # SPARC recommended Upsilon_disk

results = []
failed  = []

files = sorted(glob.glob(os.path.join(DATA_DIR, "*_rotmod.dat")))
print(f"Found {len(files)} galaxy files in {DATA_DIR}")

for fpath in files:
    gname = os.path.basename(fpath).replace("_rotmod.dat","")
    try:
        data  = np.loadtxt(fpath, comments="#")
        if data.ndim < 2 or len(data) < 5:
            continue
        r     = data[:,0]   # kpc
        vobs  = data[:,1]   # km/s
        verr  = np.maximum(data[:,2], 2.0)   # floor errors at 2 km/s
        vgas  = data[:,3]   # km/s (gas contribution, already includes He)
        vdisk = data[:,4]   # km/s (disk at Upsilon=1)
        vbul  = data[:,5] if data.shape[1] > 5 else np.zeros_like(r)

        # Skip galaxies with bad data
        mask = (r > 0) & (vobs > 0) & (verr > 0)
        if mask.sum() < 5:
            continue
        r,vobs,verr,vgas,vdisk,vbul = [x[mask] for x in [r,vobs,verr,vgas,vdisk,vbul]]

        # 1. GDM: g0 fixed, Upsilon from SPARC default (0 free parameters)
        v_g0    = v_GDM(r, vgas, vdisk, vbul, Y_disk_default)
        c_g0    = chi2r(v_g0, vobs, verr, 0)

        # 2. GDM: g0 fixed, Upsilon fitted (1 free parameter)
        def f_gdm(r, Y): return v_GDM(r, vgas, vdisk, vbul, Y)
        popt,_ = curve_fit(f_gdm, r, vobs, p0=[Y_disk_default],
                           sigma=verr, bounds=(0.01, 5.0), maxfev=3000)
        v_g1   = v_GDM(r, vgas, vdisk, vbul, popt[0])
        c_g1   = chi2r(v_g1, vobs, verr, 1)

        # 3. MOND: Upsilon AND a0 both fitted (2 free parameters)
        def f_mond(r, Y, a0): return v_GDM(r, vgas, vdisk, vbul, Y, a0)
        try:
            pm,_ = curve_fit(f_mond, r, vobs, p0=[popt[0],g0],
                             sigma=verr, bounds=([0.01,100],[5.0,25000]),
                             maxfev=5000)
            v_m2 = v_GDM(r, vgas, vdisk, vbul, pm[0], pm[1])
            c_m2 = chi2r(v_m2, vobs, verr, 2)
            a0_fit = pm[1]
        except:
            v_m2=v_g1; c_m2=c_g1; a0_fit=g0

        # 4. NFW dark matter: rho0, rs, Upsilon (3 free parameters)
        def f_nfw(r, rho0, rs, Y):
            return v_NFW(r, rho0, rs, vgas, vdisk, vbul, Y)
        try:
            pn,_ = curve_fit(f_nfw, r, vobs, p0=[1e7,10,Y_disk_default],
                             sigma=verr,
                             bounds=([1e3,0.3,0.01],[1e13,60,5.0]),
                             maxfev=8000)
            v_n3 = v_NFW(r, *pn, vgas, vdisk, vbul)
            c_n3 = chi2r(v_n3, vobs, verr, 3)
        except:
            c_n3 = 99.0

        results.append({
            "name": gname,
            "n_pts": len(r),
            "r": r, "vobs": vobs, "verr": verr,
            "vgas": vgas, "vdisk": vdisk, "vbul": vbul,
            "Y_g0": Y_disk_default, "Y_g1": popt[0], "Y_m2": pm[0] if "pm" in dir() else Y_disk_default,
            "a0_fit": a0_fit,
            "v_g0": v_g0, "c_g0": c_g0,
            "v_g1": v_g1, "c_g1": c_g1,
            "v_m2": v_m2, "c_m2": c_m2,
            "c_n3": c_n3,
        })

    except Exception as e:
        failed.append(gname)

print(f"Fitted {len(results)} galaxies ({len(failed)} failed)")

# ── Summary statistics ────────────────────────────────────────────────────────
c_g0_arr = np.array([r["c_g0"] for r in results])
c_g1_arr = np.array([r["c_g1"] for r in results])
c_m2_arr = np.array([r["c_m2"] for r in results])
c_n3_arr = np.array([r["c_n3"] for r in results])

print("\\n" + "="*65)
print("SUMMARY — GDM vs MOND vs NFW across ALL SPARC galaxies")
print("="*65)
print(f"{'Model':<38} {'Median χ²':>9}  {'Frac(χ²<2)':>10}  {'Frac(χ²<5)':>10}")
print("-"*65)
for label, arr in [
    ("GDM  g0=H0, Υ literature (0 free params)", c_g0_arr),
    ("GDM  g0=H0, Υ fitted      (1 free param)", c_g1_arr),
    ("MOND Υ+a0 both fitted     (2 free params)", c_m2_arr),
    ("NFW  dark matter          (3 free params)", c_n3_arr),
]:
    med   = np.median(arr)
    f2    = (arr < 2).mean()
    f5    = (arr < 5).mean()
    print(f"{label:<38} {med:9.2f}  {f2:10.1%}  {f5:10.1%}")

# ── Figure 1: Histogram of chi-squared values ─────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 15, 40)
ax.hist(c_g0_arr[c_g0_arr<15], bins=bins, alpha=0.6, color="#d62728",
        label=f"GDM 0-param  median={np.median(c_g0_arr):.2f}")
ax.hist(c_g1_arr[c_g1_arr<15], bins=bins, alpha=0.6, color="#2ca02c",
        label=f"GDM 1-param  median={np.median(c_g1_arr):.2f}")
ax.hist(c_m2_arr[c_m2_arr<15], bins=bins, alpha=0.6, color="#1f77b4",
        label=f"MOND 2-param  median={np.median(c_m2_arr):.2f}")
ax.axvline(1, color="black", ls="--", lw=1.2, label="χ²=1 (perfect)")
ax.set_xlabel(r"Reduced $\\chi^2_\\nu$", fontsize=12)
ax.set_ylabel("Number of galaxies", fontsize=12)
ax.set_title(f"Distribution of fit quality across {len(results)} SPARC galaxies\\n"
             r"GDM uses $g_0$ derived from $H_0$ — zero free parameters",
             fontsize=11)
ax.legend(fontsize=10)
plt.tight_layout()
fig.savefig("gdm_sparc_chi2_histogram.png", dpi=200, bbox_inches="tight")
print("\\nSaved: gdm_sparc_chi2_histogram.png")

# ── Figure 2: GDM vs MOND chi-squared scatter ─────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(c_m2_arr, c_g0_arr, s=25, alpha=0.6, color="#d62728",
           label="GDM 0-param vs MOND 2-param")
lim = max(c_m2_arr.max(), c_g0_arr.max())
lim = min(lim, 20)
ax.plot([0,lim],[0,lim],"k--",lw=1.0,alpha=0.5,label="1:1 line")
ax.set_xlabel(r"MOND $\\chi^2_\\nu$ (2 free params)", fontsize=12)
ax.set_ylabel(r"GDM $\\chi^2_\\nu$ (0 free params)", fontsize=12)
ax.set_title("GDM (0 params) vs MOND (2 params)\\n"
             "Points BELOW the line: GDM better than MOND", fontsize=11)
ax.legend(fontsize=10)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
below = (c_g0_arr < c_m2_arr).mean()
ax.text(0.05, 0.95, f"GDM better than MOND: {below:.0%}",
        transform=ax.transAxes, fontsize=11, color="#d62728",
        va="top")
plt.tight_layout()
fig.savefig("gdm_vs_mond_scatter.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_vs_mond_scatter.png")

# ── Figure 3: Best-fit rotation curves for 9 galaxies ────────────────────────
best9 = sorted(results, key=lambda x: x["c_g1"])[:9]
fig, axes = plt.subplots(3, 3, figsize=(14, 12))
for ax, res in zip(axes.flat, best9):
    r = res["r"]
    ax.errorbar(r, res["vobs"], yerr=res["verr"], fmt="ko", ms=3.5,
                elinewidth=1.0, capsize=2, zorder=10, label="Observed")
    ax.plot(r, res["v_g0"], "r-", lw=2.5,
            label=f"GDM 0-par  χ²={res['c_g0']:.2f}")
    ax.plot(r, res["v_g1"], "g--", lw=1.8,
            label=f"GDM 1-par  χ²={res['c_g1']:.2f}")
    ax.set_xlabel(r"$r$ (kpc)", fontsize=9)
    ax.set_ylabel(r"$v$ (km/s)", fontsize=9)
    ax.set_title(res["name"], fontsize=10)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_xlim(0, r.max()*1.05)
    ax.set_ylim(0, max(res["vobs"])*1.3)
fig.suptitle("9 Best-fit galaxies (GDM with Υ fitted)", fontsize=12)
plt.tight_layout()
fig.savefig("gdm_best9_galaxies.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_best9_galaxies.png")

# ── Figure 4: Radial Acceleration Relation (175 galaxies) ────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
for res in results:
    r    = res["r"]
    Y    = res["Y_g0"]
    vg   = res["vgas"]; vd = res["vdisk"]; vb = res["vbul"]
    gobs = res["vobs"]**2 / r
    gbar = (vg**2 + Y*vd**2 + 0.7*vb**2) / r
    ax.scatter(gbar, gobs, s=3, alpha=0.25, color="gray", zorder=3)

g_arr = np.logspace(-1.5, 4, 300)
gcurve= 0.5*g_arr*(1+np.sqrt(1+4*g0/g_arr))
ax.plot(g_arr, g_arr, "k:", lw=1.0, alpha=0.4, label="1:1 (Newtonian)")
ax.plot(g_arr, gcurve, "r-", lw=2.5,
        label=r"GDM: $g=\\frac{g_N}{2}[1+\\sqrt{1+4g_0/g_N}]$")
ax.axvline(g0, color="green", ls=":", lw=1.0, alpha=0.6)
ax.axhline(g0, color="green", ls=":", lw=1.0, alpha=0.6)
ax.text(g0*1.1, 0.3, r"$g_0$", fontsize=10, color="green")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$g_\\mathrm{bar}$ [(km/s)$^2$/kpc]", fontsize=12)
ax.set_ylabel(r"$g_\\mathrm{obs}$ [(km/s)$^2$/kpc]", fontsize=12)
ax.set_title(f"Radial Acceleration Relation — {len(results)} SPARC galaxies\\n"
             r"GDM prediction: zero free parameters, $g_0$ from $H_0$",
             fontsize=11)
ax.legend(fontsize=10)
plt.tight_layout()
fig.savefig("gdm_rar_175galaxies.png", dpi=200, bbox_inches="tight")
print("Saved: gdm_rar_175galaxies.png")
print("\\nDONE. Upload the 4 PNG files + summary table to the paper.")
'''

# Write the script to file
with open('/home/claude/run_on_sparc.py', 'w') as f:
    f.write(SCRIPT)

print("Script written to: run_on_sparc.py")
