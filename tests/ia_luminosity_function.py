"""NLA with a luminosity function (nuisance.IA = IA_NLA_LF, init_IA's ia_redshift_evolution 1), in the C and in the
translation: where each stops, and the amplitude A_IA_Joachimi.

No interface call sets this model's inputs (`cosmolike/IA.c`, suspected bug 1), so they are written into the globals
directly: in the translation, into its structs and IA module; in the C, through ctypes, at the offsets that offsetof
gives on the core's structs.h (compiled with `gcc`, or $CC, into a temporary folder). The inputs are the model's
values in Krause, Eifler & Blazek (2016, arXiv:1506.08730): Sec. 2.1, A0 = 5.92, eta = -0.47, beta = 1.10, z0 = 0.3
(so nuisance.oneplusz0_ia = 1.3, which the C leaves at 0); Table 1, m_lim = 28.0 for Roman; eta_highz = 0 and no
shift of GAMA's luminosity-function coefficients.

The setup is tests/driver.py's (DC1's real-space 3x2pt at the Fisher paper's maximum-likelihood point), with
ia_redshift_evolution 1. The modes:
  lf       every input set (set_LF_GAMA, survey.m_lim, nuisance.ia[0][0..9], nuisance.oneplusz0_ia), then the data
           vector; with a shear probe both codes stop with "IA_NLA_LF TT not supported" (IA_A2_Z1Z2).
  nolf     nothing written beyond init_IA: the stop "Missing Luminosity function".
  lfonly   set_LF_GAMA alone (survey.m_lim stays 0): the C aborts in GSL's error handler (an underflow).
  scalars  every input set, then A_IA_Joachimi at 400 evenly spaced redshifts, z = 0.05 to 3.2, saved to <out> (.npy).
The first three run the vector in a child process, whose output goes to <out> (a text log), and print which stop it
reached.

Usage: python ia_luminosity_function.py <c:VARIANT|py> <out> [lf|nolf|lfonly|scalars]
       python ia_luminosity_function.py compare <reference.npy> <a.npy> [<b.npy> ...]
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

import driver

A0, ETA, ETA_HIGHZ, BETA = 5.92, -0.47, 0.0, 1.10
LF_SHIFTS = (0.0,)*6  # LF_alpha, LF_P, LF_Q, LF_red_alpha, LF_red_P, LF_red_Q: nuisance.ia[0][4..9]
M_LIM = 28.0
ONEPLUSZ0 = 1.3
Z = np.linspace(0.05, 3.2, 400)  # the difference from the C depends on the redshifts: largest near z = 0.1
STOPS = {"lf": "IA_NLA_LF TT not supported", "nolf": "Missing Luminosity function"}


def c_offsets(members):
    """offsetof(type, member) for each "type.member" in `members`, from the core's structs.h."""
    inc = os.path.join(driver.PROJECT, "cocoa-cosmolike-core", "cosmolike")
    tmp = tempfile.mkdtemp()
    try:
        src = os.path.join(tmp, "offsets.c")
        with open(src, "w") as f:
            f.write("#include <stdio.h>\n#include <stddef.h>\n#include \"structs.h\"\nint main(void) {\n")
            for m in members:
                t, name = m.split(".", 1)
                f.write(f'  printf("%zu\\n", offsetof({t}, {name}));\n')
            f.write("  return 0;\n}\n")
        exe = os.path.join(tmp, "offsets")
        subprocess.run([os.environ.get("CC", "gcc"), "-I", inc, src, "-o", exe], check=True)
        out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout.split()
    finally:
        shutil.rmtree(tmp)
    return dict(zip(members, (int(x) for x in out)))


def c_library(ci):
    """The C module's shared library, for its exported globals and functions (the same copy Python loaded)."""
    return ctypes.CDLL(ci.__file__)


def c_address(lib, symbol):
    return ctypes.addressof(ctypes.c_char.in_dll(lib, symbol))


def with_calls(ci, **fixed):
    """A copy of the interface namespace whose init_* calls named in `fixed` ignore their arguments and pass the
    given keyword arguments instead, so that driver.initialize keeps its order and sets the option."""
    out = types.SimpleNamespace(**vars(ci))
    for name, kwargs in fixed.items():
        f = getattr(ci, name)
        setattr(out, name, (lambda f, kw: lambda *a, **k: f(**kw))(f, kwargs))
    return out


def setup(which):
    ci = driver.load(which)
    ds = driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset")
    driver.initialize(with_calls(ci, init_IA={"ia_model": 0, "ia_redshift_evolution": 1, "ia_code": 0}), ds)
    params = json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json")))
    driver.set_params(ci, os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"), params)
    return ci


def write_inputs(which, ci, lf=True, rest=True):
    """set_LF_GAMA (lf), and survey.m_lim, nuisance.ia[0][0..9], nuisance.oneplusz0_ia (rest)."""
    ia = (A0, ETA, ETA_HIGHZ, BETA) + LF_SHIFTS
    if which.startswith("c:"):
        lib = c_library(ci)
        if lf:
            lib.set_LF_GAMA()
        if rest:
            off = c_offsets(["sur.m_lim", "nuisanceparams.ia", "nuisanceparams.oneplusz0_ia"])
            survey, nuisance = c_address(lib, "survey"), c_address(lib, "nuisance")
            ctypes.c_double.from_address(survey + off["sur.m_lim"]).value = M_LIM
            for j, v in enumerate(ia):  # ia[0][j]: the first row of double ia[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS]
                ctypes.c_double.from_address(nuisance + off["nuisanceparams.ia"] + 8*j).value = v
            ctypes.c_double.from_address(nuisance + off["nuisanceparams.oneplusz0_ia"]).value = ONEPLUSZ0
        return
    from pycosmolike.legacy.cosmolike import IA, structs
    if lf:
        IA.set_LF_GAMA()
    if rest:
        structs.survey.m_lim = M_LIM
        for j, v in enumerate(ia):
            structs.nuisance.ia[0, j] = v
        structs.nuisance.oneplusz0_ia = ONEPLUSZ0


def amplitudes(which, ci):
    if which.startswith("c:"):
        f = c_library(ci).A_IA_Joachimi
        f.argtypes, f.restype = [ctypes.c_double], ctypes.c_double
    else:
        from pycosmolike.legacy.cosmolike.IA import A_IA_Joachimi as f
    return np.array([f(1.0/(1.0 + z)) for z in Z])


def child(which, mode):
    """The vector in this process: stops as the code stops (the C's exit(1), the translation's SystemExit)."""
    ci = setup(which)
    write_inputs(which, ci, lf=mode in ("lf", "lfonly"), rest=mode == "lf")
    sys.stdout.flush()
    dv = np.array(ci.compute_data_vector_masked())
    print(f"data vector computed: {dv.size} entries", flush=True)


def compare(ref, others):
    r = np.load(ref)
    for f in others:
        a = np.load(f)
        print(f"{os.path.basename(f)} vs {os.path.basename(ref)}: largest relative difference "
              f"{np.max(np.abs(a/r - 1.0)):.2e} over {r.size} redshifts")


def main(which, out, mode="lf"):
    if mode == "scalars":
        ci = setup(which)
        write_inputs(which, ci)
        amp = amplitudes(which, ci)
        np.save(out, amp)
        print(f"{which}: A_IA_Joachimi at z = {Z[0]} to {Z[-1]} ({amp.size} values), {amp.min():.6g} to "
              f"{amp.max():.6g} -> {out}")
        return
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", which, mode],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    with open(out, "w") as f:
        f.write(log + f"\nexit code {r.returncode}\n")
    want = STOPS.get(mode)
    seen = [s for s in STOPS.values() if s in log]
    print(f"{which} {mode}: exit code {r.returncode}; stop messages found: {seen or 'none'}"
          + (f"; expected {want!r}: {'yes' if want in log else 'NO'}" if want else "") + f" -> {out}")
    if not seen:  # the last lines, for a stop of another kind
        print("\n".join(log.strip().splitlines()[-5:]))


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(*sys.argv[2:4])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3:])
    else:
        main(*sys.argv[1:4])
