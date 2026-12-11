"""
Advanced NOx (Set 1): pyCycle engine model + P3-T3 method.

Builds a two-spool, high-bypass turbofan in pyCycle (adapted from NASA's
high_bypass_turbofan.py example, Apache 2.0), calibrated to the LEAP-1B27
ICAO data card. Runs it at the four ICAO LTO fuel flows and at the
Poll-Schumann cruise fuel flow to get T3 and P3, then applies P3-T3:

    EI_cr = EI_SL(T3) * (P3_cr / P3_SL(T3))**0.4 * exp(19 * (h_SL - h_cr))

Kept separate from emissions.py because it needs extra packages
(om-pycycle, numpy < 2.5) and takes ~3 minutes. Its result is saved to
pycycle_nox.json, which emissions.py reads, so main.py runs without pyCycle.

Usage:  python pycycle_nox.py   (run once, before main.py)
Output: pycycle_nox.json, Results_Advanced/pycycle_nox.dat
"""
import contextlib
import io
import json
import os
import warnings

import numpy as np
import openmdao.api as om
import pycycle.api as pyc

import config as cfg

# ---------------------------------------------------------------------------
# Inputs - LEAP-1B-like cycle. Calibrated so the take-off point matches the
# Tutorial 1 data card (LEAP-1B27, EDB 01P20CM136): BPR 8.3, OPR 40.5, 124.7 kN.
# Pressure-ratio split, efficiencies, T4 and cooling flows are assumed (proprietary).
# ---------------------------------------------------------------------------
DES_ALT_FT = 35_000.0         # design point = cruise (FL350)
DES_MACH = 0.79
DES_FN_LBF = 5_000.0          # cruise design thrust per engine  (sizes the engine)
DES_T4_K = 1_600.0            # turbine entry temperature at the design point
DES_BPR = 8.3                 # calibrated: take-off BPR 8.25 vs data card 8.3
FAN_PR, FAN_EFF = 1.50, 0.92
LPC_PR, LPC_EFF = 1.60, 0.91  # 3-stage booster
HPC_PR, HPC_EFF = 18.0, 0.88  # 10-stage HPC; calibrated: take-off OPR 40.5 = data card 40.5
HPT_EFF, LPT_EFF = 0.90, 0.92

P3T3_EXPONENT = 0.4           # n in (P3_cr/P3_SL)^n; literature range ~0.3-0.5
H_SL = 0.00634                # ICAO reference humidity (kg/kg)


# ---------------------------------------------------------------------------
# Engine model
# ---------------------------------------------------------------------------
class HBTF(pyc.Cycle):
    """High-bypass turbofan. Off-design points are throttled to a target fuel flow."""

    def setup(self):
        design = self.options["design"]
        self.options["thermo_method"] = "TABULAR"     # tabulated Jet-A/air properties (fast)
        self.options["thermo_data"] = pyc.AIR_JETA_TAB_SPEC
        fuel = "FAR"

        self.add_subsystem("fc", pyc.FlightConditions())
        self.add_subsystem("inlet", pyc.Inlet())
        self.add_subsystem("fan", pyc.Compressor(map_data=pyc.FanMap, bleed_names=[], map_extrap=True),
                           promotes_inputs=[("Nmech", "LP_Nmech")])
        self.add_subsystem("splitter", pyc.Splitter())
        self.add_subsystem("duct4", pyc.Duct())
        self.add_subsystem("lpc", pyc.Compressor(map_data=pyc.LPCMap, map_extrap=True),
                           promotes_inputs=[("Nmech", "LP_Nmech")])
        self.add_subsystem("duct6", pyc.Duct())
        self.add_subsystem("hpc", pyc.Compressor(map_data=pyc.HPCMap, bleed_names=["cool1", "cool2", "cust"],
                                                 map_extrap=True), promotes_inputs=[("Nmech", "HP_Nmech")])
        self.add_subsystem("bld3", pyc.BleedOut(bleed_names=["cool3", "cool4"]))
        self.add_subsystem("burner", pyc.Combustor(fuel_type=fuel))
        self.add_subsystem("hpt", pyc.Turbine(map_data=pyc.HPTMap, bleed_names=["cool3", "cool4"], map_extrap=True),
                           promotes_inputs=[("Nmech", "HP_Nmech")])
        self.add_subsystem("duct11", pyc.Duct())
        self.add_subsystem("lpt", pyc.Turbine(map_data=pyc.LPTMap, bleed_names=["cool1", "cool2"], map_extrap=True),
                           promotes_inputs=[("Nmech", "LP_Nmech")])
        self.add_subsystem("duct13", pyc.Duct())
        self.add_subsystem("core_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
        self.add_subsystem("byp_bld", pyc.BleedOut(bleed_names=["bypBld"]))
        self.add_subsystem("duct15", pyc.Duct())
        self.add_subsystem("byp_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
        self.add_subsystem("lp_shaft", pyc.Shaft(num_ports=3), promotes_inputs=[("Nmech", "LP_Nmech")])
        self.add_subsystem("hp_shaft", pyc.Shaft(num_ports=2), promotes_inputs=[("Nmech", "HP_Nmech")])
        self.add_subsystem("perf", pyc.Performance(num_nozzles=2, num_burners=1))

        self.connect("inlet.Fl_O:tot:P", "perf.Pt2")
        self.connect("hpc.Fl_O:tot:P", "perf.Pt3")
        self.connect("burner.Wfuel", "perf.Wfuel_0")
        self.connect("inlet.F_ram", "perf.ram_drag")
        self.connect("core_nozz.Fg", "perf.Fg_0")
        self.connect("byp_nozz.Fg", "perf.Fg_1")
        self.connect("fan.trq", "lp_shaft.trq_0")
        self.connect("lpc.trq", "lp_shaft.trq_1")
        self.connect("lpt.trq", "lp_shaft.trq_2")
        self.connect("hpc.trq", "hp_shaft.trq_0")
        self.connect("hpt.trq", "hp_shaft.trq_1")
        self.connect("fc.Fl_O:stat:P", "core_nozz.Ps_exhaust")
        self.connect("fc.Fl_O:stat:P", "byp_nozz.Ps_exhaust")

        bal = self.add_subsystem("balance", om.BalanceComp())
        if design:
            bal.add_balance("W", units="lbm/s", eq_units="lbf")
            self.connect("balance.W", "fc.W")
            self.connect("perf.Fn", "balance.lhs:W")
            self.promotes("balance", inputs=[("rhs:W", "Fn_DES")])
            bal.add_balance("FAR", eq_units="degR", lower=1e-4, val=0.017)
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("burner.Fl_O:tot:T", "balance.lhs:FAR")
            self.promotes("balance", inputs=[("rhs:FAR", "T4_MAX")])
            for spool in ("lpt", "hpt"):
                bal.add_balance(f"{spool}_PR", val=1.5, lower=1.001, upper=12, eq_units="hp",
                                use_mult=True, mult_val=-1)
                self.connect(f"balance.{spool}_PR", f"{spool}.PR")
                shaft = "lp_shaft" if spool == "lpt" else "hp_shaft"
                self.connect(f"{shaft}.pwr_in_real", f"balance.lhs:{spool}_PR")
                self.connect(f"{shaft}.pwr_out_real", f"balance.rhs:{spool}_PR")
        else:
            # Throttle: fuel-air ratio set so that the fuel flow matches a target
            bal.add_balance("FAR", val=0.017, lower=1e-4, upper=0.05, eq_units="lbm/s")
            self.connect("balance.FAR", "burner.Fl_I:FAR")
            self.connect("burner.Wfuel", "balance.lhs:FAR")
            self.promotes("balance", inputs=[("rhs:FAR", "Wfuel_target")])
            bal.add_balance("W", units="lbm/s", lower=10., upper=2000., eq_units="inch**2")
            self.connect("balance.W", "fc.W")
            self.connect("core_nozz.Throat:stat:area", "balance.lhs:W")
            bal.add_balance("BPR", lower=2., upper=20., eq_units="inch**2")
            self.connect("balance.BPR", "splitter.BPR")
            self.connect("byp_nozz.Throat:stat:area", "balance.lhs:BPR")
            for spool, shaft in (("lp_Nmech", "lp_shaft"), ("hp_Nmech", "hp_shaft")):
                bal.add_balance(spool, val=1.5, units="rpm", lower=500., eq_units="hp",
                                use_mult=True, mult_val=-1)
                self.connect(f"balance.{spool}", spool.upper().replace("_NMECH", "_Nmech"))
                self.connect(f"{shaft}.pwr_in_real", f"balance.lhs:{spool}")
                self.connect(f"{shaft}.pwr_out_real", f"balance.rhs:{spool}")

        for a, b in (("fc.Fl_O", "inlet.Fl_I"), ("inlet.Fl_O", "fan.Fl_I"), ("fan.Fl_O", "splitter.Fl_I"),
                     ("splitter.Fl_O1", "duct4.Fl_I"), ("duct4.Fl_O", "lpc.Fl_I"), ("lpc.Fl_O", "duct6.Fl_I"),
                     ("duct6.Fl_O", "hpc.Fl_I"), ("hpc.Fl_O", "bld3.Fl_I"), ("bld3.Fl_O", "burner.Fl_I"),
                     ("burner.Fl_O", "hpt.Fl_I"), ("hpt.Fl_O", "duct11.Fl_I"), ("duct11.Fl_O", "lpt.Fl_I"),
                     ("lpt.Fl_O", "duct13.Fl_I"), ("duct13.Fl_O", "core_nozz.Fl_I"),
                     ("splitter.Fl_O2", "byp_bld.Fl_I"), ("byp_bld.Fl_O", "duct15.Fl_I"),
                     ("duct15.Fl_O", "byp_nozz.Fl_I")):
            self.pyc_connect_flow(a, b)
        self.pyc_connect_flow("hpc.cool1", "lpt.cool1", connect_stat=False)
        self.pyc_connect_flow("hpc.cool2", "lpt.cool2", connect_stat=False)
        self.pyc_connect_flow("bld3.cool3", "hpt.cool3", connect_stat=False)
        self.pyc_connect_flow("bld3.cool4", "hpt.cool4", connect_stat=False)

        newton = self.nonlinear_solver = om.NewtonSolver()
        for k, v in dict(atol=1e-8, rtol=1e-99, iprint=-1, maxiter=50, solve_subsystems=True,
                         max_sub_solves=1000, reraise_child_analysiserror=False,
                         err_on_non_converge=False).items():
            newton.options[k] = v
        ls = newton.linesearch = om.ArmijoGoldsteinLS()
        ls.options["maxiter"] = 3
        ls.options["rho"] = 0.75
        self.linear_solver = om.DirectSolver()
        super().setup()


class Engine(pyc.MPCycle):
    """Design point + one off-design point (reused for every operating condition)."""

    def setup(self):
        self.pyc_add_pnt("DESIGN", HBTF(thermo_method="TABULAR"))
        for k, v in {"inlet.MN": 0.6, "fan.MN": 0.4578, "splitter.MN1": 0.3104, "splitter.MN2": 0.4518,
                     "duct4.MN": 0.3121, "lpc.MN": 0.3059, "duct6.MN": 0.3563, "hpc.MN": 0.2442,
                     "bld3.MN": 0.3, "burner.MN": 0.1025, "hpt.MN": 0.365, "duct11.MN": 0.3063,
                     "lpt.MN": 0.4127, "duct13.MN": 0.4463, "byp_bld.MN": 0.4489, "duct15.MN": 0.4589}.items():
            self.set_input_defaults(f"DESIGN.{k}", v)
        self.set_input_defaults("DESIGN.splitter.BPR", DES_BPR)
        self.set_input_defaults("DESIGN.LP_Nmech", 4_000.0, units="rpm")
        self.set_input_defaults("DESIGN.HP_Nmech", 16_000.0, units="rpm")

        # Losses and cooling flows from the NASA example
        for k, v in {"inlet.ram_recovery": 0.999, "duct4.dPqP": 0.0048, "duct6.dPqP": 0.0101,
                     "burner.dPqP": 0.054, "duct11.dPqP": 0.0051, "duct13.dPqP": 0.0107,
                     "duct15.dPqP": 0.0149, "core_nozz.Cv": 0.9933, "byp_bld.bypBld:frac_W": 0.005,
                     "byp_nozz.Cv": 0.9939, "hpc.cool1:frac_W": 0.050708, "hpc.cool1:frac_P": 0.5,
                     "hpc.cool1:frac_work": 0.5, "hpc.cool2:frac_W": 0.020274, "hpc.cool2:frac_P": 0.55,
                     "hpc.cool2:frac_work": 0.5, "bld3.cool3:frac_W": 0.067214,
                     "bld3.cool4:frac_W": 0.101256, "hpc.cust:frac_P": 0.5, "hpc.cust:frac_work": 0.5,
                     "hpc.cust:frac_W": 0.0445, "hpt.cool3:frac_P": 1.0, "hpt.cool4:frac_P": 0.0,
                     "lpt.cool1:frac_P": 1.0, "lpt.cool2:frac_P": 0.0}.items():
            self.pyc_add_cycle_param(k, v)
        self.pyc_add_cycle_param("hp_shaft.HPX", 250.0, units="hp")

        self.pyc_add_pnt("OD", HBTF(design=False, thermo_method="TABULAR"))
        self.pyc_use_default_des_od_conns()
        self.pyc_connect_des_od("core_nozz.Throat:stat:area", "balance.rhs:W")
        self.pyc_connect_des_od("byp_nozz.Throat:stat:area", "balance.rhs:BPR")
        super().setup()


# ---------------------------------------------------------------------------
# Running the engine
# ---------------------------------------------------------------------------
class EngineDeck:
    """Sizes the engine at the design point, then runs it off-design at target fuel flows."""

    STATE_KEYS = ["OD.balance.FAR", "OD.balance.W", "OD.balance.BPR", "OD.balance.lp_Nmech",
                  "OD.balance.hp_Nmech", "OD.hpt.PR", "OD.lpt.PR",
                  "OD.fan.map.RlineMap", "OD.lpc.map.RlineMap", "OD.hpc.map.RlineMap"]

    def __init__(self):
        p = self.prob = om.Problem(reports=False)
        p.model = Engine()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.setup(check=False)
        p.set_val("DESIGN.fan.PR", FAN_PR); p.set_val("DESIGN.fan.eff", FAN_EFF)
        p.set_val("DESIGN.lpc.PR", LPC_PR); p.set_val("DESIGN.lpc.eff", LPC_EFF)
        p.set_val("DESIGN.hpc.PR", HPC_PR); p.set_val("DESIGN.hpc.eff", HPC_EFF)
        p.set_val("DESIGN.hpt.eff", HPT_EFF); p.set_val("DESIGN.lpt.eff", LPT_EFF)
        p.set_val("DESIGN.fc.alt", DES_ALT_FT, units="ft"); p.set_val("DESIGN.fc.MN", DES_MACH)
        p.set_val("DESIGN.T4_MAX", DES_T4_K, units="degK")
        p.set_val("DESIGN.Fn_DES", DES_FN_LBF, units="lbf")
        p["DESIGN.balance.FAR"] = 0.025; p["DESIGN.balance.W"] = 150.
        p["DESIGN.balance.lpt_PR"] = 6.0; p["DESIGN.balance.hpt_PR"] = 4.0
        p["DESIGN.fc.balance.Pt"] = 5.2; p["DESIGN.fc.balance.Tt"] = 440.0
        p.set_solver_print(level=-1)

        # 1. Solve the design point, with the off-design point at the same flight condition
        self._set_od(DES_ALT_FT, DES_MACH, 0.3)
        self._design_guess()
        self._solve()
        ff_des = float(p.get_val("DESIGN.burner.Wfuel", units="kg/s")[0])
        self.design = dict(W=float(p.get_val("DESIGN.inlet.Fl_O:stat:W", units="kg/s")[0]),
                           OPR=float(p["DESIGN.perf.OPR"][0]),
                           T3=float(p.get_val("DESIGN.hpc.Fl_O:tot:T", units="degK")[0]),
                           P3=float(p.get_val("DESIGN.hpc.Fl_O:tot:P", units="Pa")[0]), ff=ff_des)

        # 2. Off-design at the design condition and design fuel flow must reproduce the design
        self._set_od(DES_ALT_FT, DES_MACH, ff_des)
        self._design_guess()
        self._solve()
        if not self._converged(ff_des):
            raise RuntimeError("pyCycle: off-design point does not reproduce the design point")
        self.anchor = (self._state(), (DES_ALT_FT, DES_MACH, ff_des))

    # -- helpers --------------------------------------------------------------
    def _set_od(self, alt_ft, mach, wf):
        p = self.prob
        p.set_val("OD.fc.alt", alt_ft, units="ft")
        p.set_val("OD.fc.MN", max(mach, 1e-3))
        p.set_val("OD.fc.dTs", 0.0, units="degR")
        p.set_val("OD.Wfuel_target", wf, units="kg/s")

    def _design_guess(self):
        p = self.prob
        p["OD.balance.FAR"] = p["DESIGN.balance.FAR"]
        p["OD.balance.W"] = p["DESIGN.balance.W"]
        p["OD.balance.BPR"] = DES_BPR
        p["OD.balance.lp_Nmech"] = p["DESIGN.LP_Nmech"]
        p["OD.balance.hp_Nmech"] = p["DESIGN.HP_Nmech"]
        p["OD.hpt.PR"] = p["DESIGN.balance.hpt_PR"]
        p["OD.lpt.PR"] = p["DESIGN.balance.lpt_PR"]
        for c in ("fan", "lpc", "hpc"):
            p[f"OD.{c}.map.RlineMap"] = p[f"DESIGN.{c}.map.RlineMap"]

    def _state(self):
        # full solver state (every implicit variable), so a restart is exact
        return self.prob.model._outputs.asarray().copy()

    def _restore(self, state):
        self.prob.model._outputs.set_val(state)

    def _solve(self):
        # pyCycle prints solver diagnostics while it searches; hide them
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            self.prob.run_model()

    def _converged(self, wf_target, tol=1e-4):
        p = self.prob
        wf = float(p.get_val("OD.burner.Wfuel", units="kg/s")[0])
        a_core = p["OD.core_nozz.Throat:stat:area"][0] / p["DESIGN.core_nozz.Throat:stat:area"][0]
        a_byp = p["OD.byp_nozz.Throat:stat:area"][0] / p["DESIGN.byp_nozz.Throat:stat:area"][0]
        return (abs(wf / wf_target - 1) < tol and abs(a_core - 1) < tol and abs(a_byp - 1) < tol
                and np.isfinite(p["OD.perf.OPR"][0]))

    # -- public ---------------------------------------------------------------
    def run(self, alt_ft, mach, wfuel_kg_s, from_anchor=False, min_step=1 / 512):
        """
        Off-design point at a target fuel flow per engine. Walks there from the
        previous converged point (or from the design point) in adaptive steps.
        Returns T3 (K), P3 (Pa), thrust (N), OPR and fuel flow (kg/s).
        """
        if from_anchor or not hasattr(self, "last"):
            state, self.last = self.anchor
            self._restore(state)
        a0, m0, w0 = self.last
        f, h = 0.0, 0.25
        good = self._state()
        while f < 1.0 - 1e-12:
            fn = min(1.0, f + h)
            target = (a0 + fn * (alt_ft - a0), m0 + fn * (mach - m0), w0 + fn * (wfuel_kg_s - w0))
            self._restore(good)
            self._set_od(*target)
            self._solve()
            if self._converged(target[2]):
                f, good = fn, self._state()
                h = min(0.25, h * 2)
            else:
                h /= 2
                if h < min_step:
                    raise RuntimeError(f"pyCycle did not converge towards alt={alt_ft} ft, "
                                       f"M={mach}, fuel flow={wfuel_kg_s} kg/s")
        self.last = (alt_ft, mach, wfuel_kg_s)
        p = self.prob
        return dict(T3=float(p.get_val("OD.hpc.Fl_O:tot:T", units="degK")[0]),
                    P3=float(p.get_val("OD.hpc.Fl_O:tot:P", units="Pa")[0]),
                    Fn=float(p.get_val("OD.perf.Fn", units="N")[0]),
                    OPR=float(p["OD.perf.OPR"][0]),
                    BPR=float(p["OD.balance.BPR"][0]),
                    ff=float(p.get_val("OD.burner.Wfuel", units="kg/s")[0]))


def p3t3_ei_nox(deck, alt_m, mach, ff_engine_kg_s, q_cruise=None):
    """
    EI NOx (g/kg) at cruise by the P3-T3 method.
    Returns (EI, details dict).
    """
    q_cruise = cfg.CRUISE_SPECIFIC_HUMIDITY if q_cruise is None else q_cruise

    # 1. Sea-level static ICAO points (ISA, M~0), uninstalled ICAO fuel flows
    #    order: climb-out, take-off, approach, idle (small steps between points)
    lto = [None] * 4
    for i in (2, 3, 1, 0):
        lto[i] = deck.run(0.0, 0.001, cfg.ICAO_FUEL_FLOW_KG_S[i])
    t3_sl = np.array([r["T3"] for r in lto])
    p3_sl = np.array([r["P3"] for r in lto])
    ei_sl = np.array(cfg.ICAO_EI_NOX_G_KG)

    # 2. Cruise point
    cr = deck.run(alt_m / 0.3048, mach, ff_engine_kg_s, from_anchor=True)

    # 3. P3-T3: EI_SL and P3_SL at the same T3 (log-linear in T3), then correct
    order = np.argsort(t3_sl)
    ei_ref = np.exp(np.interp(cr["T3"], t3_sl[order], np.log(ei_sl[order])))
    p3_ref = np.interp(cr["T3"], t3_sl[order], p3_sl[order])
    humid = np.exp(19.0 * (H_SL - q_cruise))
    ei_cr = ei_ref * (cr["P3"] / p3_ref) ** P3T3_EXPONENT * humid
    return ei_cr, dict(lto=lto, cruise=cr, ei_ref=ei_ref, p3_ref=p3_ref, humid=humid)


# ---------------------------------------------------------------------------
# Stand-alone run: compare with FFM2 on the Poll-Schumann fuel flow
# ---------------------------------------------------------------------------
def main():
    import emissions

    flights = [emissions.advanced_flight("out", nox_method="ffm2"),
               emissions.advanced_flight("back", nox_method="ffm2")]
    fuel = sum(f["fuel_kg"].sum() for f in flights) / 2
    nox_ffm2 = sum(f["nox_kg"].sum() for f in flights) / 2
    ei_ffm2 = 1e3 * nox_ffm2 / fuel
    from atmosphere import isa, speed_of_sound
    t_k, _ = isa(cfg.CRUISE_ALT_M)
    v = cfg.CRUISE_MACH * speed_of_sound(t_k)
    t_s = flights[0]["dist_km"] * 1e3 / v
    ff_eng = fuel / t_s / cfg.N_ENGINES

    print("Building and sizing the pyCycle engine (takes ~1 min)...")
    deck = EngineDeck()
    ei, d = p3t3_ei_nox(deck, cfg.CRUISE_ALT_M, cfg.CRUISE_MACH, ff_eng)

    des, cr = deck.design, d["cruise"]
    ratio_p = cr["P3"] / d["p3_ref"]
    nox_p3t3 = ei * fuel * cfg.FLIGHTS_PER_YEAR / 1e3
    lines = [
        "# Advanced NOx: pyCycle engine model + P3-T3 method (vs FFM2)",
        f"# LEAP-1B-like cycle: BPR {DES_BPR}, FPR {FAN_PR}, LPC PR {LPC_PR}, HPC PR {HPC_PR}, "
        f"design T4 {DES_T4_K:.0f} K, design Fn {DES_FN_LBF * 4.44822 / 1e3:.1f} kN at FL{DES_ALT_FT / 100:.0f} M{DES_MACH}",
        "",
        "## Design point",
        f"Mass flow {des['W']:.1f} kg/s   OPR {des['OPR']:.1f}   T3 {des['T3']:.0f} K   "
        f"P3 {des['P3'] / 1e3:.0f} kPa   fuel flow {des['ff']:.3f} kg/s",
        "",
        "## Sea-level static ICAO points (engine run at the ICAO fuel flows)",
        f"{'mode':10s}{'ff kg/s':>9s}{'Fn kN':>9s}{'%TO':>7s}{'OPR':>7s}{'BPR':>6s}{'T3 K':>8s}{'P3 kPa':>9s}{'EI NOx':>8s}",
    ]
    fn_to = d["lto"][3]["Fn"]
    for name, r, e in zip(("idle", "approach", "climb", "take-off"), d["lto"], cfg.ICAO_EI_NOX_G_KG):
        lines.append(f"{name:10s}{r['ff']:9.3f}{r['Fn'] / 1e3:9.1f}{100 * r['Fn'] / fn_to:7.1f}"
                     f"{r['OPR']:7.1f}{r['BPR']:6.2f}{r['T3']:8.0f}{r['P3'] / 1e3:9.0f}{e:8.2f}")
    to = d["lto"][3]
    lines += ["", "## Check against the data card (take-off)",
              f"Thrust {to['Fn'] / 1e3:.1f} kN vs 124.7 kN ({to['Fn'] / 124.7e3 - 1:+.1%})   "
              f"OPR {to['OPR']:.1f} vs 40.5 ({to['OPR'] / 40.5 - 1:+.1%})   "
              f"BPR {to['BPR']:.2f} vs 8.3 ({to['BPR'] / 8.3 - 1:+.1%})"]
    lines += [
        "",
        f"## Cruise (FL{cfg.CRUISE_ALT_M / 0.3048 / 100:.0f}, M{cfg.CRUISE_MACH})",
        f"Fuel flow per engine (Poll-Schumann)   = {ff_eng:.4f} kg/s",
        f"Thrust per engine (pyCycle)            = {cr['Fn'] / 1e3:.2f} kN",
        f"T3 = {cr['T3']:.0f} K   P3 = {cr['P3'] / 1e3:.0f} kPa   OPR = {cr['OPR']:.1f}",
        f"EI_SL at cruise T3 = {d['ei_ref']:.2f} g/kg   P3_SL at cruise T3 = {d['p3_ref'] / 1e3:.0f} kPa",
        f"Pressure correction (P3/P3_SL)^{P3T3_EXPONENT} = {ratio_p ** P3T3_EXPONENT:.3f}   "
        f"humidity correction = {d['humid']:.3f}",
        "",
        "## Result",
        f"EI NOx P3-T3 (pyCycle)                 = {ei:.3f} g/kg",
        f"EI NOx FFM2 (pycontrails)              = {ei_ffm2:.3f} g/kg",
        f"Ratio P3-T3 / FFM2                     = {ei / ei_ffm2:.4f}",
        f"Annual NOx P3-T3 (kg)                  = {nox_p3t3:.4e}",
        f"Annual NOx FFM2 (kg)                   = {nox_ffm2 * cfg.FLIGHTS_PER_YEAR:.4e}",
        "",
        "## Sensitivity to the P3-T3 pressure exponent n",
    ]
    for n in (0.3, 0.4, 0.5):
        e_n = d["ei_ref"] * ratio_p ** n * d["humid"]
        lines.append(f"n = {n}: EI NOx = {e_n:.2f} g/kg  ({e_n / ei_ffm2 - 1:+.1%} vs FFM2)")

    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("Results_Advanced", exist_ok=True)
    with open(os.path.join("Results_Advanced", "pycycle_nox.dat"), "w") as fh:
        fh.write(text + "\n")
    # Saved result read by main.py (no pyCycle needed there): commit this file
    with open(cfg.PYCYCLE_RESULT_FILE, "w") as fh:
        json.dump(dict(ei_nox_p3t3_g_kg=ei, ei_nox_ffm2_g_kg=ei_ffm2, ratio_p3t3_to_ffm2=ei / ei_ffm2,
                       cruise_T3_K=cr["T3"], cruise_P3_Pa=cr["P3"], p3t3_exponent=P3T3_EXPONENT),
                  fh, indent=2)
    print(f"\nSaved Results_Advanced/pycycle_nox.dat and {cfg.PYCYCLE_RESULT_FILE}")


if __name__ == "__main__":
    main()
