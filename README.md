# power-flow

[![tests](https://github.com/emirerdemir1/power-flow/actions/workflows/tests.yml/badge.svg)](https://github.com/emirerdemir1/power-flow/actions/workflows/tests.yml)

**Dependency-free power-flow analysis, written from scratch.**

`power-flow` is a small, pure-Python toolkit for steady-state electric
power-flow (load-flow) studies: bus models, Y-bus assembly, a polar
Newton-Raphson solver and a Gauss-Seidel solver, branch flows and losses, and
a command-line tool. Everything is implemented by hand using only the Python
standard library — no NumPy, no SciPy, no pytest. It is useful as a reference
implementation, a teaching aid, and a lightweight tool for quick studies of
small networks.

- Pure standard library: `math`, `cmath`, `json`, `csv`, `argparse`, `pathlib`.
- Python 3.9+ compatible.
- Complex Y-bus assembly from pi-model lines and off-nominal-tap transformers.
- Polar Newton-Raphson with a Jacobian and a hand-written Gaussian elimination
  (partial pivoting) — no external linear algebra.
- Gauss-Seidel admittance-matrix solver to cross-check the Newton results.
- Branch flows, line losses, slack generation and system totals.
- A CLI (`solve` and `cases`) that writes CSV and JSON.

## Modules

| Module | Contents |
| --- | --- |
| `power_flow/bus.py` | `Bus`, `PowerFlowResult`, `SLACK`, `PV`, `PQ`, `base_impedance`, `ohms_to_per_unit`, `per_unit_to_ohms`, `admittance_from_impedance`, `mw_to_per_unit`, `per_unit_to_mw`, `polar_to_rect`, `rect_to_polar`, `complex_power` |
| `power_flow/ybus.py` | `Line`, `Transformer`, `series_admittance`, `branch_parameters`, `build_ybus`, `ybus_structure`, `ybus_nonzeros`, `ybus_density` |
| `power_flow/newton.py` | `classify_buses`, `power_injections`, `real_power_injection`, `reactive_power_injection`, `mismatch_vector`, `build_jacobian`, `solve_linear`, `newton_raphson` |
| `power_flow/gs.py` | `gauss_seidel` |
| `power_flow/flow.py` | `BranchFlow`, `branch_currents`, `branch_flows`, `slack_generation`, `generator_reactive`, `system_totals` |
| `power_flow/cases.py` | `two_bus`, `three_bus`, `five_bus`, `CASES`, `case_names`, `get_case`, `describe` |
| `power_flow/cli.py` | `build_parser`, `main` — the `solve` and `cases` subcommands |
| `power_flow/__main__.py` | Enables `python -m power_flow` |

## The power-flow equations

Writing the bus admittance matrix as `Y_ik = G_ik + j B_ik` and the complex
voltage polar form as `V_i = Vm_i * exp(j*Va_i)`, the net real and reactive
injections at bus `i` are

```
P_i = Vm_i * sum_k Vm_k * ( G_ik * cos(theta_ik) + B_ik * sin(theta_ik) )
Q_i = Vm_i * sum_k Vm_k * ( G_ik * sin(theta_ik) - B_ik * cos(theta_ik) )
```

with `theta_ik = Va_i - Va_k`. A slack bus fixes `Vm` and `Va`; a PV bus fixes
`Pg - Pl` and `Vm`; a PQ bus fixes `Pg - Pl` and `Qg - Ql`. The Newton solver
stacks `P_spec - P_calc` over every non-slack bus and `Q_spec - Q_calc` over the
PQ buses and solves the linear system below each iteration:

```
[ dP/dVa  dP/dVm ] [ dVa ]   [ dP ]
[ dQ/dVa  dQ/dVm ] [ dVm ] = [ dQ ]
```

The Jacobian uses the standard `H/N/M/L` blocks and is solved with a hand-written
Gaussian elimination with partial pivoting. The Gauss-Seidel solver instead
rearranges the injection equation into

```
V_i = (1 / Y_ii) * [ (P_i - j Q_i) / conj(V_i) - sum_{k != i} Y_ik V_k ]
```

and sweeps every non-slack bus until the same mismatch falls below tolerance.

## Installation

```bash
pip install .
```

or, for development, simply run from the repository root without installing:

```bash
python -m power_flow --help
```

## Command line usage

### `cases` — list the built-in test systems

```bash
python -m power_flow cases
```

Real output:

```text
power-flow cases
  five_bus    5 buses   7 branches  5 buses, 6 lines + 1 transformer, 2 PV generators, 2 PQ loads
  three_bus   3 buses   3 branches  3 buses, 3 lines, 1 PV generator, 1 PQ load
  two_bus     2 buses   1 branch    2 buses, 1 lossless line, 1 PQ load
```

### `solve` — solve a built-in case

Runs the chosen solver, writes `bus_results.csv` (`bus,type,Vm,Va_deg,Pg,Qg,
Pl,Ql,P_inj,Q_inj`), `branch_results.csv` (`from_bus,to_bus,p_from,q_from,p_to,
q_to,p_loss,q_loss`) and `summary.json`, and prints aligned tables.

```bash
python -m power_flow solve --case three_bus --solver both --tol 1e-10 --max-iter 100 --out out/three_bus
```

Real output:

```text
power-flow solve
  case          : three_bus
  solver        : both
  tolerance     : 1e-10
  max_iterations: 100
  converged     : True
  iterations    : 3
  max_mismatch  : 1.136e-11

Bus results (per unit):
  bus  type          Vm   Va(deg)        Pg        Qg        Pl        Ql
  1    slack    1.05000    0.0000    0.5258    1.6031    0.0000    0.0000
  2    PV       1.02000    0.7565    0.6000   -1.1129    0.0000    0.0000
  3    PQ       1.02083   -0.3317    0.0000    0.0000    1.1000    0.5000

Branch results (per unit):
  from to       Pfrom     Qfrom       Pto       Qto     Ploss     Qloss
  1    2       0.0331    0.7567   -0.0223   -0.7671    0.0109   -0.0104
  1    3       0.4926    0.8463   -0.4838   -0.8412    0.0089    0.0052
  2    3       0.6223   -0.3458   -0.6162    0.3412    0.0060   -0.0046

Totals (per unit):
  total gen P : 1.125756
  total load P: 1.100000
  total loss P: 0.025756
  total gen Q : 1.603061
  total load Q: 0.500000
  total loss Q: -0.009869
  slack P     : 0.525756
  slack Q     : 1.603061

Cross-check (newton vs gauss-seidel):
  newton iters: 3
  gs iters    : 27
  max |dVm|   : 9.881e-14
  max |dVa|   : 1.863e-12
  agree 1e-8  : True

  wrote       : out\three_bus\bus_results.csv
  wrote       : out\three_bus\branch_results.csv
  wrote       : out\three_bus\summary.json
```

The generated `summary.json` (abridged):

```json
{
  "case": "three_bus",
  "solver": "both",
  "tolerance": 1e-10,
  "max_iterations": 100,
  "converged": true,
  "iterations": 3,
  "max_mismatch": 1.1355527629319795e-11,
  "ybus_nonzeros": 9,
  "ybus_density": 1.0,
  "p_generation": 1.12575579621151,
  "p_load": 1.1,
  "p_loss": 0.025755796217758725,
  "slack_p": 0.5257557962115098,
  "slack_q": 1.6030614456639667,
  "cross_check": {
    "newton_iterations": 3,
    "gs_iterations": 27,
    "max_dVm": 9.880984919163893e-14,
    "max_dVa": 1.862846682465502e-12,
    "agree_to_1e-8": true
  }
}
```

The first lines of `bus_results.csv`:

```text
bus,type,Vm,Va_deg,Pg,Qg,Pl,Ql,P_inj,Q_inj
1,slack,1.05,0.0,0.5257557962115098,1.6030614456639667,0.0,0.0,0.5257557962115098,1.6030614456639667
2,PV,1.02,0.7564947127845297,0.6000000000049135,-1.112930851658267,0.0,0.0,0.6000000000049135,-1.112930851658267
```

Using only the Gauss-Seidel solver, or the lossless two-bus case:

```bash
python -m power_flow solve --case three_bus --solver gs --out out/gs
python -m power_flow solve --case two_bus --out out/two_bus
```

Real output for the lossless two-bus case:

```text
power-flow solve
  case          : two_bus
  solver        : newton
  tolerance     : 1e-10
  max_iterations: 1000
  converged     : True
  iterations    : 4
  max_mismatch  : 7.494e-16

Bus results (per unit):
  bus  type          Vm   Va(deg)        Pg        Qg        Pl        Ql
  1    slack    1.00000    0.0000    0.5000    0.2303    0.0000    0.0000
  2    PQ       0.97825   -2.9298   -0.0000    0.0000    0.5000    0.2000

Branch results (per unit):
  from to       Pfrom     Qfrom       Pto       Qto     Ploss     Qloss
  1    2       0.5000    0.2303   -0.5000   -0.2000    0.0000    0.0303

Totals (per unit):
  total gen P : 0.500000
  total load P: 0.500000
  total loss P: 0.000000
  total gen Q : 0.230304
  total load Q: 0.200000
  total loss Q: 0.030304
  slack P     : 0.500000
  slack Q     : 0.230304

  wrote       : out\two_bus\bus_results.csv
  wrote       : out\two_bus\branch_results.csv
  wrote       : out\two_bus\summary.json
```

## The built-in cases

All cases are on a **100 MVA** base with powers in per unit. They are small
enough that Newton-Raphson and Gauss-Seidel agree to about `1e-12`.

**`two_bus`** — a slack bus at `1.0` pu feeding a `0.5 + j0.2` pu PQ load over a
purely reactive `j0.1` pu line. Because the line is lossless it has no real
losses, so the slack must supply exactly the load's real power.

**`three_bus`** — a slack bus at `1.05` pu, one PV generator (`Pg = 0.60`,
`Vm = 1.02`) and one PQ load (`1.10 + j0.50`) connected by three pi-model lines:

| From | To | R | X | B/2 each end |
| --- | --- | --- | --- | --- |
| 1 | 2 | 0.02 | 0.04 | 0.015 |
| 1 | 3 | 0.01 | 0.03 | 0.010 |
| 2 | 3 | 0.0125 | 0.025 | 0.008 |

**`five_bus`** — a slack bus at `1.06` pu, two PV generators (`0.40` and `0.30`
pu at `1.00` pu) and two PQ loads (`0.60 + j0.20` and `0.40 + j0.15`), wired with
six pi-model lines and one off-nominal-ratio transformer (`x = 0.06`, tap
`1.05` on bus 1). The slack supplies the `0.30` pu deficit plus losses.

## Worked example

Consider the lossless radial two-bus system: slack at `V1 = 1.0` pu and a PQ
load `S2 = -(0.5 + j0.2)` pu behind a line of `j0.1` pu.

Because there is no resistance the line dissipates no real power, so
`P1 = -P2 = 0.5` pu: **the slack must supply exactly `0.5` pu**. The CLI
confirms this (`slack P : 0.500000`, `total loss P: 0.000000`).

A purely reactive variant is also exactly solvable by hand. For a load of
`-j0.5` pu on the same `j0.1` pu line the angle stays at zero and the load
voltage solves `V2^2 - V2 + 0.05 = 0`, whose high-voltage root is

```
V2 = (1 + sqrt(0.8)) / 2 = 0.9472135955...
```

and the slack reactive supply is `(1 - V2) / 0.1 = 0.5278640450...` pu. Both the
Newton-Raphson and Gauss-Seidel solvers reproduce these values to `1e-10` (see
`tests/test_newton.py` and `tests/test_gs.py`).

## Library usage

```python
from power_flow.cases import three_bus
from power_flow.ybus import build_ybus, ybus_nonzeros
from power_flow.newton import newton_raphson
from power_flow.gs import gauss_seidel
from power_flow.flow import slack_generation, system_totals

buses, branches = three_bus()
ybus = build_ybus(buses, branches)
print(ybus_nonzeros(ybus))                 # -> 9

nr = newton_raphson(buses, ybus, tolerance=1e-10)
gs = gauss_seidel(buses, ybus, tolerance=1e-10, max_iterations=20000)

print(nr.converged, nr.iterations)         # -> True 3
print([round(v, 6) for v in nr.Vm])        # -> [1.05, 1.02, 1.02083]
print(max(abs(a - b) for a, b in zip(nr.Vm, gs.Vm)) < 1e-8)   # -> True

p, q = slack_generation(buses, ybus, nr.Vm, nr.Va)
print(round(p, 6), round(q, 6))            # -> 0.525756 1.603061
print(system_totals(buses, branches, ybus, nr.Vm, nr.Va)["p_loss"])
```

## Tests

The test suite has **129** `unittest` tests with hand-computed known values:
Y-bus entries of a known small network, a lossless two-bus case where the slack
must supply a specific `P`, a reactive case with the closed-form
`V2 = (1 + sqrt(0.8)) / 2`, the Jacobian checked against finite differences,
the Gaussian elimination (including pivoting and singular matrices), and the
Newton and Gauss-Seidel results agreeing on voltage magnitudes and angles to
about `1e-8`. Run it with:

```bash
python -m unittest discover -s tests -t .
```

Expected result:

```text
Ran 129 tests in ...s

OK
```

On Windows PowerShell, `unittest` writes its progress to stderr, so the shell
may report a non-zero exit code even when the run ends with `OK`; trust the
`OK` line.

## License

MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Emir Erdemir.

## Related repositories

- [signal-lab](https://github.com/emirerdemir1/signal-lab)
- [rlc-response](https://github.com/emirerdemir1/rlc-response)
