# Lumerical Photonic Reservoir Optimization (INTERCONNECT + Optuna CMA-ES)

This repository provides a Python workflow to **run Lumerical INTERCONNECT simulations** via `lumapi` and **optimize a photonic reservoir circuit** using **Optuna + CMA-ES**, targeting a minimum **BER (bit error rate)**.

The optimization alternates between:
- **DC amplitude vector**: `DC_1 ... DC_16` (`amplitude`)
- **Delay vector**: `DLY_1 ... DLY_16` (`delay`)

For each candidate configuration, the script:
1. runs INTERCONNECT simulations (fiber test + reservoir test),
2. reads the exported CSV waveform,
3. performs a **threshold sweep** to minimize BER,
4. stores Optuna studies in a persistent SQLite database (resume supported).

---

## Current Repository Structure

```

lumerical-photonic-reservoir/
├── circuit-test.py
├── opticalfibertest.icp
├── reservoirtest.icp
├── sequence.dat
└── reservoirtest/
└── (INTERCONNECT exported CSV files, e.g. pin_1_output.csv)

````

> The `.ich/.icd` files can remain in the repo, but the script mainly uses the `.icp` project files.

---

## Requirements

### Software
- Windows with **Lumerical INTERCONNECT** installed (example: v241)
- Python 3.8+ (recommended)

### Python Packages
- numpy
- pandas
- matplotlib
- optuna

Install:
```bash
pip install numpy pandas matplotlib optuna
````

> `lumapi` is provided by Lumerical and is not installable via pip.

---

## Setup

### 1) Configure the `lumapi` import path

In `circuit-test.py`:

```python
sys.path.append(r"C:\Program Files\Lumerical\v241\api\python")
import lumapi
```

Update the path if your Lumerical installation directory/version is different.

### 2) INTERCONNECT project files

The script expects these files in the repository root:

* `opticalfibertest.icp`
* `reservoirtest.icp`

The script reads the reservoir output waveform from:

* `./reservoirtest/pin_1_output.csv`

> Make sure your INTERCONNECT project exports the CSV monitor output with the same path and filename.

---

## How to Run

From the repository root:

```bash
python circuit-test.py
```

The default entry point runs 10 optimization cycles:

```python
if __name__ == '__main__':
    circuit_test = CircuitTest()
    circuit_test.net_init()
    circuit_test.cross_optimization(n_cycle=10)
```

Generated/updated files during runs:

* `sequence.dat` — input bit sequence written for INTERCONNECT
* `reservoir_optuna.db` — Optuna SQLite database (created automatically)
* `result.txt` — best configuration found so far (updated when improved)

---

## Notes

* Optuna uses persistent SQLite storage (`reservoir_optuna.db`) so experiments can be resumed.
* To restart from scratch, delete `reservoir_optuna.db`.
* The reservoir interconnection topology used in this project is inspired by work from the Photonics Research Group at Ghent University / imec (Prof. Peter Bienstman).

---

## Attribution

If you use or adapt this code, please acknowledge this GitHub repository and the author.

## License

MIT License.