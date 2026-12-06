#!/usr/bin/env python3

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


def read_dat(path):
    values = {}
    with open(path, "r") as f:
        for line in f:
            fields = line.strip().split()
            if len(fields) >= 2:
                values[fields[0]] = fields[-1]
    return values


def tfim_analytical_energy(J_eff, h_eff):
    k = np.linspace(0.0, np.pi, 20001)
    J_eff = np.asarray(J_eff)
    h_eff = np.asarray(h_eff)
    eps = np.sqrt(
        J_eff[:, None] ** 2
        + h_eff[:, None] ** 2
        + 2.0 * J_eff[:, None] * h_eff[:, None] * np.cos(k)
    )
    return -np.trapezoid(eps, k, axis=1) / np.pi


def main():
    parser = argparse.ArgumentParser(
        description="Plot energy and polarization versus one TFIM parameter."
    )
    parser.add_argument("parent", nargs="?", default=".", help="Folder containing run subfolders")
    parser.add_argument("--x", default="hx", help="Driving parameter (default: hx)")
    parser.add_argument("--model", default="tfim", help="Model name in params.dat")
    parser.add_argument("--output", default="tfim_sweep.png", help="Output image")
    args = parser.parse_args()

    points = []
    sweep_values = []
    fixed_params = {}

    for params_path in glob.glob(os.path.join(args.parent, "**", "params.dat"), recursive=True):
        params = read_dat(params_path)
        if params.get("model") != args.model:
            continue
        if args.x not in params:
            continue

        x = float(params[args.x])
        sweep_values.append(x)
        fixed_params = params

        result_path = os.path.join(os.path.dirname(params_path), "results.dat")
        if not os.path.isfile(result_path):
            continue

        results = read_dat(result_path)
        if "polarization" not in results:
            continue

        if "energy_per_particle" in results:
            energy = float(results["energy_per_particle"])
        elif "energy" in results:
            if "L" not in params:
                continue
            energy = float(results["energy"]) / float(params["L"])
        else:
            continue

        polarization = abs(float(results["polarization"]))
        points.append((x, energy, polarization))

    if not sweep_values:
        raise SystemExit(
            "No matching TFIM parameters found. "
            "Check the parent folder and --model/--x options."
        )

    points.sort()
    sweep_values.sort()

    if points:
        x = [point[0] for point in points]
        energy = [point[1] for point in points]
        polarization = [point[2] for point in points]
    else:
        x = []
        energy = []
        polarization = []
        print("No results.dat files found; plotting analytical curves only.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)

    if points:
        ax1.plot(x, energy, "o", markersize=4, label="DMRG per site")
        ax2.plot(x, polarization, "o", markersize=4, label="DMRG $|P_z|$")

    ax1.set_xlabel(args.x)
    ax1.set_ylabel("Ground-state energy per site")
    ax1.set_title("Energy")

    ax2.set_xlabel(args.x)
    ax2.set_ylabel("Absolute polarization $|P_z|$")
    ax2.set_title("Polarization")

    # Thermodynamic-limit TFIM curves, using J_eff = -Jz/4 and h_eff = hx/2.
    x_min, x_max = min(sweep_values), max(sweep_values)
    if x_min == x_max:
        padding = abs(x_min) * 0.1 if x_min != 0.0 else 0.1
        x_min -= padding
        x_max += padding
    x_analytical = np.linspace(x_min, x_max, 100)

    if args.x == "hx" and "Jz" in fixed_params:
        J_eff = -float(fixed_params["Jz"])
        J_eff /= 4.0
        h_eff = x_analytical / 2.0
        J_eff_values = np.full_like(h_eff, J_eff)
        hz = float(fixed_params.get("hz", 0.0))

        energy_analytical = tfim_analytical_energy(J_eff_values, h_eff)
        ax1.plot(x_analytical, energy_analytical, "--", color="red",
                 label="Thermodynamic-limit analytical energy")

        if hz == 0.0 and J_eff > 0.0:
            ratio = np.abs(h_eff / J_eff)
            polarization_analytical = np.zeros_like(ratio)
            ordered = ratio < 1.0
            polarization_analytical[ordered] = (
                1.0 - ratio[ordered] ** 2
            ) ** (1.0 / 8.0)
            ax2.plot(x_analytical, polarization_analytical, "--", color="red",
                     label="Analytical $|P_z|$")

    elif args.x == "Jz" and "hx" in fixed_params:
        hx = float(fixed_params["hx"])
        hz = float(fixed_params.get("hz", 0.0))
        J_eff_values = -x_analytical / 4.0
        h_eff = np.full_like(J_eff_values, hx / 2.0)

        if hz == 0.0:
            energy_analytical = tfim_analytical_energy(J_eff_values, h_eff)
            ax1.plot(x_analytical, energy_analytical, "--", color="red",
                     label="Thermodynamic-limit analytical energy")

    ax1.legend()
    ax2.legend()

    fig.tight_layout()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print("Saved plot to", args.output)
    plt.show()


if __name__ == "__main__":
    main()
