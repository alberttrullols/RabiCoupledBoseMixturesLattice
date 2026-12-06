#!/usr/bin/env python3

import argparse

import matplotlib.pyplot as plt
import numpy as np


def analytical_energy(J_eff, h_eff):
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
        description="Plot analytical TFIM energy and polarization along a parameter range."
    )
    parser.add_argument("--vary", choices=("hx", "Jz"), default="hx")
    parser.add_argument("--range", nargs=3, type=float, metavar=("MIN", "MAX", "POINTS"))
    parser.add_argument("--Jz", type=float, default=-1.0, help="Fixed Jz for an hx sweep")
    parser.add_argument("--hx", type=float, default=0.5, help="Fixed hx for a Jz sweep")
    parser.add_argument("--output", default="tfim_analytical.png")
    args = parser.parse_args()

    if args.range is None:
        x_values = np.linspace(0.0, 1.0, 100) if args.vary == "hx" else np.linspace(-2.0, 0.0, 100)
    else:
        minimum, maximum, points = args.range
        x_values = np.linspace(minimum, maximum, int(points))

    if args.vary == "hx":
        J_eff = np.full_like(x_values, -args.Jz / 4.0)
        h_eff = x_values / 2.0
        x_label = "$h_x$"
    else:
        J_eff = -x_values / 4.0
        h_eff = np.full_like(x_values, args.hx / 2.0)
        x_label = "$J_z$"

    energy = analytical_energy(J_eff, h_eff)

    polarization = np.zeros_like(x_values)
    for i, (J, h) in enumerate(zip(J_eff, h_eff)):
        if J > 0.0:
            ratio = abs(h / J)
            if ratio < 1.0:
                polarization[i] = (1.0 - ratio ** 2) ** (1.0 / 8.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)

    ax1.plot(x_values, energy, "--", color="red",
             label="Thermodynamic-limit energy")
    ax1.set_xlabel(x_label)
    ax1.set_ylabel("Energy per site")
    ax1.set_title("Analytical ground-state energy")

    ax2.plot(x_values, polarization, "--", color="red",
             label="Analytical $|P_z|$")
    ax2.set_xlabel(x_label)
    ax2.set_ylabel("Absolute polarization")
    ax2.set_title("Analytical polarization")

    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print("Saved plot to", args.output)
    plt.show()


if __name__ == "__main__":
    main()
