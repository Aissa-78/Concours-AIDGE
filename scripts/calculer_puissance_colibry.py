"""Intègre une trace électrique exportée vers un CSV à colonnes explicites."""
import argparse
import csv
import json
import math
from pathlib import Path


def integrate(stream, fixed_voltage=None, *, shunt_ohms=None, shunt_zero_mv=0.0):
    rows = csv.DictReader(stream)
    columns = set(rows.fieldnames or ())
    two_channels = shunt_ohms is not None and {"amont_V", "carte_V"} <= columns
    if two_channels and fixed_voltage is not None:
        raise ValueError("Les deux voies fournissent déjà la tension réelle de la carte.")
    if shunt_ohms is not None and (not math.isfinite(shunt_ohms) or shunt_ohms <= 0):
        raise ValueError("La résistance du shunt doit être positive et finie.")
    if not math.isfinite(shunt_zero_mv) or (shunt_ohms is None and shunt_zero_mv):
        raise ValueError("Le décalage de zéro nécessite une mesure au shunt.")

    required = {"temps_s"}
    if two_channels:
        required.update(("amont_V", "carte_V"))
    else:
        required.add("shunt_V" if shunt_ohms is not None else "courant_mA")
        if fixed_voltage is None:
            required.add("tension_V")
    if not required <= columns:
        raise ValueError(f"Colonnes requises {', '.join(sorted(required))}")

    first_time = previous = None
    energy_mj = charge_mc = 0.0
    peak_mw = -math.inf
    min_voltage = math.inf
    count = 0
    for row in rows:
        try:
            t = float(row["temps_s"])
            if two_channels:
                voltage = float(row["carte_V"])
                drop = float(row["amont_V"]) - voltage
            else:
                voltage = fixed_voltage if fixed_voltage is not None else float(row["tension_V"])
                drop = float(row["shunt_V"]) if shunt_ohms is not None else 0
            current = ((1000 * drop - shunt_zero_mv) / shunt_ohms
                       if shunt_ohms is not None else float(row["courant_mA"]))
        except (ValueError, TypeError) as error:
            raise ValueError(f"Valeur non numérique à la ligne {rows.line_num}") from error
        power = voltage * current
        if not (math.isfinite(t) and math.isfinite(power) and voltage > 0):
            raise ValueError(f"Échantillon invalide à la ligne {rows.line_num}")
        if previous is None:
            first_time = t
        else:
            previous_time, previous_power, previous_current = previous
            if t <= previous_time:
                raise ValueError("Temps non strictement croissants.")
            dt = t - previous_time
            energy_mj += (power + previous_power) * dt / 2
            charge_mc += (current + previous_current) * dt / 2
        previous = t, power, current
        peak_mw = max(peak_mw, power)
        min_voltage = min(min_voltage, voltage)
        count += 1
    if count < 2:
        raise ValueError("Deux échantillons au minimum.")
    duration = previous[0] - first_time
    result = dict(duration_s=duration, samples=count, energy_mJ=energy_mj,
                  mean_mW=energy_mj/duration, peak_sample_mW=peak_mw, fixed_voltage_V=fixed_voltage)
    result.update(mean_current_mA=charge_mc/duration, min_board_voltage_V=min_voltage)
    if shunt_ohms is not None:
        result.update(shunt_ohm=shunt_ohms, shunt_zero_mV=shunt_zero_mv)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--tension-v", type=float, help="Tension effectivement maintenue à l’entrée de la carte")
    parser.add_argument("--shunt-ohm", type=float, help="Valeur mesurée de la résistance en ohms")
    parser.add_argument("--zero-shunt-mv", type=float, default=0,
                        help="Décalage mesuré avec les deux pointes au même potentiel, en mV")
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8-sig", newline="") as stream:
            measured = integrate(stream, args.tension_v, shunt_ohms=args.shunt_ohm,
                                 shunt_zero_mv=args.zero_shunt_mv)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(measured, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
