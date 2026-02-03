"""
Demo script to run tests and the main simulation in one go.
Useful for live presentation in front of a professor.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def check_dependency(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== {label} ===")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] Step failed: {label}")
        sys.exit(result.returncode)
    print(f"[OK] {label}")


def check_outputs(results_dir: Path) -> None:
    print("\n=== Verification des sorties ===")
    expected = [
        "U_concrete.csv",
        "U_ballast.csv",
        "disp_top_comparison.png",
        "disp_field_concrete.png",
        "disp_field_ballast.png",
        "von_mises_concrete.png",
        "von_mises_ballast.png",
    ]

    missing = []
    for name in expected:
        path = results_dir / name
        if not path.exists():
            missing.append(name)
            continue
        size_kb = path.stat().st_size / 1024.0
        print(f"- {name} : OK ({size_kb:.1f} KB)")

    if missing:
        print("\n[WARNING] Fichiers manquants :")
        for name in missing:
            print(f"- {name}")
    else:
        print("\nTous les fichiers attendus sont presents.")

    print(f"\nDossier results : {results_dir.resolve()}")


def main() -> None:
    print("Demonstration FEM 2D - Ballast vs Beton")
    print("--------------------------------------")

    print("\nVerification des dependances :")
    print(f"- numpy : {'OK' if check_dependency('numpy') else 'ABSENT'}")
    print(f"- matplotlib : {'OK' if check_dependency('matplotlib') else 'ABSENT'}")
    print(f"- scipy (optionnel) : {'OK' if check_dependency('scipy') else 'ABSENT'}")

    run_step("Tests", [sys.executable, "tests.py"])
    run_step("Simulation principale", [sys.executable, "main.py"])

    results_dir = Path("results")
    check_outputs(results_dir)

    print("\nDemonstration terminee. L'app tourne correctement.")


if __name__ == "__main__":
    main()
