'''
Main entry point for the academic FEM project.
Runs two simulations (ballast vs concrete) with thermal strain.
'''
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from model import Mesh, LinearElastic, CrushableCap
from utils import b_matrix, shape_q4
from solver import FEMSolver


def run_case(mesh, material, is_plastic, delta_T, alpha, p_total, sleeper_span, nsteps):
    solver = FEMSolver(
        mesh=mesh,
        constitutive=material,
        is_plastic=is_plastic,
        delta_T=delta_T,
        alpha=alpha,
    )
    U, _ = solver.run(nsteps=nsteps, p_total=p_total, sleeper_span=sleeper_span)
    return U


def plot_vertical_displacement_field(mesh, U, title, path):
    nodes = mesh.nodes
    uy = U[1::2]

    triangles = []
    for elem in mesh.conn:
        n0, n1, n2, n3 = elem
        triangles.append([n0, n1, n2])
        triangles.append([n0, n2, n3])

    triang = mtri.Triangulation(
        nodes[:, 0], nodes[:, 1], triangles=np.array(triangles, dtype=int)
    )

    plt.figure(figsize=(6.5, 3.8))
    levels = 20
    field = plt.tricontourf(triang, uy, levels=levels, cmap="viridis")
    plt.colorbar(field, label="uy (m)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(title)
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def von_mises_from_stress(sig, nu=None, plane_strain=True):
    sxx, syy, sxy = sig
    if plane_strain:
        if nu is None:
            raise ValueError("nu is required for plane strain von Mises.")
        szz = nu * (sxx + syy)
    else:
        szz = 0.0
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * sxy**2
    )


def compute_von_mises_field(mesh, U, material, delta_T, alpha):
    vm_elem = np.zeros(mesh.conn.shape[0])

    for e, enodes in enumerate(mesh.conn):
        Xe = mesh.nodes[enodes, :]
        _, dN_dxi = shape_q4(0.0, 0.0)
        J = dN_dxi.T @ Xe
        detJ = np.linalg.det(J)
        if detJ <= 0:
            raise RuntimeError(
                f"Non-positive Jacobian for element {e} (detJ={detJ})"
            )
        invJ = np.linalg.inv(J)
        dN_dx = dN_dxi @ invJ
        Bm = b_matrix(dN_dx)

        ue = np.zeros(8)
        for a in range(4):
            na = enodes[a]
            ue[2 * a] = U[2 * na]
            ue[2 * a + 1] = U[2 * na + 1]
        strain = Bm @ ue

        if hasattr(material, "stress"):
            sig = material.stress(strain, delta_T=delta_T, alpha=alpha)
            nu = getattr(material, "nu", None)
            plane_strain = getattr(material, "plane_strain", True)
        elif hasattr(material, "_elastic_matrices"):
            D_el, _, _, nu = material._elastic_matrices(0.0)
            eps_th = np.array([1.0, 1.0, 0.0]) * alpha * delta_T
            sig = D_el @ (strain - eps_th)
            plane_strain = True
        else:
            raise NotImplementedError(
                "Von Mises post-processing requires a linear elastic law."
            )

        vm_elem[e] = von_mises_from_stress(sig, nu=nu, plane_strain=plane_strain)

    return vm_elem


def plot_von_mises_field(mesh, vm_elem, title, path):
    nodes = mesh.nodes
    triangles = []
    values = []
    for elem, vm in zip(mesh.conn, vm_elem):
        n0, n1, n2, n3 = elem
        triangles.append([n0, n1, n2])
        triangles.append([n0, n2, n3])
        values.append(vm)
        values.append(vm)

    triang = mtri.Triangulation(
        nodes[:, 0], nodes[:, 1], triangles=np.array(triangles, dtype=int)
    )
    values = np.array(values, dtype=float) / 1.0e6  # Pa -> MPa

    plt.figure(figsize=(6.5, 3.8))
    field = plt.tripcolor(triang, facecolors=values, shading="flat", cmap="magma")
    plt.colorbar(field, label="Von Mises (MPa)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(title)
    plt.gca().set_aspect("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    # Geometry and mesh (from the specification)
    lx, ly = 0.8, 0.35
    nx, ny = 32, 14
    mesh = Mesh(lx, ly, nx, ny)

    # Loading and thermal parameters
    p_total = 300e3  # N/m
    sleeper_span = 0.25  # m
    delta_T = 5.0  # degC (moderate thermal variation)

    # Materials
    concrete = LinearElastic(E=30e9, nu=0.2, plane_strain=True)
    use_plastic_ballast = False
    if use_plastic_ballast:
        ballast = CrushableCap(
            E0=3.0e8,
            nu0=0.30,
            M=1.2,
            pc0=2.0e5,
            X=2.0e5,
            H_cap=2.0e5,
            m_soft=4.0,
            kB=1.0,
        )
        ballast_is_plastic = True
    else:
        ballast = LinearElastic(E=5.0e8, nu=0.30, plane_strain=True)
        ballast_is_plastic = False

    alpha_concrete = 1.0e-5
    alpha_ballast = 1.2e-5

    nsteps = 12

    U_conc = run_case(
        mesh=mesh,
        material=concrete,
        is_plastic=False,
        delta_T=delta_T,
        alpha=alpha_concrete,
        p_total=p_total,
        sleeper_span=sleeper_span,
        nsteps=nsteps,
    )
    U_ball = run_case(
        mesh=mesh,
        material=ballast,
        is_plastic=ballast_is_plastic,
        delta_T=delta_T,
        alpha=alpha_ballast,
        p_total=p_total,
        sleeper_span=sleeper_span,
        nsteps=nsteps,
    )

    # Extract top line displacements
    top_nodes = mesh.bnds["top"]
    x_top = mesh.nodes[top_nodes, 0]
    uy_conc = U_conc[2 * top_nodes + 1]
    uy_ball = U_ball[2 * top_nodes + 1]

    # Sort for plotting
    order = np.argsort(x_top)
    x_plot = x_top[order]
    uy_conc_plot = uy_conc[order]
    uy_ball_plot = uy_ball[order]

    # Save results
    outdir = Path("results")
    outdir.mkdir(exist_ok=True)
    np.savetxt(outdir / "U_concrete.csv", U_conc, delimiter=",")
    np.savetxt(outdir / "U_ballast.csv", U_ball, delimiter=",")

    plt.figure(figsize=(7, 3.5))
    plt.plot(x_plot, uy_conc_plot, marker="o", label="Concrete (linear)")
    plt.plot(x_plot, uy_ball_plot, marker="s", label="Ballast (crushable-cap)")
    plt.xlabel("x (m)")
    plt.ylabel("Vertical displacement uy (m)")
    plt.title("Top line displacement comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "disp_top_comparison.png", dpi=200)
    plt.close()

    plot_vertical_displacement_field(
        mesh,
        U_conc,
        title="Vertical displacement field (concrete)",
        path=outdir / "disp_field_concrete.png",
    )
    plot_vertical_displacement_field(
        mesh,
        U_ball,
        title="Vertical displacement field (ballast)",
        path=outdir / "disp_field_ballast.png",
    )

    vm_conc = compute_von_mises_field(
        mesh, U_conc, concrete, delta_T=delta_T, alpha=alpha_concrete
    )
    vm_ball = compute_von_mises_field(
        mesh, U_ball, ballast, delta_T=delta_T, alpha=alpha_ballast
    )

    plot_von_mises_field(
        mesh,
        vm_conc,
        title="Von Mises stress field (concrete)",
        path=outdir / "von_mises_concrete.png",
    )
    plot_von_mises_field(
        mesh,
        vm_ball,
        title="Von Mises stress field (ballast)",
        path=outdir / "von_mises_ballast.png",
    )

    # Simple console summary
    print("Max downward uy (concrete):", float(np.min(uy_conc_plot)))
    print("Max downward uy (ballast):", float(np.min(uy_ball_plot)))
    print("Results saved in:", outdir.resolve())


if __name__ == "__main__":
    main()
