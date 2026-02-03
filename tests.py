'''
Simple checks for the FEM project.
Run: python tests.py
'''
import numpy as np

from model import Mesh, LinearElastic
from solver import FEMSolver
from utils import shape_q4


def test_shape_partition():
    xi, eta = 0.2, -0.5
    N, _ = shape_q4(xi, eta)
    assert abs(np.sum(N) - 1.0) < 1e-12


def test_mesh_counts():
    mesh = Mesh(1.0, 1.0, 2, 1)
    assert mesh.nodes.shape == (6, 2)
    assert mesh.conn.shape == (2, 4)


def test_linear_run():
    mesh = Mesh(1.0, 0.5, 2, 1)
    mat = LinearElastic(E=100e6, nu=0.3)
    solver = FEMSolver(mesh, mat, is_plastic=False, delta_T=0.0, alpha=0.0)
    U, _ = solver.run(nsteps=1, p_total=1e3, sleeper_span=0.5, max_iter=2)
    assert np.isfinite(U).all()


def main():
    test_shape_partition()
    test_mesh_counts()
    test_linear_run()
    print("All tests passed.")


if __name__ == "__main__":
    main()
