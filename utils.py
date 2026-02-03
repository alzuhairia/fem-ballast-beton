'''
Numerical utilities for Q4 elements and load distribution.
'''
import numpy as np


def gauss_points():
    g = 1.0 / np.sqrt(3.0)
    return [(-g, -g, 1.0), (g, -g, 1.0), (g, g, 1.0), (-g, g, 1.0)]


def shape_q4(xi, eta):
    N = 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ]
    )
    dN_dxi = 0.25 * np.array(
        [
            [-(1.0 - eta), -(1.0 - xi)],
            [(1.0 - eta), -(1.0 + xi)],
            [(1.0 + eta), (1.0 + xi)],
            [-(1.0 + eta), (1.0 - xi)],
        ]
    )
    return N, dN_dxi


def b_matrix(dN_dx):
    B = np.zeros((3, 8))
    for a in range(4):
        B[0, 2 * a] = dN_dx[a, 0]
        B[1, 2 * a + 1] = dN_dx[a, 1]
        B[2, 2 * a] = dN_dx[a, 1]
        B[2, 2 * a + 1] = dN_dx[a, 0]
    return B


def top_nodes_in_band(nodes, top_nodes, x_mid, span):
    x = nodes[top_nodes, 0]
    mask = np.abs(x - x_mid) <= 0.5 * span
    selected = np.array(top_nodes)[mask]
    if selected.size == 0:
        idx = int(np.argmin(np.abs(x - x_mid)))
        selected = np.array([top_nodes[idx]])
    return selected


def line_load_weights(x_coords):
    x_coords = np.asarray(x_coords, dtype=float)
    n = x_coords.size
    if n == 1:
        return np.array([1.0])
    order = np.argsort(x_coords)
    xs = x_coords[order]
    w = np.zeros(n)
    w[0] = 0.5 * (xs[1] - xs[0])
    w[-1] = 0.5 * (xs[-1] - xs[-2])
    for i in range(1, n - 1):
        w[i] = 0.5 * (xs[i + 1] - xs[i - 1])
    w_full = np.zeros(n)
    w_full[order] = w
    return w_full
