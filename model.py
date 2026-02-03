'''
Mesh and material models for a 2D FEM project (Q4 elements).
'''
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    lx: float
    ly: float
    nx: int
    ny: int
    nodes: np.ndarray = field(init=False)
    conn: np.ndarray = field(init=False)
    bnds: dict = field(init=False)

    def __post_init__(self):
        self._build_rect_mesh()

    def _build_rect_mesh(self):
        x = np.linspace(0.0, self.lx, self.nx + 1)
        y = np.linspace(0.0, self.ly, self.ny + 1)
        xv, yv = np.meshgrid(x, y, indexing="xy")
        self.nodes = np.column_stack([xv.ravel(), yv.ravel()])

        conn = []
        for j in range(self.ny):
            for i in range(self.nx):
                n0 = j * (self.nx + 1) + i
                n1 = n0 + 1
                n3 = n0 + (self.nx + 1)
                n2 = n3 + 1
                conn.append([n0, n1, n2, n3])
        self.conn = np.array(conn, dtype=int)

        tol = 1e-12
        left = np.where(np.isclose(self.nodes[:, 0], 0.0, atol=tol))[0]
        right = np.where(np.isclose(self.nodes[:, 0], self.lx, atol=tol))[0]
        bottom = np.where(np.isclose(self.nodes[:, 1], 0.0, atol=tol))[0]
        top = np.where(np.isclose(self.nodes[:, 1], self.ly, atol=tol))[0]
        self.bnds = {"left": left, "right": right, "bottom": bottom, "top": top}

    def generate(self):
        return self.nodes, self.conn, self.bnds


class LinearElastic:
    def __init__(self, E, nu, plane_strain=True):
        self.E = float(E)
        self.nu = float(nu)
        self.plane_strain = bool(plane_strain)

    def D(self):
        E, nu = self.E, self.nu
        if self.plane_strain:
            c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            D = c * np.array(
                [
                    [1.0 - nu, nu, 0.0],
                    [nu, 1.0 - nu, 0.0],
                    [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
                ]
            )
        else:
            c = E / (1.0 - nu**2)
            D = c * np.array(
                [
                    [1.0, nu, 0.0],
                    [nu, 1.0, 0.0],
                    [0.0, 0.0, (1.0 - nu) / 2.0],
                ]
            )
        return D

    def stress(self, deps, delta_T=0.0, alpha=0.0):
        eps_th = np.array([1.0, 1.0, 0.0]) * alpha * delta_T
        return self.D() @ (deps - eps_th)


class CrushableCap:
    def __init__(self, E0, nu0, M, pc0, X, H_cap, m_soft, kB):
        self.E0 = float(E0)
        self.nu0 = float(nu0)
        self.M = float(M)
        self.pc0 = float(pc0)
        self.X = float(X)
        self.H_cap = float(H_cap)
        self.m_soft = float(m_soft)
        self.kB = float(kB)

    def init_gp_state(self):
        return {"eps_p": np.zeros(3), "evp": 0.0, "pc": self.pc0, "B": 0.0}

    def _elastic_matrices(self, Bidx):
        E0, nu0 = self.E0, self.nu0
        K0 = E0 / (3.0 * (1.0 - 2.0 * nu0))
        G0 = E0 / (2.0 * (1.0 + nu0))
        K = K0 / (1.0 + self.m_soft * Bidx)

        E = 9.0 * K * G0 / (3.0 * K + G0 + 1e-20)
        nu = (3.0 * K - 2.0 * G0) / (2.0 * (3.0 * K + G0) + 1e-20)
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu) + 1e-20)
        D = c * np.array(
            [
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
            ]
        )
        return D, K, G0, nu

    @staticmethod
    def _inv3_from_plane_strain(sig, nu):
        sxx, syy, sxy = sig
        szz = nu * (sxx + syy)
        p = (sxx + syy + szz) / 3.0
        sdev = np.array([sxx, syy, szz]) - p * np.ones(3)
        J2 = 0.5 * (
            (sdev[0] - sdev[1]) ** 2
            + (sdev[1] - sdev[2]) ** 2
            + (sdev[2] - sdev[0]) ** 2
        )
        q = np.sqrt(max(0.0, 3.0 * J2))
        return p, q

    def stress_update(self, deps, state, delta_T=0.0, alpha=0.0):
        D_el, K, G, nu = self._elastic_matrices(state["B"])
        eps_th = np.array([1.0, 1.0, 0.0]) * alpha * delta_T
        sig_tr = D_el @ (deps - eps_th)

        p_tr, q_tr = self._inv3_from_plane_strain(sig_tr, nu)
        pc = state["pc"]
        X = max(self.X, 1e-12)
        f_tr = (p_tr - pc) ** 2 / (X**2) + (q_tr / (self.M * max(pc, 1e-12))) ** 2 - 1.0

        if f_tr <= 0.0:
            return sig_tr, D_el, state

        lam = 0.0
        p = p_tr
        q = q_tr
        pc_loc = pc
        for _ in range(40):
            a = 1.0
            b = 0.2
            dp_dlam = -a * K
            dq_dlam = -b * 3.0 * G
            dpc_dlam = self.H_cap * a

            p = p_tr + dp_dlam * lam
            q = q_tr + dq_dlam * lam
            pc_loc = pc + dpc_dlam * lam

            f = (p - pc_loc) ** 2 / (X**2) + (
                q / (self.M * max(pc_loc, 1e-12))
            ) ** 2 - 1.0
            if abs(f) < 1e-9:
                break

            df_dlam = (
                (2.0 * (p - pc_loc) / X**2) * (dp_dlam - dpc_dlam)
                + 2.0
                * q
                / (self.M**2 * max(pc_loc, 1e-12) ** 2)
                * dq_dlam
                - 2.0
                * q
                * q
                / (self.M**2 * max(pc_loc, 1e-12) ** 3)
                * dpc_dlam
            )
            dlam = -f / (df_dlam + 1e-16)
            if abs(dlam) > 1.0:
                dlam = np.sign(dlam) * 1.0
            lam += dlam

        sxx_tr, syy_tr, sxy_tr = sig_tr
        p_tr_local = p_tr
        dev_tr = np.array([sxx_tr - p_tr_local, syy_tr - p_tr_local, sxy_tr])
        scale_q = q / q_tr if q_tr > 1e-12 else 0.0
        dev_upd = dev_tr * scale_q
        sxx = p + dev_upd[0]
        syy = p + dev_upd[1]
        sxy = dev_upd[2]
        sig = np.array([sxx, syy, sxy])

        devp = max(0.0, lam)
        evp_new = state["evp"] + devp
        B_new = min(0.999, state["B"] + self.kB * devp)
        pc_new = max(self.pc0, pc + self.H_cap * devp)
        state_upd = {
            "eps_p": state["eps_p"],
            "evp": evp_new,
            "pc": pc_new,
            "B": B_new,
        }
        D_upd, _, _, _ = self._elastic_matrices(B_new)
        return sig, D_upd, state_upd
