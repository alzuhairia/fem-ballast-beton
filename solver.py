'''
FEM solver (Q4 elements) with thermal strain and optional plasticity.
'''
import numpy as np

try:
    from scipy.sparse import lil_matrix, csr_matrix
    from scipy.sparse.linalg import spsolve
    _SCIPY_AVAILABLE = True
except ModuleNotFoundError:
    _SCIPY_AVAILABLE = False

    def lil_matrix(shape):
        return np.zeros(shape, dtype=float)

    def csr_matrix(mat):
        return mat

    def spsolve(A, b):
        return np.linalg.solve(A, b)

from utils import gauss_points, shape_q4, b_matrix, top_nodes_in_band, line_load_weights


class FEMSolver:
    def __init__(self, mesh, constitutive, is_plastic=False, delta_T=0.0, alpha=0.0):
        self.mesh = mesh
        self.constitutive = constitutive
        self.is_plastic = bool(is_plastic)
        self.delta_T = float(delta_T)
        self.alpha = float(alpha)

        self.nodes, self.conn, self.bnds = mesh.generate()
        self.ngp = 4
        if self.is_plastic:
            self.states = [
                self.constitutive.init_gp_state()
                for _ in range(self.conn.shape[0] * self.ngp)
            ]
        else:
            self.states = None

    def assemble(self, U):
        nnode = self.nodes.shape[0]
        ndof = 2 * nnode
        if _SCIPY_AVAILABLE:
            Kglob = lil_matrix((ndof, ndof))
        else:
            Kglob = np.zeros((ndof, ndof))
        f_int = np.zeros(ndof)
        gp_states_new = []

        ip = 0
        for e, enodes in enumerate(self.conn):
            Xe = self.nodes[enodes, :]
            Ke = np.zeros((8, 8))
            fe_int = np.zeros(8)

            for (xi, eta, w) in gauss_points():
                _, dN_dxi = shape_q4(xi, eta)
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
                deps = Bm @ ue

                if self.is_plastic:
                    state = self.states[ip]
                    sig, D_tan, state_new = self.constitutive.stress_update(
                        deps, state, delta_T=self.delta_T, alpha=self.alpha
                    )
                    gp_states_new.append(state_new)
                else:
                    D_tan = self.constitutive.D()
                    sig = self.constitutive.stress(
                        deps, delta_T=self.delta_T, alpha=self.alpha
                    )

                Ke += (Bm.T @ D_tan @ Bm) * detJ * w
                fe_int += (Bm.T @ sig) * detJ * w
                ip += 1

            edofs = []
            for a in range(4):
                na = enodes[a]
                edofs.extend([2 * na, 2 * na + 1])

            for i in range(8):
                I = edofs[i]
                f_int[I] += fe_int[i]
                for j in range(8):
                    Jg = edofs[j]
                    Kglob[I, Jg] += Ke[i, j]

        if _SCIPY_AVAILABLE:
            return csr_matrix(Kglob), f_int, gp_states_new
        return Kglob, f_int, gp_states_new

    def _apply_dirichlet(self, K, rhs):
        fixed = []
        for nid in self.bnds["bottom"]:
            fixed += [(2 * nid, 0.0), (2 * nid + 1, 0.0)]
        for nid in self.bnds["left"]:
            fixed += [(2 * nid, 0.0)]
        for nid in self.bnds["right"]:
            fixed += [(2 * nid, 0.0)]

        if _SCIPY_AVAILABLE:
            K = K.tolil()
            for dof, val in fixed:
                K[dof, :] = 0.0
                K[:, dof] = 0.0
                K[dof, dof] = 1.0
                rhs[dof] = val
            return K.tocsr(), rhs

        for dof, val in fixed:
            K[dof, :] = 0.0
            K[:, dof] = 0.0
            K[dof, dof] = 1.0
            rhs[dof] = val
        return K, rhs

    def _build_load_vector(self, p_total, sleeper_span):
        nnode = self.nodes.shape[0]
        F = np.zeros(2 * nnode)

        top_nodes = self.bnds["top"]
        x_mid = 0.5 * self.mesh.lx
        selected = top_nodes_in_band(self.nodes, top_nodes, x_mid, sleeper_span)
        x_sel = self.nodes[selected, 0]

        weights = line_load_weights(x_sel)
        if weights.sum() > 0.0:
            weights = weights * (sleeper_span / weights.sum())

        for nid, w in zip(selected, weights):
            F[2 * nid + 1] -= p_total * w
        return F, selected

    def run(self, nsteps, p_total, sleeper_span, max_iter=6, tol=1e-9):
        nnode = self.nodes.shape[0]
        U = np.zeros(2 * nnode)

        F_total, traction_nodes = self._build_load_vector(p_total, sleeper_span)

        for step in range(1, nsteps + 1):
            F_step = (step / nsteps) * F_total
            for _ in range(max_iter):
                K, f_int, gp_states_new = self.assemble(U)
                rhs = F_step - f_int
                K_bc, rhs_bc = self._apply_dirichlet(K, rhs)
                du = spsolve(K_bc, rhs_bc)
                U = U + du
                if np.linalg.norm(du) < tol:
                    break
            if self.is_plastic:
                self.states = gp_states_new

        return U, traction_nodes
