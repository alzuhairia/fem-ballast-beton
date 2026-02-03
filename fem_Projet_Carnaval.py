# FEM Ballast vs Concrete (2D) with PCM inclusion (adapted)
# Author: MWISENEZA Chance ;) + adaptation for PCM study
# Date (modified): 2025-09-17 (this adapted version)

from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import os

# -----------------------------
# (Keep Mesh, gauss_points, shape_Q4, B_matrix, LinearElastic, CrushableCap, FEMSolver definitions)
# -- For brevity assume they are identical to your original script until the FEMSolver class,
#    with the following modifications below to support per-element constitutives.
#
# I'll re-define only modified/added parts here (so paste whole earlier code and replace FEMSolver with the one below).
# -----------------------------

# --- New dataclass to describe PCM candidate (for parametric runs) ---
@dataclass
class PCMMaterial:
    name: str
    Tm: float             # melting temp (°C)
    cp: float             # specific heat (J/kg.K)  (for record / future extension)
    latent: float         # latent heat (J/kg)
    rho: float            # density (kg/m3)
    k: float              # thermal conductivity (W/m.K)
    E_solid: float        # effective Young in solid (Pa)
    E_liquid: float       # effective (very low) Young in liquid (Pa)
    nu: float = 0.3
    alpha_solid: float = 1e-5
    alpha_liquid: float = 5e-5

    def phase_at(self, T_amb):
        """Return 'solid' or 'liquid' depending on ambient T and Tm (binary decision)."""
        return 'liquid' if T_amb >= self.Tm else 'solid'

# -----------------------------
# Modified FEMSolver that uses per-element constitutive objects
# -----------------------------
class FEMSolverPerElement:
    def __init__(self, mesh: Mesh, element_constitutives, is_plastic_flags,
                 delta_T=0.0, element_alphas=None):
        """
        element_constitutives: list of constitutive objects per element (len = n_elem)
        is_plastic_flags: list of booleans per element (if true, constitutive has init_gp_state & stress_update)
        element_alphas: list or scalar for thermal expansion alpha per element (if None use 0)
        """
        self.mesh = mesh
        self.nodes, self.conn, self.bnds = mesh.generate()
        self.element_constitutives = element_constitutives
        self.is_plastic_flags = is_plastic_flags
        self.delta_T = delta_T
        if element_alphas is None:
            self.element_alphas = [0.0]*len(self.conn)
        elif isinstance(element_alphas, (float,int)):
            self.element_alphas = [float(element_alphas)]*len(self.conn)
        else:
            self.element_alphas = element_alphas

        self.ngp = 4
        # init gp states only for plastic elements
        self.states = []
        for e, pflag in enumerate(is_plastic_flags):
            if pflag:
                constit = element_constitutives[e]
                for _ in range(self.ngp):
                    self.states.append(constit.init_gp_state())
            else:
                for _ in range(self.ngp):
                    self.states.append(None)

    def assemble(self, U):
        nnode = self.nodes.shape[0]
        ndof = 2 * nnode
        Kglob = lil_matrix((ndof, ndof))
        R = np.zeros(ndof)
        gp_states_new = []
        ip = 0  # global gp index
        for e, enodes in enumerate(self.conn):
            Xe = self.nodes[enodes, :]  # 4x2
            Ke = np.zeros((8,8))
            Re = np.zeros(8)
            constit = self.element_constitutives[e]
            is_plastic = self.is_plastic_flags[e]
            alpha_e = self.element_alphas[e]
            for (xi, eta, w) in gauss_points():
                N, dN_dxi = shape_Q4(xi, eta)
                J = dN_dxi.T @ Xe  # 2x2
                detJ = np.linalg.det(J)
                if detJ <= 0:
                    raise RuntimeError(f"Jacobian non-positif pour l'élément {e} (detJ={detJ})")
                invJ = np.linalg.inv(J)
                dN_dx = dN_dxi @ invJ  # (4,2)
                Bm = B_matrix(dN_dx)
                ue = np.zeros(8)
                for a in range(4):
                    na = enodes[a]
                    ue[2*a  ] = U[2*na  ]
                    ue[2*a+1] = U[2*na+1]
                deps = Bm @ ue
                if is_plastic:
                    state = self.states[ip]
                    sig, D_tan, state_new = constit.stress_update(deps, state,
                                                                 delta_T=self.delta_T,
                                                                 alpha=alpha_e)
                    gp_states_new.append(state_new)
                else:
                    D_tan = constit.D()
                    sig = constit.stress(deps, self.delta_T, alpha=alpha_e)
                    gp_states_new.append(None)
                Ke += (Bm.T @ D_tan @ Bm) * detJ * w
                Re += (Bm.T @ sig) * detJ * w
                ip += 1
            # assembler
            edofs = []
            for a in range(4):
                na = enodes[a]
                edofs += [2*na, 2*na+1]
            for i in range(8):
                I = edofs[i]
                R[I] += Re[i]
                for j in range(8):
                    Jg = edofs[j]
                    Kglob[I, Jg] += Ke[i,j]
        return csr_matrix(Kglob), R, gp_states_new

    def apply_bcs_and_loads(self, K, R, traction_nodes, F_node_increment):
        # applique traction (vertical) répartie sur nodal list
        for nid in traction_nodes:
            R[2*nid+1] -= F_node_increment
        # conditions aux limites : encastrements simples sur bottom en u_x,u_y,
        # et support latéral sur left/right en u_x
        fixed = []
        for nid in self.bnds['bottom']:
            fixed += [(2*nid, 0.0), (2*nid+1, 0.0)]
        for nid in self.bnds['left']:
            fixed += [(2*nid, 0.0)]
        for nid in self.bnds['right']:
            fixed += [(2*nid, 0.0)]
        K = K.tolil()
        for dof, val in fixed:
            K[dof,:] = 0.0
            K[:,dof] = 0.0
            K[dof,dof] = 1.0
            R[dof] = val
        return K.tocsr(), R

    def run(self, nsteps, p_total, sleeper_span):
        nnode = self.nodes.shape[0]
        U = np.zeros(2*nnode)
        top_nodes = self.bnds['top']
        x_top = self.nodes[top_nodes,0]
        xmid = 0.5 * self.mesh.lx
        mask = (np.abs(x_top - xmid) <= 0.5 * sleeper_span)
        traction_nodes = list(np.array(top_nodes)[mask])
        if len(traction_nodes) < 1:
            idx = np.argmin(np.abs(x_top - xmid))
            traction_nodes = [top_nodes[idx]]

        x_sorted = np.sort(self.nodes[top_nodes,0])
        if x_sorted.size > 1:
            dx = np.unique(np.diff(x_sorted)).mean()
        else:
            dx = self.mesh.lx

        F_node_total = p_total * dx
        for step in range(1, nsteps+1):
            K, R, gp_states_new = self.assemble(U*0.0)
            K, R = self.apply_bcs_and_loads(K, R, traction_nodes, F_node_total / nsteps)
            U = spsolve(K, R)
            # update gp states (for plastic elements only)
            self.states = gp_states_new
        return U, self.nodes[top_nodes,1], self.nodes[top_nodes,0], top_nodes

# -----------------------------
# Utility to create per-element constitutive list given PCM placement
# -----------------------------
def build_element_constitutives(mesh: Mesh, ballast_constit, concrete_constit, pcm: PCMMaterial,
                                ambient_T, sleeper_band_center_x, sleeper_span_x, pcm_width):
    """
    - Elements whose centroid is inside sleeper_band (centered at sleeper_band_center_x with half-width sleeper_span_x/2)
      will be considered 'sleeper elements'.
    - A central sub-band inside the sleeper of width pcm_width will be assigned PCM constitutive.
    - Elsewhere: ballast_constit or concrete_constit (for simplicity, use concrete for sleeper substrate).
    Returns:
      constit_list, is_plastic_flags, element_alphas
    """
    ne = mesh.conn.shape[0]
    constit_list = []
    is_plastic = []
    alphas = []
    # decide phase of PCM
    phase = pcm.phase_at(ambient_T)
    E_pcm = pcm.E_solid if phase == 'solid' else pcm.E_liquid
    nu_pcm = pcm.nu
    alpha_pcm = pcm.alpha_solid if phase == 'solid' else pcm.alpha_liquid
    # build constitutive objects
    pcm_constit = LinearElastic(E_pcm, nu_pcm)
    # choose which elements are sleeper/pcm by centroid
    centroids = np.zeros((ne,2))
    for e,enodes in enumerate(mesh.conn):
        coords = mesh.nodes[enodes,:]
        centroids[e,:] = coords.mean(axis=0)
    # define bands
    left = sleeper_band_center_x - 0.5*sleeper_span_x
    right = sleeper_band_center_x + 0.5*sleeper_span_x
    pcm_left = sleeper_band_center_x - 0.5*pcm_width
    pcm_right = sleeper_band_center_x + 0.5*pcm_width

    for e in range(ne):
        cx, cy = centroids[e]
        if left <= cx <= right:
            # sleeper element
            if pcm_left <= cx <= pcm_right:
                constit_list.append(pcm_constit)
                is_plastic.append(False)
                alphas.append(alpha_pcm)
            else:
                # assume wooden/concrete sleeper (linear)
                constit_list.append(concrete_constit)
                is_plastic.append(False)
                alphas.append(1e-5)
        else:
            # ballast domain -> plastic crushable
            constit_list.append(ballast_constit)
            is_plastic.append(True)
            alphas.append(1.2e-5)
    return constit_list, is_plastic, alphas

# -----------------------------
# Main parametric runner (examples)
# -----------------------------
if __name__ == '__main__':
    # Geometry and mesh
    Lx, Ly = 0.8, 0.35
    nx, ny = 32, 14
    mesh = Mesh(Lx, Ly, nx, ny)

    # Loading
    p_service = 300e3   # N/m
    sleeper_span = 0.25

    # Ballast (plastic) parameters (as in original)
    E0 = 150e6; nu0 = 0.25; M = 1.2; pc0 = 50e3; X = 80e3
    H_cap = 1.0e5; m_soft = 8.0; kB = 2.5
    ballast = CrushableCap(E0, nu0, M, pc0, X, H_cap, m_soft, kB)

    # Concrete (sleeper material)
    E_conc = 30e9; nu_conc = 0.2
    concrete = LinearElastic(E_conc, nu_conc)

    # Define a small catalog of PCM candidates (example values)
    pcm_candidates = [
        PCMMaterial(name='PCM_A', Tm=1.0, cp=2000, latent=1.0e5, rho=900, k=0.2,
                    E_solid=2.5e9, E_liquid=1e6, nu=0.3,
                    alpha_solid=2e-5, alpha_liquid=5e-5),
        PCMMaterial(name='PCM_B', Tm=0.5, cp=1800, latent=1.2e5, rho=850, k=0.18,
                    E_solid=1.8e9, E_liquid=1e6, nu=0.33,
                    alpha_solid=1.5e-5, alpha_liquid=4e-5),
        PCMMaterial(name='PCM_C', Tm= -0.5, cp=2100, latent=0.9e5, rho=920, k=0.22,
                    E_solid=3.0e9, E_liquid=1e6, nu=0.28,
                    alpha_solid=1.8e-5, alpha_liquid=5e-5)
    ]

    # Ambient temperatures to test (°C) — choose values around 1°C
    ambient_temperatures = [-5.0, 0.0, 1.0, 3.0]

    # define sleeper geometry: centerline at xmid
    xmid = 0.5 * Lx
    sleeper_span_x = 0.25   # width (span) of sleeper on top where load acts
    # PCM width inside sleeper (smaller than sleeper)
    pcm_width = 0.06  # meters

    outdir = "results_pcm"
    os.makedirs(outdir, exist_ok=True)

    summary = []

    # parametric loop
    for pcm in pcm_candidates:
        for T_amb in ambient_temperatures:
            # build per-element constitutives
            constit_list, is_plast_flags, alphas = build_element_constitutives(
                mesh, ballast, concrete, pcm, T_amb, xmid, sleeper_span_x, pcm_width
            )

            # Create solver with per-element setup
            # Note: delta_T provided here is global temperature change if you want to include thermal strains
            # For now we set delta_T = T_amb (or T_amb - ref), and alpha per element used in constit.
            solver = FEMSolverPerElement(mesh, constit_list, is_plast_flags,
                                         delta_T=T_amb, element_alphas=alphas)

            U, y_top, x_top, top_nodes = solver.run(nsteps=6, p_total=p_service, sleeper_span=sleeper_span)

            # save global vertical displacements
            Uy = U[1::2]  # vertical components for all nodes
            fname = f"{outdir}/U_{pcm.name}_T{int(T_amb)}C.csv"
            np.savetxt(fname, Uy, delimiter=",")

            # prepare plot along top nodes
            order = np.argsort(x_top)
            x_plot = x_top[order]
            y_plot = y_top[order] - y_top[order].mean()

            plt.figure(figsize=(6,3))
            plt.plot(x_plot, y_plot, marker='o')
            plt.xlabel('x (m)')
            plt.ylabel('Vertical displacement (m)')
            plt.title(f"{pcm.name} at T={T_amb}°C (phase={pcm.phase_at(T_amb)})")
            plt.grid(True)
            plt.tight_layout()
            plotname = f"{outdir}/disp_top_{pcm.name}_T{int(T_amb)}C.png"
            plt.savefig(plotname, dpi=200)
            plt.close()

            summary.append({
                'pcm': pcm.name,
                'T_amb': T_amb,
                'phase': pcm.phase_at(T_amb),
                'csv': fname,
                'plot': plotname,
                'max_disp_top': float(np.min(y_plot)),
                'min_disp_top': float(np.max(y_plot))
            })
            print(f"Done run for {pcm.name} at {T_amb}°C -> phase {pcm.phase_at(T_amb)}")

    # save summary table
    import csv
    with open(f"{outdir}/summary.csv", 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("All runs finished. Results in:", outdir)
