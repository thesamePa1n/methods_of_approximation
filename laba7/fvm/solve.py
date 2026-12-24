import numpy as np
from mpi4py import MPI
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from dolfinx import fem, mesh
from dolfinx.io import VTKFile, gmsh

mesh_data = gmsh.read_from_msh("./mesh.msh", MPI.COMM_SELF, gdim=2)
domain = mesh_data.mesh
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.оfacet_tags

tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
f_to_c = domain.topology.connectivity(fdim, tdim)

num_cells = domain.topology.index_map(tdim).size_local
num_facets = domain.topology.index_map(fdim).size_local

# Коэффициент по маркерам подобластей (1 - квадрат, 2 - круг)
k_values = {1: 1.0, 2: 10.0}
k = np.zeros(num_cells)
for tag, value in k_values.items():
    k[cell_tags.find(tag)] = value

# Граничные условия по маркерам
dirichlet = {1: 0.0, 3: 1.0}                  # левая: g_L, правая: g_R
robin = {4: (5.0, 0.5), 2: (10.0, 0.2)}       # низ: (alpha, g_B), верх: (beta, u_T)

marker = np.zeros(num_facets, dtype=np.int32)
marker[facet_tags.indices] = facet_tags.values

# Геометрия
cells = np.arange(num_cells, dtype=np.int32)
facets = np.arange(num_facets, dtype=np.int32)
xc = mesh.compute_midpoints(domain, tdim, cells)
xf = mesh.compute_midpoints(domain, fdim, facets)
facet_nodes = mesh.entities_to_geometry(domain, fdim, facets)

A = lil_matrix((num_cells, num_cells))
b = np.zeros(num_cells)

for f in range(num_facets):
    p0, p1 = domain.geometry.x[facet_nodes[f]]
    t = p1 - p0
    length = np.linalg.norm(t)
    normal = np.array([t[1], -t[0], 0.0]) / length

    adj = f_to_c.links(f)
    d = [abs(np.dot(xf[f] - xc[c], normal)) for c in adj]

    if len(adj) == 2:  # внутренняя грань
        c1, c2 = adj
        T = length / (d[0] / k[c1] + d[1] / k[c2])
        A[c1, c1] += T
        A[c2, c2] += T
        A[c1, c2] -= T
        A[c2, c1] -= T
        continue

    c1 = adj[0]
    tag = marker[f]
    if tag in dirichlet:
        T = length * k[c1] / d[0]
        g = dirichlet[tag]
    elif tag in robin:
        coef, g = robin[tag]
        T = length / (d[0] / k[c1] + 1.0 / coef)
    else:
        raise ValueError(f"Граничная грань без условия, маркер {tag}")

    A[c1, c1] += T
    b[c1] += T * g

V = fem.functionspace(domain, ("DG", 0))
uh = fem.Function(V, name="u")
uh.x.array[V.dofmap.list[:num_cells, 0]] = spsolve(A.tocsr(), b)

with VTKFile(domain.comm, "./result/solution_fvm.pvd", "w") as vtk:
    vtk.write_function(uh)