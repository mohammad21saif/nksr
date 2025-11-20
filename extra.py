# import torch
# import nksr
# from examples.common import load_bunny_example
# import numpy as np

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# bunny_geom = load_bunny_example()

# input_xyz = torch.from_numpy(np.asarray(bunny_geom.points)).float().to(device)
# input_normal = torch.from_numpy(np.asarray(bunny_geom.normals)).float().to(device)

# reconstructor = nksr.Reconstructor(device)
# field = reconstructor.reconstruct(input_xyz, input_normal, detail_level=1.0)
# mesh = field.extract_dual_mesh(mise_iter=1)

# import torch
# import nksr
# from examples.common import *
# import numpy as np
# import open3d as o3d

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# bunny_geom = load_spot_example()

# input_xyz = torch.from_numpy(np.asarray(bunny_geom.points)).float().to(device)
# input_normal = torch.from_numpy(np.asarray(bunny_geom.normals)).float().to(device)

# reconstructor = nksr.Reconstructor(device)
# field = reconstructor.reconstruct(input_xyz, input_normal, detail_level=1.0)
# mesh = field.extract_dual_mesh(mise_iter=1)

# # --- Convert to Open3D ---
# o3d_mesh = o3d.geometry.TriangleMesh()
# o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.v.cpu().numpy())
# o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.f.cpu().numpy())
# o3d_mesh.compute_vertex_normals()

# # --- Visualize ---
# o3d.visualization.draw_geometries([o3d_mesh])

# # --- Save ---
# o3d.io.write_triangle_mesh("nksr_output.ply", o3d_mesh)
# print("Saved mesh to nksr_output.ply")

import torch
import numpy as np
import open3d as o3d
import nksr

# -------------------------
# 1. Load your PLY file
# -------------------------
ply_path = "/home/moonlab/nksr/mesh_001.ply"

pcd = o3d.io.read_point_cloud(ply_path)

if len(pcd.points) == 0:
    raise ValueError("PLY file loaded but contains no points!")

points = np.asarray(pcd.points)

# If normals exist use them, otherwise estimate
if pcd.has_normals():
    normals = np.asarray(pcd.normals)
else:
    print("No normals found → Estimating using Open3D...")
    pcd.estimate_normals()
    normals = np.asarray(pcd.normals)

# -------------------------
# 2. Convert to PyTorch
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

input_xyz = torch.from_numpy(points).float().to(device)
input_normal = torch.from_numpy(normals).float().to(device)

# -------------------------
# 3. NKSR Reconstruction
# -------------------------
reconstructor = nksr.Reconstructor(device)
field = reconstructor.reconstruct(input_xyz, input_normal, detail_level=1.0)

# Use fewer MISE iterations first (1 or 2)
mesh = field.extract_dual_mesh(mise_iter=1)

# -------------------------
# 4. Convert to Open3D Mesh
# -------------------------
o3d_mesh = o3d.geometry.TriangleMesh()
o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.v.cpu().numpy())
o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.f.cpu().numpy())
o3d_mesh.compute_vertex_normals()

# -------------------------
# 5. Visualize
# -------------------------
o3d.visualization.draw_geometries([o3d_mesh])

# -------------------------
# 6. Save Output
# -------------------------
save_path = "./nksr_output_mesh.ply"
o3d.io.write_triangle_mesh(save_path, o3d_mesh)
print("Saved reconstructed mesh:", save_path)
