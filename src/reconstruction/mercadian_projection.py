import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from pyproj import Transformer, CRS
from matplotlib.colors import LinearSegmentedColormap


def project(lon_d, lat_d, proj4):
    crs = CRS.from_proj4(proj4)
    tr = Transformer.from_crs(geo_crs, crs, always_xy=True)
    return tr.transform(lon_d, lat_d)


def graticule(proj4, lon_range, lat_range, lon_step=30, lat_step=15, n=200):
    #Meridiani e paralleli già proiettati, per l'overlay griglia.
    lines = []
    for lon0 in np.arange(lon_range[0], lon_range[1] + 1e-6, lon_step):
        lat_line = np.linspace(lat_range[0], lat_range[1], n)
        x, y = project(np.full(n, lon0), lat_line, proj4)
        lines.append((x, y))
    for lat0 in np.arange(lat_range[0], lat_range[1] + 1e-6, lat_step):
        lon_line = np.linspace(lon_range[0], lon_range[1], n)
        x, y = project(lon_line, np.full(n, lat0), proj4)
        lines.append((x, y))
    return lines


# ============================================================
# 1. CARICA LA MESH COMPLETA (prima di qualunque taglio in z!)
# ============================================================
# one dot: '/Volumes/vale1TB/good_data/2026-01-20/Experiment 10/Exp 10/Exp 10_pattern.vtk'

path_mesh = r"C:\Users\LEONARDOSACCONI\Desktop\GoodData\AnalisiEsperimento4_22-01_SR\3D_Reconstruction\Heart_Mesh\3D_all_maps_projected_mm.vtk"
mesh_original = pv.read(path_mesh)
mesh = mesh_original.copy()
mesh = mesh.rotate_z(90, inplace=False)
mesh.set_active_scalars('activation_signal3d')
mesh = mesh.triangulate()
points = mesh.points

# ============================================================
# 2. FIT SFERICO E COORDINATE LAT/LON SULLA MESH COMPLETA
# ============================================================
center = points.mean(axis=0)
p = points - center
r = np.linalg.norm(p, axis=1)

lon = np.arctan2(p[:, 1], p[:, 0])
lat = np.arcsin(np.clip(p[:, 2] / r, -0.999, 0.999))

mesh.point_data['lat_deg'] = np.degrees(lat)
mesh.point_data['lon_deg'] = np.degrees(lon)

# ============================================================
# 3. TAGLIA PER LATITUDINE (non per z!) -> bordo = linea iso-lat
# ============================================================
lat_min_deg = -55.0   # <-- scegli tu (analogo ai vecchi z_min)
lat_max_deg =  65.0   # <-- scegli tu (analogo ai vecchi z_max)

mesh_clip = mesh.clip_scalar(scalars='lat_deg', value=lat_min_deg, invert=False)
mesh_clip = mesh_clip.clip_scalar(scalars='lat_deg', value=lat_max_deg, invert=True)
mesh_clip = mesh_clip.triangulate()

# ============================================================
# 4. ESTRAI DATI PER LA PROIEZIONE
# ============================================================
act = mesh_clip.point_data['activation_signal3d']

lat_deg = mesh_clip.point_data['lat_deg']
lon_deg = mesh_clip.point_data['lon_deg']
lon_rad = np.radians(lon_deg)

faces = mesh_clip.faces.reshape(-1, 4)[:, 1:4]
tri_lon = lon_rad[faces]
lon_span = tri_lon.max(axis=1) - tri_lon.min(axis=1)
seam_mask = lon_span > np.pi          # rimuove triangoli sul seam ±180°
good_faces = faces[~seam_mask]
# ============================================================
# 5. PROIEZIONI: MERCATORE E HAMMER (via pyproj, sfera unitaria)
# ============================================================
geo_crs = CRS.from_proj4("+proj=longlat +R=1 +no_defs")
proj_defs = {
    "Mercator": "+proj=merc +R=1 +no_defs",
    "Hammer":   "+proj=hammer +R=1 +no_defs",
}
# ============================================================
# 6. PLOT AFFIANCATO CON GRIGLIA (come Fig. 5B-C dell'articolo)
# ============================================================
colors = [
    (0.78, 0.0, 0.0),
    (1.0, 1.0, 1.0) ]
colormap = LinearSegmentedColormap.from_list("red_white", colors, N=256)

has_pattern = 'pattern' in mesh_clip.point_data.keys()

if has_pattern:
    pattern = np.array(mesh_clip.point_data['pattern'])
    pattern_nonzero = pattern > 0   # boolean mask sui punti
    print(f"Punti pattern non-zero: {pattern_nonzero.sum()} / {len(pattern)}")
else:
    print("Layer 'pattern' non trovato nella mesh.")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

"""# per la linea
act = np.where(act < 1, np.nan, act)
act = act - np.nanmin(act)"""

vmin, vmax = np.nanmin(act), np.nanmax(act)
#vmin = 0.0       # Se si vuole sovrascrivere manualmente il minimo della scala
#vmax = 3.0       # Se si vuole sovrascrivere manualmente il massimo della scala
iso_step = 0.5  # Passo delle isocrone

levels = np.arange(vmin, vmax + iso_step / 2, iso_step)

for ax, (name, proj4) in zip(axes, proj_defs.items()):
    x, y = project(lon_deg, lat_deg, proj4)
    triang = mtri.Triangulation(x, y, triangles=good_faces)

    tpc = ax.tripcolor(triang, act, cmap=colormap, shading='gouraud',
                        vmin=vmin, vmax=vmax)
    act_filled = np.where(np.isnan(act), 200, act)
    #per disegnare gli assi
    """for gx, gy in graticule(proj4, lon_range=(-180, 180),
                             lat_range=(lat_min_deg, lat_max_deg)):
        ax.plot(gx, gy, color='k', linewidth=0.4, alpha=0.5)"""
    ax.tricontour(triang, act_filled, levels=levels, colors='k', linewidths=0.4)
    if has_pattern:
        # triangolo "dentro" il pattern solo se TUTTI i vertici sono non-zero
        tri_pattern_mask = pattern_nonzero[good_faces].all(axis=1)
        pattern_triang = mtri.Triangulation(x, y, triangles=good_faces[tri_pattern_mask])
        ax.tripcolor(pattern_triang, np.ones(len(x)),
                     cmap='Blues', alpha=0.8, vmin=0, vmax=1)  # blu semi-trasparente
    ax.set_title(f"{name} projection")
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.colorbar(tpc, ax=axes, orientation='vertical', fraction=0.03,
             label='Activation time (ms)')
plt.show()




