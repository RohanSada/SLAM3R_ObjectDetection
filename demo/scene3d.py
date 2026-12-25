"""The room as one 3D file (.glb): SLAM3R's coloured points plus the detected boxes."""
import numpy as np
import trimesh

BOX_EDGES = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < (i ^ b)]
TO_GLB = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])         # z up -> y up, the glTF convention


def save_glb(points, colours, boxes, path, max_points=250_000, bar=0.012):
    """points (N,3) metres, z up; colours (N,3) uint8; boxes: list of (corners (8,3), (r, g, b)). Returns the size of the room
    (metres, corner to corner). The ceiling is cut off, so that the room can be seen from above."""
    lo, hi = np.percentile(points, [1, 99], axis=0)
    if hi[2] - lo[2] > 2.1:
        hi[2] = lo[2] + 1.9 - 0.5
    keep = np.flatnonzero(((points > lo - 0.5) & (points < hi + 0.5)).all(1))           # a few stray points would shrink the view
    if len(keep) > max_points:
        keep = np.random.default_rng(0).choice(keep, max_points, replace=False)
    centre = np.array([*np.median(points[keep, :2], axis=0), np.percentile(points[keep, 2], 1)])
    scene = trimesh.Scene()
    rgba = np.concatenate([colours[keep], np.full((len(keep), 1), 255, np.uint8)], 1)
    scene.add_geometry(trimesh.PointCloud(points[keep] - centre, colors=rgba))
    for corners, colour in boxes:
        c = np.asarray(corners) - centre
        bars = [trimesh.creation.cylinder(radius=bar, segment=(c[a], c[b]), sections=6) for a, b in BOX_EDGES if np.linalg.norm(c[a] - c[b]) > 1e-4]
        bars += [trimesh.creation.icosphere(subdivisions=1, radius=bar).apply_translation(p) for p in c]
        mesh = trimesh.util.concatenate(bars)
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0, 0, 0, 255], emissiveFactor=[(v / 255) ** 2.2 for v in colour], metallicFactor=0.0, roughnessFactor=1.0))   # glows: no shading
        scene.add_geometry(mesh)
    scene.apply_transform(TO_GLB)
    scene.export(str(path))
    return float(np.linalg.norm(np.ptp(points[keep], axis=0)))
