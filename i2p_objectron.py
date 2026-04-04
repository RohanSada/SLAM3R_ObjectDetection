import os
import torch
import numpy as np
import open3d as o3d
import cv2
import csv
from tqdm import tqdm
import json 
from scipy.spatial.transform import Rotation as R

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")

from slam3r.datasets.wild_seq import Seq_Data
from slam3r.models import Image2PointsModel
from slam3r.utils.device import to_numpy, to_device
from slam3r.pipeline.recon_offline_pipeline import get_img_tokens, i2p_inference_batch
from slam3r.utils.recon_utils import transform_img

# ==========================================
# HELPER FUNCTIONS
# ==========================================

import numpy as np
import open3d as o3d

def display_reconstruction_results(pts_numpy, annotations):
    """
    Visualizes the SLAM3R point cloud and the bounding boxes using 6-DOF angles.
    """
    geometries = []

    # 1. Process Point Cloud
    pts_flat = pts_numpy.reshape(-1, 3)
    valid_mask = np.linalg.norm(pts_flat, axis=1) > 1e-5
    pts_to_draw = pts_flat[valid_mask].copy()

    if len(pts_to_draw) > 0:
        # Match the pipeline's rendering flip
        pts_to_draw[..., 1:] *= -1
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_to_draw)
        pcd.paint_uniform_color([0.5, 0.5, 0.5]) 
        geometries.append(pcd)

    # 2. Process Bounding Boxes
    for anno in annotations:
        center = np.array(anno['center'])
        extent = np.array(anno['extent'])
        
        # Reconstruct Rotation Matrix from Euler Angles
        rot = R.from_euler('xyz', [anno['roll'], anno['pitch'], anno['yaw']], degrees=True).as_matrix()

        # Apply Visualization Flip to Center and Rotation
        # This aligns the box with the flipped point cloud
        center_viz = center.copy()
        #center_viz[1:] *= -1
        
        # Mirror the rotation matrix for the Y/Z flip
        flip_mat = np.diag([1, -1, -1])
        rot_viz = flip_mat @ rot @ flip_mat

        # Create Open3D Geometry
        obb = o3d.geometry.OrientedBoundingBox(center_viz, rot_viz, extent)
        obb.color = (0, 1, 0) # Green
        
        # Create Wireframe
        box_lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
        box_lines.paint_uniform_color([0, 1, 0])
        geometries.append(box_lines)

    # 3. Render
    if geometries:
        o3d.visualization.draw_geometries(
            geometries,
            window_name="SLAM3R 6-DOF: Pitch, Roll, Yaw",
            width=1200, height=900
        )
    else:
        print("Nothing to visualize!")

def get_slam_scale_factor(pred_obj_points, gt_points_9x3):
    """
    Calculates the scale factor needed to convert Objectron's real-world 
    metric scale into SLAM3R's arbitrary scale based on Z-depth.
    """
    if len(pred_obj_points) == 0:
        return 1.0
        
    # 1. Get Ground Truth depth from the Center Point (Index 0, Z-axis)
    z_gt = np.abs(gt_points_9x3[0, 2])
    
    # 2. Get Predicted depth (median to ignore outliers)
    z_pred = np.median(np.abs(pred_obj_points[:, 2]))
    
    if z_gt == 0:
        return 1.0
        
    # INVERSE of the previous logic: We want (Predicted / Ground Truth)
    return z_pred / z_gt

from scipy.spatial.transform import Rotation as R

def extract_bbox_params(points_3d_9x3, scale_factor=1.0):
    pts = points_3d_9x3.copy()
    pts_cv = np.empty_like(pts)
    
    # Apply your winning axis combination
    pts_cv[:, 0] = pts[:, 1] * -1
    pts_cv[:, 1] = pts[:, 0] * -1
    pts_cv[:, 2] = pts[:, 2] * 1
    pts_cv *= scale_factor
    
    center = pts_cv[0]
    
    # Local vectors based on Objectron corner indexing
    vec_x = pts_cv[5] - pts_cv[1]  # Local X (Width)
    vec_y = pts_cv[3] - pts_cv[1]  # Local Y (Length)
    
    # Normalize to get unit vectors
    u_x = vec_x / (np.linalg.norm(vec_x) + 1e-8)
    u_y = vec_y / (np.linalg.norm(vec_y) + 1e-8)
    
    # FIX: Force Z to be the cross product of X and Y.
    # This ensures a determinant of +1 (Right-handed frame)
    u_z = np.cross(u_x, u_y)
    u_z /= (np.linalg.norm(u_z) + 1e-8)
    
    # Re-calculate u_y to ensure perfect orthogonality
    u_y = np.cross(u_z, u_x)

    # Construct the rotation matrix
    rot_matrix = np.stack([u_x, u_y, u_z], axis=1)
    
    # Extract Euler angles (scipy won't crash now!)
    r = R.from_matrix(rot_matrix)
    roll, pitch, yaw = r.as_euler('xyz', degrees=True)

    # Calculate actual lengths for the extent
    extent = [
        np.linalg.norm(vec_x),
        np.linalg.norm(pts_cv[3] - pts_cv[1]), 
        np.linalg.norm(pts_cv[2] - pts_cv[1])
    ]

    return {
        'center': center.tolist(),
        'extent': [round(x, 4) for x in extent],
        'roll': round(roll, 4),
        'pitch': round(pitch, 4),
        'yaw': round(yaw, 4)
    }

def create_objectron_lineset(points_3d_9x3, scale_factor=1.0, color=(1, 0, 0)):
    """
    Applies the specific winning axis combination, scales the box to SLAM3R's size, 
    and creates a wireframe box.
    """
    pts = points_3d_9x3.copy()
    pts_cv = np.empty_like(pts)
    
    # 1. Apply the exact winning combination: X=Y*-1, Y=X*-1, Z=Z*1
    pts_cv[:, 0] = pts[:, 1] * -1
    pts_cv[:, 1] = pts[:, 0] * -1
    pts_cv[:, 2] = pts[:, 2] * 1
    
    # 2. SCALING: Convert the box to SLAM3R's arbitrary scale
    pts_cv *= scale_factor
    
    # 3. Extract the 8 bounding box vertices (indices 1 to 8)
    vertices = pts_cv[1:9]
    
    # 4. Define bounding box edges
    edges = [
        [0, 1], [0, 2], [1, 3], [2, 3],
        [4, 5], [4, 6], [5, 7], [6, 7],
        [0, 4], [1, 5], [2, 6], [3, 7] 
    ]
    
    # 5. Create the LineSet
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)
    line_set.lines = o3d.utility.Vector2iVector(edges)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in range(len(edges))])
    
    return line_set

# ==========================================
# MAIN PIPELINE
# ==========================================

def run_full_pipeline(i2p_model, yolo_model, img_dir, npz_dir, device, conf_thres_i2p):
    all_annotations = []

    dataset = Seq_Data(img_dir, to_tensor=True)
    data_views = dataset[0][:]
    num_views = len(data_views)
    
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    npz_files = sorted([f for f in os.listdir(npz_dir) if f.endswith('.npz')])

    rgb_imgs = []
    for i in range(num_views):
        if data_views[i]['img'].shape[0] == 1:
            data_views[i]['img'] = data_views[i]['img'][0]        
        rgb_imgs.append(transform_img(dict(img=data_views[i]['img'][None]))[...,::-1])

    for i in range(len(data_views)):
        view = data_views[i]
        view['img'] = torch.tensor(view['img'][None]).to(device)
        view['true_shape'] = torch.tensor(view['true_shape'][None]).to(device)
        for key in ['valid_mask', 'pts3d_cam', 'pts3d']:
            if key in view: del view[key]
        data_views[i] = to_device(view, device=device)

    print("Extracting image tokens...")
    with torch.no_grad():
        _, res_feats, res_poses = get_img_tokens(data_views, i2p_model)

    input_views = []
    for i in range(num_views):
        input_views.append(dict(
            label=data_views[i]['label'], img_tokens=res_feats[i], 
            true_shape=data_views[i]['true_shape'], img_pos=res_poses[i]
        ))

    window_size = 3
    half_window = window_size // 2
    kernel = np.ones((5, 5), np.uint8)
    

    for view_id in tqdm(range(half_window, num_views - half_window), desc="Processing Frames"):
        frame_annotations = []
        local_views = input_views[view_id - half_window : view_id + half_window + 1]
        with torch.no_grad():
            output = i2p_inference_batch([local_views], i2p_model, ref_id=half_window, tocpu=False, unsqueeze=False)['preds']
            
        pts3d = output[half_window]['pts3d'].cpu() 
        conf = output[half_window]['conf'][0].cpu() 
        
        pts_numpy = to_numpy(pts3d)
        if len(pts_numpy.shape) == 3 and pts_numpy.shape[0] == 3:
            pts_numpy = pts_numpy.transpose(1, 2, 0) 
            
        conf_numpy = to_numpy(conf)
        H, W = conf_numpy.shape
        pts_numpy = pts_numpy.reshape(H, W, 3)
        
        valid_mask_main = conf_numpy > conf_thres_i2p
        rgb_img = rgb_imgs[view_id]

        gt_points_9x3 = None
        if view_id < len(npz_files):
            npz_path = os.path.join(npz_dir, npz_files[view_id])
            if os.path.exists(npz_path):
                data = np.load(npz_path)
                if 'point_3d' in data:
                    gt_points_raw = data['point_3d'].reshape(-1, 9, 3)
                    if len(gt_points_raw) > 0:
                        gt_points_9x3 = gt_points_raw[0] 

        results = yolo_model(rgb_img, retina_masks=True, verbose=False)
        
        clean_obj_pts = []
        if results[0].masks is not None:
            boxes = results[0].boxes
            mask_tensor = results[0].masks.data[0] 
            mask = mask_tensor.cpu().numpy().astype(bool)
            
            if mask.shape != (H, W):
                mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            
            mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=2).astype(bool)
            
            obj_pts = pts_numpy[mask]
            obj_conf = conf_numpy[mask]
            clean_obj_pts = obj_pts[obj_conf > conf_thres_i2p].copy()

            if len(clean_obj_pts) > 50:
                temp_pcd = o3d.geometry.PointCloud()
                temp_pcd.points = o3d.utility.Vector3dVector(clean_obj_pts)
                cl, ind = temp_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
                sor_pcd = temp_pcd.select_by_index(ind)
                
                labels = np.array(sor_pcd.cluster_dbscan(eps=0.05, min_points=10, print_progress=False))
                if len(labels) > 0 and np.any(labels >= 0):
                    largest_cluster_id = np.bincount(labels[labels >= 0]).argmax()
                    final_pcd = sor_pcd.select_by_index(np.where(labels == largest_cluster_id)[0])
                    clean_obj_pts = np.asarray(final_pcd.points)

        # --- Calculate SLAM Scale Factor (NO changes applied to SLAM points!) ---
        slam_scale_factor = 1.0
        if len(clean_obj_pts) > 0 and gt_points_9x3 is not None:
            slam_scale_factor = get_slam_scale_factor(clean_obj_pts, gt_points_9x3)

        # --- Prepare Visualizations & Extract BBox Params ---
        geometries_to_draw = []
        
        sampled_pts = pts_numpy[valid_mask_main].copy()
        sampled_rgbs = rgb_img.reshape(-1, 3)[valid_mask_main.reshape(-1)].copy()
        
        if len(sampled_pts) > 0:
            sampled_pts[..., 1:] *= -1  # Just Open3D Y/Z flip for rendering
            main_pcd = o3d.geometry.PointCloud()
            main_pcd.points = o3d.utility.Vector3dVector(sampled_pts)
            main_pcd.colors = o3d.utility.Vector3dVector(sampled_rgbs / 255.0)
            geometries_to_draw.append(main_pcd)
            
        if gt_points_9x3 is not None:
            # Pass the SLAM scale factor into our functions!
            gt_lineset = create_objectron_lineset(gt_points_9x3, scale_factor=slam_scale_factor, color=(1, 0, 0)) 
            geometries_to_draw.append(gt_lineset)
            
            # Extract and Output Box Parameters in SLAM3R's arbitrary scale
            bbox_params = extract_bbox_params(gt_points_9x3, scale_factor=slam_scale_factor)
            
            img_name = img_files[view_id]

            frame_annotations.append(bbox_params)

        all_annotations.extend(frame_annotations) 
    return all_annotations  

if __name__ == "__main__":
    INPUT_IMAGE_DIR = "../Objectron_test/images/" 
    INPUT_NPZ_DIR = "../Objectron_test/annotations/" 
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    i2p_model = Image2PointsModel.from_pretrained('siyan824/slam3r_i2p').to(device).eval()
    yolo_model = YOLO('yolov8x-seg.pt')

    annotations = run_full_pipeline(
        i2p_model,
        yolo_model,
        INPUT_IMAGE_DIR, 
        INPUT_NPZ_DIR, 
        device, 
        1.5
    )
    #display_reconstruction_results(pts_numpy, annotations)
    