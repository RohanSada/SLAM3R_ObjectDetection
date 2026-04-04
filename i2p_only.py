import os
import torch
import numpy as np
import open3d as o3d
from tqdm import tqdm
import cv2
import json 

# Import YOLO for 2D Semantic Segmentation
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")

from slam3r.datasets.wild_seq import Seq_Data
from slam3r.models import Image2PointsModel
from slam3r.utils.device import to_numpy, to_device
from slam3r.pipeline.recon_offline_pipeline import get_img_tokens, i2p_inference_batch
from slam3r.utils.recon_utils import transform_img

def run_i2p_with_yolo_clean3d(img_dir: str, device: str = 'mps', conf_thres_i2p: float = 0):
    """
    Runs I2P + YOLO, then applies 3D Statistical Outlier Removal 
    and DBSCAN clustering to isolate the main object before drawing the OBB.
    """
    # --- Configuration ---
    mask_erosion_iter = 2
    
    # 3D Cleaning Parameters
    sor_neighbors = 20     # How many neighbors to look at for Outlier Removal
    sor_std_ratio = 2.0    # Standard deviation threshold for Outlier Removal
    dbscan_eps = 0.05      # Max distance between points to be considered the same cluster (adjust based on scene scale)
    dbscan_min_pts = 10    # Minimum points required to form a valid cluster
    
    print(f"Loading Image2Points model to {device}...")
    i2p_model = Image2PointsModel.from_pretrained('siyan824/slam3r_i2p').to(device).eval()

    print("Loading YOLOv8 Semantic Segmentation Model...")
    yolo_model = YOLO('yolov8x-seg.pt')
    yolo_class_names = yolo_model.names

    print(f"Loading images from {img_dir}...")
    dataset = Seq_Data(img_dir, to_tensor=True)
    data_views = dataset[0][:]
    num_views = len(data_views)
    
    if num_views < 2:
        raise ValueError("The I2P model requires at least 2 images to form a multi-view pair.")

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
        res_shapes, res_feats, res_poses = get_img_tokens(data_views, i2p_model)

    input_views = []
    for i in range(num_views):
        input_views.append(dict(
            label=data_views[i]['label'], img_tokens=res_feats[i], 
            true_shape=data_views[i]['true_shape'], img_pos=res_poses[i]
        ))

    window_size = 3
    if window_size % 2 == 0:
        raise ValueError("Window size should be an odd number to have a clear center keyframe.")
    half_window = window_size // 2

    kernel = np.ones((5, 5), np.uint8)
    
    for view_id in tqdm(range(half_window, num_views - half_window), desc="Local Reconstruction + 3D Cleaning"):
        
        # --- A. I2P Multi-View Stereo ---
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
        sampled_pts = pts_numpy[valid_mask_main].copy()
        
        rgb_img = rgb_imgs[view_id]
        sampled_rgbs = rgb_img.reshape(-1, 3)[valid_mask_main.reshape(-1)].copy()
        
        geometries_to_draw = []
        
        if len(sampled_pts) > 0:
            sampled_pts[..., 1:] *= -1  
            main_pcd = o3d.geometry.PointCloud()
            main_pcd.points = o3d.utility.Vector3dVector(sampled_pts)
            main_pcd.colors = o3d.utility.Vector3dVector(sampled_rgbs / 255.0)
            geometries_to_draw.append(main_pcd)
            
        # --- B. YOLO Segmentation & 3D Bounding Boxes ---
        results = yolo_model(rgb_img, retina_masks=True, verbose=False)
        
        if results[0].masks is not None:
            boxes = results[0].boxes
            for j, mask_tensor in enumerate(results[0].masks.data):
                print("Running...")
                mask = mask_tensor.cpu().numpy().astype(bool)
                class_id = int(boxes.cls[j].item())
                class_name = yolo_class_names[class_id]
                
                if mask.shape != (H, W):
                    mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                
                # 1. 2D Erosion
                if mask_erosion_iter > 0:
                    mask_uint8 = mask.astype(np.uint8)
                    mask = cv2.erode(mask_uint8, kernel, iterations=mask_erosion_iter).astype(bool)
                
                obj_pts = pts_numpy[mask]
                obj_conf = conf_numpy[mask]
                
                valid_mask_obj = obj_conf > conf_thres_i2p
                clean_obj_pts = obj_pts[valid_mask_obj].copy()
                
                if len(clean_obj_pts) > 50:
                    clean_obj_pts[..., 1:] *= -1 
                    
                    temp_pcd = o3d.geometry.PointCloud()
                    temp_pcd.points = o3d.utility.Vector3dVector(clean_obj_pts)
                    
                    # --- NEW: 3D POINT CLOUD CLEANING ---
                    
                    # 2. Statistical Outlier Removal (Remove flying pixels)
                    cl, ind = temp_pcd.remove_statistical_outlier(nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
                    sor_pcd = temp_pcd.select_by_index(ind)
                    
                    if len(sor_pcd.points) < 20:
                        continue
                        
                    # 3. DBSCAN Clustering (Separate the object from the background wall)
                    labels = np.array(sor_pcd.cluster_dbscan(eps=dbscan_eps, min_points=dbscan_min_pts, print_progress=False))
                    
                    if len(labels) == 0:
                        continue
                        
                    # Filter out noise (DBSCAN marks noise as -1)
                    valid_indices = np.where(labels >= 0)[0]
                    if len(valid_indices) == 0:
                        continue
                        
                    valid_labels = labels[valid_indices]
                    
                    # Find the largest cluster (we assume the largest cluster is our object)
                    largest_cluster_id = np.bincount(valid_labels).argmax()
                    final_indices = np.where(labels == largest_cluster_id)[0]
                    
                    final_pcd = sor_pcd.select_by_index(final_indices)
                    
                    # 4. Generate the OBB on the final, pristine point cloud
                    if len(final_pcd.points) > 20:
                        bbox = final_pcd.get_oriented_bounding_box()
                        print(bbox, class_name)
                        bbox.color = (0, 1, 0) # Green
                        geometries_to_draw.append(bbox)

        # --- C. Visualization ---
        if geometries_to_draw:
            print(f"\nDisplaying frame {view_id}. Close the Open3D window to process the next frame.")
            o3d.visualization.draw_geometries(
                geometries_to_draw, 
                window_name=f"I2P Local Output + Cleaned 3D OBB - Frame {view_id}",
                width=1024, height=768, point_show_normal=False
            )

if __name__ == "__main__":
    INPUT_IMAGE_DIR = "../frames_cook/" 
    
    

        

    run_i2p_with_yolo_clean3d(img_dir=INPUT_IMAGE_DIR, device='mps', conf_thres_i2p=1.5)