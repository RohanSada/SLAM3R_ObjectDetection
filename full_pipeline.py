import os
import torch
import numpy as np
import open3d as o3d
from tqdm import tqdm
import sys 
from slam3r.datasets.wild_seq import Seq_Data
from slam3r.models import Image2PointsModel, Local2WorldModel
from slam3r.utils.device import to_numpy, to_device
from slam3r.pipeline.recon_offline_pipeline import (
    get_img_tokens, initialize_scene, i2p_inference_batch, 
    l2w_inference, normalize_views, scene_frame_retrieve
)
from slam3r.utils.recon_utils import transform_img

def run_full_reconstruction(img_dir: str, device: str = 'mps'):
    # --- Configuration ---
    conf_thres_i2p = 1.5   # Threshold for local point confidence
    conf_thres_l2w = 12    # Threshold for global registration confidence
    win_r = 7              # Radius of frames used for multi-view context
    initial_winsize = 5    # Number of initial frames to anchor the world coordinates
    num_scene_frame = 10   # Number of reference frames to use during global registration
    num_points_save = 1000000 # Max points to render at the end

    print(f"Loading Models to {device}...")
    i2p_model = Image2PointsModel.from_pretrained('siyan824/slam3r_i2p').to(device).eval()
    l2w_model = Local2WorldModel.from_pretrained('siyan824/slam3r_l2w').to(device).eval()

    print(f"Loading images from {img_dir}...")
    dataset = Seq_Data(img_dir, to_tensor=True)
    data_views = dataset[0][:]
    '''
    data_views: 
    list of all images in the dataset. Format: 
    [{'img':tensor(), 'true_shape': tensor(), 'label': str, 'idx': int, 'instance': int}]
    '''
    num_views = len(data_views)
    
    if num_views < initial_winsize:
        raise ValueError(f"Need at least {initial_winsize} images to initialize the scene.")

    # 1. Pre-save RGB images
    rgb_imgs = []
    for i in range(num_views):
        if data_views[i]['img'].shape[0] == 1:
            data_views[i]['img'] = data_views[i]['img'][0]        
        rgb_imgs.append(transform_img(dict(img=data_views[i]['img'][None]))[...,::-1])

    # 2. Preprocess data and move to MPS
    for i in range(len(data_views)):
        view = data_views[i]
        view['img'] = torch.tensor(view['img'][None]).to(device)
        view['true_shape'] = torch.tensor(view['true_shape'][None]).to(device)
        for key in ['valid_mask', 'pts3d_cam', 'pts3d']:
            if key in view: del view[key]
        data_views[i] = to_device(view, device=device)

    # 3. Extract tokens
    '''
    Extract image tokens for all views using the I2P model. These tokens will be used for both local reconstruction and global registration.
    '''
    print("Extracting image tokens...")
    with torch.no_grad():
        res_shapes, res_feats, res_poses = get_img_tokens(data_views, i2p_model)

    '''
    input_views contains all the necessary information for each view, including the original label, extracted image tokens, true shape (for reference), and camera pose.
    '''
    input_views = []
    for i in range(num_views):
        input_views.append(dict(label=data_views[i]['label'], img_tokens=res_feats[i], 
                                true_shape=data_views[i]['true_shape'], img_pos=res_poses[i]))

    # --- 4. Initialize Global Scene ---
    print("Initializing global scene coordinates...")
    initial_winsize = min(initial_winsize, num_views)
    with torch.no_grad():
        initial_pcds, initial_confs, init_ref_id = initialize_scene(
            input_views[:initial_winsize], i2p_model, winsize=initial_winsize, return_ref_id=True)
    
    init_num = len(initial_pcds)
    per_frame_res = dict(i2p_pcds=[None]*num_views, i2p_confs=[None]*num_views, 
                         l2w_pcds=[None]*num_views, l2w_confs=[None]*num_views)
    
    for i in range(init_num):
        per_frame_res['l2w_confs'][i] = initial_confs[i][0].to(device)
        input_views[i]['pts3d_world'] = initial_pcds[i]
        
    initial_valid_masks = [conf > conf_thres_i2p for conf in initial_confs]
    normed_pts = normalize_views([view['pts3d_world'] for view in input_views[:init_num]], initial_valid_masks)
    
    for i in range(init_num):
        input_views[i]['pts3d_world'] = normed_pts[i]
        input_views[i]['pts3d_world'][~initial_valid_masks[i]] = 0       
        per_frame_res['l2w_pcds'][i] = normed_pts[i]

    # The buffering set acts as anchor frames for global registration
    buffering_set_ids = [i for i in range(init_num)]

    # --- 5. I2P Local Reconstruction (Sliding Window) ---
    for view_id in tqdm(range(num_views), desc="I2P Local Reconstruction"):
        if view_id in buffering_set_ids:
            if view_id == init_ref_id:
                per_frame_res['i2p_pcds'][view_id] = per_frame_res['l2w_pcds'][view_id].cpu()
            else:
                per_frame_res['i2p_pcds'][view_id] = torch.zeros_like(per_frame_res['l2w_pcds'][view_id], device="cpu")
            per_frame_res['i2p_confs'][view_id] = per_frame_res['l2w_confs'][view_id].cpu()
            continue
            
        # Create a local window of frames rather than just a pair
        sel_ids = [view_id]
        for i in range(1, win_r + 1):
            if view_id - i >= 0: sel_ids.append(view_id - i)
            if view_id + i < num_views: sel_ids.append(view_id + i)
            
        local_views = [input_views[id] for id in sel_ids]
        
        with torch.no_grad():
            output = i2p_inference_batch([local_views], i2p_model, ref_id=0, tocpu=False, unsqueeze=False)['preds']
            
        per_frame_res['i2p_pcds'][view_id] = output[0]['pts3d'].cpu()
        per_frame_res['i2p_confs'][view_id] = output[0]['conf'][0].cpu()

        input_views[view_id]['pts3d_cam'] = output[0]['pts3d']
        valid_mask = output[0]['conf'] > conf_thres_i2p
        input_views[view_id]['pts3d_cam'] = normalize_views([input_views[view_id]['pts3d_cam']], [valid_mask])[0]
        input_views[view_id]['pts3d_cam'][~valid_mask] = 0 

    # --- 6. L2W Global Registration ---
    next_register_id = init_num 
    pbar = tqdm(total=num_views, desc="L2W Global Registration")
    pbar.update(next_register_id)

    while next_register_id < num_views:
        ni = next_register_id
        max_id = min(ni + 1, num_views) - 1 
        
        # Retrieve anchor frames from our buffer
        ref_views, sel_pool_ids = scene_frame_retrieve(
            [input_views[i] for i in buffering_set_ids], 
            input_views[ni:ni+1], 
            i2p_model, sel_num=num_scene_frame, depth=2)
        
        l2w_input_views = ref_views + input_views[ni:max_id+1]
        
        with torch.no_grad():
            output = l2w_inference(l2w_input_views, l2w_model, ref_ids=list(range(len(ref_views))), 
                                   device=device, normalize=False)
    
        # Map local points to world coordinates
        output_id = len(ref_views)
        conf_map = output[output_id]['conf'] 
        input_views[ni]['pts3d_world'] = output[output_id]['pts3d_in_other_view'] 
        per_frame_res['l2w_confs'][ni] = conf_map[0]
        per_frame_res['l2w_pcds'][ni] = input_views[ni]['pts3d_world']
        
        # Add frame to buffer to anchor future frames
        buffering_set_ids.append(ni)

        next_register_id += 1
        pbar.update(1)
        
    pbar.close()

    # --- 7. Final Scene Assembly and Open3D Visualization ---
    print("\nAssembling final scene...")
    pcds, rgbs = [], []
    for i in range(len(per_frame_res['l2w_pcds'])):
        registered_pcd = to_numpy(per_frame_res['l2w_pcds'][i])
        if registered_pcd.shape[0] == 3:
            registered_pcd = registered_pcd.transpose(1, 2, 0)
        pcds.append(registered_pcd.reshape(-1, 3))
        rgbs.append(rgb_imgs[i].reshape(-1, 3))
        
    res_pcds = np.concatenate(pcds, axis=0)
    res_rgbs = np.concatenate(rgbs, axis=0)
    
    valid_ids = np.arange(len(res_pcds))
    
    # Filter by global confidence
    conf_masks = []
    for i in range(len(per_frame_res['l2w_confs'])):
        conf_mask = (per_frame_res['l2w_confs'][i] > conf_thres_l2w).reshape(-1).cpu() 
        conf_masks.append(conf_mask)
    conf_masks = np.array(torch.cat(conf_masks))
    valid_ids = valid_ids[conf_masks]
    
    # Sample points to avoid crashing the viewer
    n_samples = min(num_points_save, len(valid_ids))
    print(f"Rendering {n_samples} points from the full scene...")
    sampled_idx = np.random.choice(valid_ids, n_samples, replace=False)
    sampled_pts = res_pcds[sampled_idx]
    sampled_rgbs = res_rgbs[sampled_idx]
    
    # Open3D coordinate fix
    sampled_pts[..., 1:] *= -1 
    
    # Display the final full scene
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(sampled_pts)
    pcd.colors = o3d.utility.Vector3dVector(sampled_rgbs / 255.0) 
    
    o3d.visualization.draw_geometries(
        [pcd], 
        window_name="SLAM3R Full Scene Reconstruction",
        width=1280, 
        height=960,
        point_show_normal=False
    )

if __name__ == "__main__":
    # Point this to your actual directory containing the test frames
    INPUT_IMAGE_DIR = "../frames/" 
    
    run_full_reconstruction(img_dir=INPUT_IMAGE_DIR, device='mps')