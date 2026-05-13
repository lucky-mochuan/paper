import torch
from torch.utils.data import DataLoader
from dataset import WaferDataset
from model import NW_UOMFNO
from metrics import calc_mae
import pandas as pd
import pickle

def run_calibration_experiment():
    print("--- Starting Sparse Experimental Calibration Experiment ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    with open('scalers.pkl', 'rb') as f:
        scalers = pickle.load(f)
        
    inputs_path = 'data/inputs_all_merged.csv'
    
    # 转换列名以适配 WaferDataset
    import pandas as pd
    exp_df = pd.read_csv('data/experimental_sparse_fine_merged.csv')
    exp_df = exp_df.rename(columns={
        'X坐标 [mm]': 'X [ mm ]',
        'Y坐标 [mm]': 'Y [ mm ]',
        'Z坐标 [mm]': 'Z [ mm ]',
        '实测温度 [℃]': 'Wall Adjacent Temperature [ C ]'
    })
    # 给缺失的 nearwall field 填充 0 (只是占位)
    if 'Wall Heat Flux [ W m^-2 ]' not in exp_df.columns:
        exp_df['Wall Heat Flux [ W m^-2 ]'] = 0.0
    exp_df.to_csv('data/exp_temp_fixed.csv', index=False)

    # Use sparse experimental data
    ds_exp = WaferDataset(inputs_path, 'data/exp_temp_fixed.csv', 'data/exp_temp_fixed.csv', grid_type='Fine', is_train=False, scalers=scalers)
    dl_exp = DataLoader(ds_exp, batch_size=2, shuffle=True)
    
    model = NW_UOMFNO().to(device)
    model.load_state_dict(torch.load('nw_uomfno_mf.pth', map_location=device, weights_only=True))
    
    # Evaluate pure Multi-Fidelity model on Experimental data (Pre-Calibration)
    model.eval()
    pre_calib_mae_sum = 0
    all_true_T = []
    all_pred_T_pre = []
    for batch in dl_exp:
        recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
        with torch.no_grad():
            pred_T, _ = model(recipe, coords, calib=False)
            pre_calib_mae_sum += torch.nn.functional.l1_loss(pred_T, true_T).item()
            
    print(f"Pre-Calibration Normalized MAE on Sparse Experimental Data: {pre_calib_mae_sum/len(dl_exp):.4f}")
    
    # Train Calibration Branch (Freeze backbone, only train bias_layer)
    for name, param in model.named_parameters():
        if 'bias_layer' not in name:
            param.requires_grad = False
            
    optimizer = torch.optim.AdamW(model.bias_layer.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    
    for epoch in range(100):
        model.train()
        for batch in dl_exp:
            recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
            optimizer.zero_grad()
            # Forward with calib=True
            pred_T, _ = model(recipe, coords, calib=True)
            # Only match sparse temp points
            loss = torch.nn.functional.mse_loss(pred_T, true_T)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
    torch.save(model.state_dict(), 'nw_uomfno_calib.pth')
    
    # Evaluate Post-Calibration
    model.eval()
    post_calib_mae_sum = 0
    with torch.no_grad():
        for batch in dl_exp:
            recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
            # Use calib=True to evaluate
            pred_T, _ = model(recipe, coords, calib=True)
            
            # Inverse transform to physical scale for reporting
            T_scaler = ds_exp.get_scalers()['T']
            
            pred_T_np = T_scaler.inverse_transform(pred_T.cpu().numpy().reshape(-1, 1)).reshape(pred_T.shape)
            true_T_np = T_scaler.inverse_transform(true_T.cpu().numpy().reshape(-1, 1)).reshape(true_T.shape)
            
            post_calib_mae_sum += calc_mae(torch.tensor(pred_T_np), torch.tensor(true_T_np))
            
    # Calculate pre-calib physical MAE
    pre_calib_mae_phys = 0
    with torch.no_grad():
        for batch in dl_exp:
            recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
            pred_T_pre, _ = model(recipe, coords, calib=False)
            
            pred_T_np = T_scaler.inverse_transform(pred_T_pre.cpu().numpy().reshape(-1, 1)).reshape(pred_T_pre.shape)
            true_T_np = T_scaler.inverse_transform(true_T.cpu().numpy().reshape(-1, 1)).reshape(true_T.shape)
            pre_calib_mae_phys += calc_mae(torch.tensor(pred_T_np), torch.tensor(true_T_np))
            
    pre_mae = pre_calib_mae_phys / len(dl_exp)
    post_mae = post_calib_mae_sum / len(dl_exp)
    
    print(f"Pre-Calibration Physical MAE: {pre_mae:.4f} °C")
    print(f"Post-Calibration Physical MAE: {post_mae:.4f} °C")
    print(f"Improvement: {(pre_mae - post_mae)/pre_mae*100:.1f}%")
    
    out_dict = [
        {"Stage": "Simulation Only (NW-UOMFNO w/o Calib)", "MAE on exp points [°C]": float(pre_mae)},
        {"Stage": "Calibrated System (NW-UOMFNO + Calib Branch)", "MAE on exp points [°C]": float(post_mae)}
    ]
    pd.DataFrame(out_dict).to_csv('results_imgs/calibration_table.csv', index=False)
    print("Calibration metrics saved.")

if __name__ == '__main__':
    run_calibration_experiment()