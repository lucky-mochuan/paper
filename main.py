import torch
from torch.utils.data import DataLoader
from dataset import WaferDataset
from model import NW_UOMFNO
from loss import total_loss
import numpy as np

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Paths to data
    inputs_path = 'data/inputs_all_merged.csv'
    surface_path = 'data/coarse_grid_surface.csv'
    nearwall_path = 'data/coarse_grid_nearwall.csv'
    
    # Assuming coarse grid for surrogate training dummy
    dataset = WaferDataset(inputs_path, surface_path, nearwall_path, grid_type='Coarse')
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    model = NW_UOMFNO().to(device)
    # 恢复 weight_decay (从1e-2回调到1e-4) 防止过度正则化导致的欠拟合（即误差变大）
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4) 
    # 增加轮数回400，让模型在适中平滑度下重新找回精度极限
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=400, eta_min=1e-5) 
    
    import pickle
    
    print(f"Starting training on {len(dataset)} samples...")
    # 保存 Scaler 以便 evaluate.py 共用相同的逆变换
    with open('scalers.pkl', 'wb') as f:
        pickle.dump(dataset.get_scalers(), f)
    
    history_losses = []
        
    for epoch in range(400):
        model.train()
        epoch_loss = 0
        
        for batch in dataloader:
            recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
            
            optimizer.zero_grad()
            
            # Forward pass
            pred_T, pred_qw = model(recipe, coords, calib=False)
            
            # Risk mask requires de-scaling coords locally or just hardcoding the threshold in scaled space
            # but since network processes everything normalized, loss functions should just run natively on normalized space!
            loss, mae = total_loss(pred_T, true_T, pred_qw, true_qw, r_mask=None)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        scheduler.step()
        avg_loss = epoch_loss/len(dataloader)
        history_losses.append(avg_loss)
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/400 - Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")

    torch.save(model.state_dict(), 'nw_uomfno.pth')
    
    # 保存 Loss 数据并画图
    import os
    from visualize import plot_loss_curve
    os.makedirs('results_imgs', exist_ok=True)
    plot_loss_curve(history_losses, save_path='results_imgs/loss_curve_coarse.png')
    
    print("Phase 1 completely. Model saved to 'nw_uomfno.pth'.")

def fine_tune():
    """多保真融合阶段：使用高保真Fine Grid数据进行微调"""
    print("\n--- Starting Phase 2: Multi-Fidelity Fine-Tuning (Fine Grid) ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    import pickle
    with open('scalers.pkl', 'rb') as f:
        scalers = pickle.load(f)
        
    inputs_path = 'data/inputs_all_merged.csv'
    surface_path_fine = 'data/fine_grid_surface.csv'
    nearwall_path_fine = 'data/fine_grid_nearwall.csv'
    
    # 加载高保真数据集，使用粗网格对齐的 Scaler 以保证物理空间一致！
    dataset_fine = WaferDataset(inputs_path, surface_path_fine, nearwall_path_fine, grid_type='Fine', is_train=False, scalers=scalers)
    dataloader_fine = DataLoader(dataset_fine, batch_size=2, shuffle=True)
    
    model = NW_UOMFNO().to(device)
    model.load_state_dict(torch.load('nw_uomfno.pth', map_location=device, weights_only=True))
    
    # 提升微调学习率，允许网络有足够的步幅从“粗网格习惯”转移到“精细网格尖峰特征”上
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    # 延长微调训练轮数，确保其能够充分吸收细网格的高频真实物理分布
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=250, eta_min=1e-6)
    
    history_losses = []
    
    for epoch in range(250):
        model.train()
        epoch_loss = 0
        for batch in dataloader_fine:
            recipe, coords, true_T, true_qw = [b.to(device) for b in batch]
            
            optimizer.zero_grad()
            pred_T, pred_qw = model(recipe, coords, calib=False)
            loss, _ = total_loss(pred_T, true_T, pred_qw, true_qw, r_mask=None)
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        scheduler.step()
        avg_loss = epoch_loss / len(dataloader_fine)
        history_losses.append(avg_loss)
        
        if (epoch + 1) % 50 == 0:
            print(f"Fine-Tune Epoch {epoch+1}/250 - Loss: {avg_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}")
            
    torch.save(model.state_dict(), 'nw_uomfno_mf.pth')
    
    from visualize import plot_loss_curve
    plot_loss_curve(history_losses, save_path='results_imgs/loss_curve_fine.png')
    print("Phase 2 completely. Multi-Fidelity Model saved to 'nw_uomfno_mf.pth'.")

if __name__ == '__main__':
    train()
    fine_tune()
