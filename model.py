import torch
import torch.nn as nn
import torch.nn.functional as F

class FourierFeatureEncoding(nn.Module):
    def __init__(self, input_dim, mapping_size=64, scale=1.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(input_dim, mapping_size) * scale, requires_grad=False)
        
    def forward(self, x):
        x_proj = (2.0 * torch.pi * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class NW_UOMFNO(nn.Module):
    def __init__(self, recipe_dim=5, coord_dim=3, hidden_dim=128):
        super().__init__()
        
        self.recipe_encoder = nn.Sequential(
            nn.Linear(recipe_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 终极平衡方案：完全压制高频噪声(scale=0.08)保留平滑性，但不过度正则化
        self.fourier = FourierFeatureEncoding(coord_dim, mapping_size=64, scale=0.08) 
        
        # 优化2: 引入极坐标/圆柱坐标物理先验，追加距离特征r，原输入128+1维=>改为处理新的维度
        self.coord_encoder = nn.Sequential(
            nn.Linear(128 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.hf_temp_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        
        self.qw_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        
        self.bias_layer = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, recipe, coords, calib=False):
        B, N, _ = coords.shape
        rec_feat = self.recipe_encoder(recipe).unsqueeze(1).expand(-1, N, -1)
        
        # 终极物理坐标系转换：彻底消解 (x,y) 带来的笛卡尔网格波纹伪影
        x = coords[..., 0]
        y = coords[..., 1]
        z = coords[..., 2:]
        
        # 计算纯径向距离 r。强制剥离角度 theta 彻底实现轴对称物理场
        r = torch.sqrt(x**2 + y**2 + 1e-8).unsqueeze(-1)
        
        # 很多真实的晶圆热分布是绝对旋转对称的 (Axisymmetric)
        # 如果把 theta 放进高频傅里叶网络，即使一点点噪声也会被放大成“花瓣状”或“波浪状”的角向畸变
        # 我们这里用全零 tensor 替换 theta，强制网络只能看到半径 r 和高度 z
        theta_zero = torch.zeros_like(r)
        
        cylindrical_coords = torch.cat([r, theta_zero, z], dim=-1)
        
        # 将无角向干扰的极坐标送入傅里叶编码
        fourier_feat = self.fourier(cylindrical_coords)
        concat_pos = torch.cat([fourier_feat, r], dim=-1)
        
        pos_feat = self.coord_encoder(concat_pos)
        
        fused = rec_feat * pos_feat + pos_feat
        
        pred_T = self.hf_temp_decoder(fused).squeeze(-1)
        pred_qw = self.qw_decoder(fused).squeeze(-1)
        
        if calib:
            bias = self.bias_layer(fused.detach()).squeeze(-1)
            pred_T = pred_T + bias
            
        return pred_T, pred_qw
