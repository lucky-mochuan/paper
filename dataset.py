import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class WaferDataset(Dataset):
    def __init__(self, inputs_path, surface_path, nearwall_path, grid_type='Coarse', is_train=True, scalers=None, aux_target_col=None):
        self.inputs_df = pd.read_csv(inputs_path)
        self.surface_df = pd.read_csv(surface_path)
        self.nearwall_df = pd.read_csv(nearwall_path)
        
        self.inputs_df = self.inputs_df[self.inputs_df['GridType'] == grid_type]
        self.case_ids = self.inputs_df['工况ID'].unique()
        self.surface_df = self.surface_df[self.surface_df['工况ID'].isin(self.case_ids)]
        self.nearwall_df = self.nearwall_df[self.nearwall_df['工况ID'].isin(self.case_ids)]
        self.aux_target_col = self._resolve_aux_target_col(aux_target_col)
        
        all_features = []
        all_coords = []
        all_T = []
        all_qw = []
        
        for case_id in self.case_ids:
            recipe = self.inputs_df[self.inputs_df['工况ID'] == case_id].iloc[0]
            feat = [
                recipe['晶圆转速 [rpm]'], 
                recipe['药液入口温度 [℃]'],
                recipe['药液流量 [L/min]'],
                recipe['小流量背面氮气 [L/min]'],
                recipe['大流量背面氮气 [L/min]']
            ]
            all_features.append(feat)
            
            surf_data = self.surface_df[self.surface_df['工况ID'] == case_id]
            nearwall_data = self.nearwall_df[self.nearwall_df['工况ID'] == case_id]
            self._validate_case(case_id, surf_data, nearwall_data)
            all_coords.append(surf_data[['X [ mm ]', 'Y [ mm ]', 'Z [ mm ]']].values)
            all_T.append(surf_data['Wall Adjacent Temperature [ C ]'].values)
            aux_df = nearwall_data if self.aux_target_col in nearwall_data.columns else surf_data
            all_qw.append(aux_df[self.aux_target_col].values)
            
        self.raw_features = np.array(all_features)
        self.raw_coords = np.array(all_coords) 
        self.raw_T = np.array(all_T)
        self.raw_qw = np.array(all_qw)
        
        if is_train and scalers is None:
            self.feat_scaler = StandardScaler().fit(self.raw_features)
            self.coord_scaler = StandardScaler().fit(self.raw_coords.reshape(-1, 3))
            self.T_scaler = StandardScaler().fit(self.raw_T.reshape(-1, 1))
            self.qw_scaler = StandardScaler().fit(self.raw_qw.reshape(-1, 1))
        else:
            self.feat_scaler = scalers['feat']
            self.coord_scaler = scalers['coord']
            self.T_scaler = scalers['T']
            self.qw_scaler = scalers['qw']
            
    def get_scalers(self):
        return {
            'feat': self.feat_scaler,
            'coord': self.coord_scaler,
            'T': self.T_scaler,
            'qw': self.qw_scaler
        }

    def _resolve_aux_target_col(self, aux_target_col):
        if aux_target_col is not None:
            if aux_target_col not in self.nearwall_df.columns and aux_target_col not in self.surface_df.columns:
                raise ValueError(f"Auxiliary target column not found: {aux_target_col}")
            return aux_target_col

        if 'Bulk Temperature [ C ]' in self.nearwall_df.columns:
            return 'Bulk Temperature [ C ]'
        if 'Wall Heat Flux [ W m^-2 ]' in self.surface_df.columns:
            return 'Wall Heat Flux [ W m^-2 ]'
        raise ValueError("No valid auxiliary physics target found in near-wall or surface data.")

    def _validate_case(self, case_id, surf_data, nearwall_data):
        if surf_data.empty:
            raise ValueError(f"No surface data found for case {case_id}.")
        if nearwall_data.empty:
            raise ValueError(f"No near-wall data found for case {case_id}.")
        if len(surf_data) != len(nearwall_data):
            raise ValueError(
                f"Surface and near-wall point counts differ for case {case_id}: "
                f"{len(surf_data)} vs {len(nearwall_data)}."
            )

    def __len__(self):
        return len(self.case_ids)
        
    def __getitem__(self, idx):
        feat = self.feat_scaler.transform(self.raw_features[idx].reshape(1, -1))[0]
        coords = self.coord_scaler.transform(self.raw_coords[idx])
        T = self.T_scaler.transform(self.raw_T[idx].reshape(-1, 1)).flatten()
        qw = self.qw_scaler.transform(self.raw_qw[idx].reshape(-1, 1)).flatten()
        
        return (torch.tensor(feat, dtype=torch.float32),
                torch.tensor(coords, dtype=torch.float32),
                torch.tensor(T, dtype=torch.float32),
                torch.tensor(qw, dtype=torch.float32))
