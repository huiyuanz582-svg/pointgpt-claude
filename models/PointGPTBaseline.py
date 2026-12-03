"""baseline-original-pointgpt（8ddfd3d）的坐标回归推理前向。"""

import torch

from .PointGPT import PointTransformer, project_patch_predictions_weighted


class BaselinePointTransformer(PointTransformer):
    """Load the original coordinate-regression denoiser with the shared backbone."""

    def forward(self, noisy_pts, clean_pts=None, type='val', name='', epoch=0,
                max_epoch=None, noise_std=None):
        if type == 'train':
            raise ValueError('BaselinePointTransformer provides the archived inference forward only.')
        neighborhoods, centers, patch_idx = self.group_divider(noisy_pts)
        tokens = self.encoder(neighborhoods)
        batch_size = tokens.shape[0]

        pos = self.pos_embed(centers)
        sos_pos = self.sos_pos.expand(batch_size, -1, -1)
        pos = torch.cat([sos_pos, pos], dim=1)
        relative_position = centers[:, 1:, :] - centers[:, :-1, :]
        relative_norm = torch.norm(relative_position, dim=-1, keepdim=True).clamp_min(1e-6)
        relative_direction = relative_position / relative_norm
        position = torch.cat([centers[:, 0, :].unsqueeze(1), relative_direction], dim=1)
        pos_relative = self.pos_embed(position)

        features = self.blocks(tokens, pos, attn_mask=None, classify=False)[:, 1:, :]
        generated = self.generator_blocks(features, pos_relative, attn_mask=None)
        generated = generated.view(batch_size, self.num_group, self.group_size, 3)
        return project_patch_predictions_weighted(
            generated, centers, patch_idx, neighborhoods,
            num_points=noisy_pts.shape[1], fallback_points=noisy_pts)

