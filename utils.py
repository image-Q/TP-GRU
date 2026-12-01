# Copyright (c) 2022, Zikang Zhou. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for history-only motion and per-scene neighbor selection.
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data


class TemporalData(Data):

    def __init__(self,
                 x: Optional[torch.Tensor] = None,
                 positions: Optional[torch.Tensor] = None,
                 edge_index: Optional[torch.Tensor] = None,
                 edge_attrs: Optional[List[torch.Tensor]] = None,
                 y: Optional[torch.Tensor] = None,
                 num_nodes: Optional[int] = None,
                 padding_mask: Optional[torch.Tensor] = None,
                 bos_mask: Optional[torch.Tensor] = None,
                 rotate_angles: Optional[torch.Tensor] = None,
                 lane_vectors: Optional[torch.Tensor] = None,
                 is_intersections: Optional[torch.Tensor] = None,
                 turn_directions: Optional[torch.Tensor] = None,
                 traffic_controls: Optional[torch.Tensor] = None,
                 lane_actor_index: Optional[torch.Tensor] = None,
                 lane_actor_vectors: Optional[torch.Tensor] = None,
                 seq_id: Optional[int] = None,
                 **kwargs) -> None:
        if x is None:
            super(TemporalData, self).__init__()
            return
        super(TemporalData, self).__init__(x=x, positions=positions, edge_index=edge_index, y=y, num_nodes=num_nodes,
                                           padding_mask=padding_mask, bos_mask=bos_mask, rotate_angles=rotate_angles,
                                           lane_vectors=lane_vectors, is_intersections=is_intersections,
                                           turn_directions=turn_directions, traffic_controls=traffic_controls,
                                           lane_actor_index=lane_actor_index, lane_actor_vectors=lane_actor_vectors,
                                           seq_id=seq_id, **kwargs)
        if edge_attrs is not None:
            for t in range(self.x.size(1)):
                self[f'edge_attr_{t}'] = edge_attrs[t]

    def __inc__(self, key, value, *args):
        if key == 'lane_actor_index':
            return torch.tensor([[self['lane_vectors'].size(0)], [self.num_nodes]])
        else:
            return super().__inc__(key, value)


class DistanceDropEdge(object):

    def __init__(self, max_distance: Optional[float] = None) -> None:
        self.max_distance = max_distance

    def __call__(self,
                 edge_index: torch.Tensor,
                 edge_attr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.max_distance is None:
            return edge_index, edge_attr
        row, col = edge_index
        mask = torch.norm(edge_attr, p=2, dim=-1) < self.max_distance
        edge_index = torch.stack([row[mask], col[mask]], dim=0)
        edge_attr = edge_attr[mask]
        return edge_index, edge_attr


def historical_velocity(
        positions: torch.Tensor, padding_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Use consecutive valid history positions at the Argoverse 1 rate of 10 Hz."""
    velocity = torch.zeros_like(positions)
    valid = torch.zeros_like(padding_mask)
    valid[:, 1:] = ~padding_mask[:, 1:] & ~padding_mask[:, :-1]
    displacement = positions[:, 1:] - positions[:, :-1]
    velocity[:, 1:] = displacement.masked_fill(~valid[:, 1:].unsqueeze(-1), 0.0) / 0.1
    return velocity, valid


class ImprovedDropEdge(object):

    def __init__(self, alpha, beta, gamma, min_score=0.1, rate=0.8) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.min_score = min_score
        self.rate = rate

    def __call__(self, edge_index, edge_attr, data, t, history_motion=None):
        features = self.motion_features(edge_index, edge_attr, data, t, history_motion)
        return self.select(edge_index, edge_attr, data, features)

    def motion_features(self, edge_index, edge_attr, data, t, history_motion=None):
        if history_motion is None:
            history_motion = historical_velocity(data['positions'][:, :t + 1],
                                                 data['padding_mask'][:, :t + 1])
        velocities, velocity_valid = history_motion
        row, col = edge_index
        source = velocities[row, t]
        target = velocities[col, t]
        source_speed = source.norm(p=2, dim=-1)
        target_speed = target.norm(p=2, dim=-1)
        pair_valid = velocity_valid[row, t] & velocity_valid[col, t]

        distance = edge_attr.norm(p=2, dim=-1)
        speed_difference = (source_speed - target_speed).abs().masked_fill(~pair_valid, 0.0)
        speed_product = (source_speed * target_speed).clamp_min(1e-6)
        direction_cosine = ((source * target).sum(dim=-1) / speed_product).clamp(-1.0, 1.0)
        direction_cosine = direction_cosine.masked_fill(~pair_valid, 0.0)
        return distance, speed_difference, direction_cosine

    def select(self, edge_index, edge_attr, data, features):
        distance, speed_difference, direction_cosine = features
        scores = -self.alpha * distance - self.beta * speed_difference + self.gamma * direction_cosine
        if 'batch' in data and data['batch'] is not None and getattr(data, 'num_graphs', None) != 1:
            scenes = data['batch'][edge_index[0]]
            keep = torch.zeros_like(scores, dtype=torch.bool)
            for scene in scenes.unique():
                candidates = (scenes == scene).nonzero(as_tuple=True)[0]
                keep[candidates] = self._top_mask(scores[candidates])
        else:
            keep = self._top_mask(scores)
        return edge_index[:, keep], edge_attr[keep], direction_cosine[keep], speed_difference[keep]

    def _top_mask(self, scores):
        count = int(scores.numel() * self.rate)
        if count == 0:
            return torch.zeros_like(scores, dtype=torch.bool)
        cutoff = scores.kthvalue(scores.numel() - count + 1).values
        above = scores > cutoff
        tied = scores == cutoff
        # Break cutoff ties by the existing candidate-edge order within the scene.
        return above | (tied & (tied.long().cumsum(0) <= count - above.sum()))


def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        fan_in = m.in_channels / m.groups
        fan_out = m.out_channels / m.groups
        bound = (6.0 / (fan_in + fan_out)) ** 0.5
        nn.init.uniform_(m.weight, -bound, bound)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.MultiheadAttention):
        if m.in_proj_weight is not None:
            fan_in = m.embed_dim
            fan_out = m.embed_dim
            bound = (6.0 / (fan_in + fan_out)) ** 0.5
            nn.init.uniform_(m.in_proj_weight, -bound, bound)
        else:
            nn.init.xavier_uniform_(m.q_proj_weight)
            nn.init.xavier_uniform_(m.k_proj_weight)
            nn.init.xavier_uniform_(m.v_proj_weight)
        if m.in_proj_bias is not None:
            nn.init.zeros_(m.in_proj_bias)
        nn.init.xavier_uniform_(m.out_proj.weight)
        if m.out_proj.bias is not None:
            nn.init.zeros_(m.out_proj.bias)
        if m.bias_k is not None:
            nn.init.normal_(m.bias_k, mean=0.0, std=0.02)
        if m.bias_v is not None:
            nn.init.normal_(m.bias_v, mean=0.0, std=0.02)
    elif isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                for ih in param.chunk(4, 0):
                    nn.init.xavier_uniform_(ih)
            elif 'weight_hh' in name:
                for hh in param.chunk(4, 0):
                    nn.init.orthogonal_(hh)
            elif 'weight_hr' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias_ih' in name:
                nn.init.zeros_(param)
            elif 'bias_hh' in name:
                nn.init.zeros_(param)
                nn.init.ones_(param.chunk(4, 0)[1])
    elif isinstance(m, nn.GRU):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                for ih in param.chunk(3, 0):
                    nn.init.xavier_uniform_(ih)
            elif 'weight_hh' in name:
                for hh in param.chunk(3, 0):
                    nn.init.orthogonal_(hh)
            elif 'bias_ih' in name:
                nn.init.zeros_(param)
            elif 'bias_hh' in name:
                nn.init.zeros_(param)