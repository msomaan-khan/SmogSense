
import torch
from torch import nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):

    def __init__(self, seq_len, patch_len, stride, d_model, dropout):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        assert seq_len >= patch_len
        assert (seq_len - patch_len) % stride == 0
        self.num_patches = (seq_len - patch_len) // stride + 1
        self.projection = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, channels = x.shape
        assert length == self.seq_len
        x = x.transpose(1, 2)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = x.reshape(batch * channels, self.num_patches, self.patch_len)
        x = self.projection(x)
        x = x + self.position
        return self.dropout(x)

class SmogPatchTST(nn.Module):

    def __init__(self, input_dim, seq_len=72, patch_len=12, stride=6, d_model=64, n_heads=4, num_layers=2, ff_dim=128, dropout=0.1, fusion_dim=64, output_dim=3):
        super().__init__()
        assert d_model % n_heads == 0
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.d_model = d_model
        self.output_dim = output_dim
        self.patch_embedding = PatchEmbedding(seq_len=seq_len, patch_len=patch_len, stride=stride, d_model=d_model, dropout=dropout)
        self.num_patches = self.patch_embedding.num_patches
        self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout, activation='gelu', batch_first=True, norm_first=True) for _ in range(num_layers)])
        self.encoder_norm = nn.LayerNorm(d_model)
        self.temporal_pool = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))
        self.feature_fusion = nn.Sequential(nn.Linear(input_dim * d_model, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(), nn.Dropout(dropout))
        self.forecast_head = nn.Linear(fusion_dim, output_dim)

    def forward(self, x, return_attention=False):
        batch, length, channels = x.shape
        assert channels == self.input_dim
        assert length == self.seq_len
        x = self.patch_embedding(x)
        for layer in self.encoder:
            x = layer(x)
        x = self.encoder_norm(x)
        attention_scores = self.temporal_pool(x)
        attention_weights = torch.softmax(attention_scores, dim=1)
        x = torch.sum(x * attention_weights, dim=1)
        x = x.reshape(batch, channels, self.d_model)
        x = x.flatten(start_dim=1)
        x = self.feature_fusion(x)
        predictions = self.forecast_head(x)
        if return_attention:
            attention_weights = attention_weights.reshape(batch, channels, self.num_patches)
            return (predictions, attention_weights)
        return predictions

class MaskAwareRevIN(nn.Module):

    def __init__(self, eps=1e-05, min_std=0.05, min_observations=6):
        super().__init__()
        self.eps = eps
        self.min_std = min_std
        self.min_observations = min_observations

    def normalize(self, values, missing_mask):
        observed = missing_mask < 0.5
        safe_values = torch.where(observed, values, torch.zeros_like(values))
        count = observed.sum(dim=1, keepdim=True)
        safe_count = count.clamp(min=1)
        mean = safe_values.sum(dim=1, keepdim=True) / safe_count
        centered = torch.where(observed, safe_values - mean, torch.zeros_like(values))
        variance = centered.square().sum(dim=1, keepdim=True) / safe_count
        std = torch.sqrt(variance + self.eps).clamp(min=self.min_std)
        sufficient = count >= self.min_observations
        mean = torch.where(sufficient, mean, torch.zeros_like(mean))
        std = torch.where(sufficient, std, torch.ones_like(std))
        mean = mean.detach()
        std = std.detach()
        normalized = torch.where(observed, (safe_values - mean) / std, torch.zeros_like(values))
        return (normalized, mean, std)

    def denormalize(self, predictions, mean, std):
        return predictions * std + mean

class LocalPatch(nn.Module):

    def __init__(self, net, features, recipe):
        super().__init__()
        self.net = net
        self.features = features
        self.recipe = recipe
        self.norm = MaskAwareRevIN(**REVIN_SETTINGS)

    def forward(self, x, return_attention=False):
        ix = self.features.index
        obs = x[:, :, ix('missing_mask')] < 0.5
        k = ix('pm25_input') if 'pm25_input' in self.features else ix('pm25_recovered')
        raw = x[:, :, k]

        def average(n):
            m = obs[:, -n:]
            return raw[:, -n:].masked_fill(~m, 0).sum(1, True) / m.sum(1, True).clamp_min(1)
        anchor = torch.where(obs[:, -24:].any(1, True), average(24), average(72))
        mu = torch.zeros_like(anchor)
        sd = torch.ones_like(anchor)
        z = x.clone()
        if self.recipe['revin']:
            _, mu, sd = self.norm.normalize(raw, (~obs).float())
            available = obs
            if 'spatial_available' in self.features:
                near = x[:, :, ix('spatial_available')] > 0.5
                if 'spatial_pm25' in self.features:
                    j = ix('spatial_pm25')
                    z[:, :, j] = ((x[:, :, j] - mu) / sd).masked_fill(~near, 0)
                else:
                    available = obs | near
            z[:, :, k] = ((raw - mu) / sd).masked_fill(~available, 0)
        y = self.net(z, return_attention=return_attention)
        if return_attention:
            y, att = y
        forecast = y * sd + (anchor if self.recipe['residual'] else mu)
        return (forecast, att) if return_attention else forecast

class Multi11(nn.Module):

    def __init__(self, seed):
        super().__init__()
        self.net = SmogPatchTST(input_dim=len(SPEC['features']), **SPEC['model'])
        self.point = self.net.forecast_head
        self.net.forecast_head = nn.Identity()
        self.warning = nn.Linear(66, 3)
        self.interval = nn.Linear(64, 9)
        self.norm = MaskAwareRevIN(**REVIN_SETTINGS)

    def forward(self, x):
        ix = SPEC['features'].index
        j = ix('pm25_input')
        z = x.clone()
        normalized, mu, sd = self.norm.normalize(x[:, :, j], x[:, :, ix('missing_mask')])
        z[:, :, j] = normalized
        k = ix('spatial_pm25')
        z[:, :, k] = ((x[:, :, k] - mu) / sd).masked_fill(x[:, :, ix('spatial_available')] < 0.5, 0.0)
        h = self.net(z)
        point = self.point(h) * sd + mu
        logits = self.warning(torch.cat([h, mu, sd], 1))
        low, mid, high = self.interval(h).reshape(-1, 3, 3).unbind(-1)
        qs = torch.stack([mid - F.softplus(low), mid, mid + F.softplus(high)], -1)
        return (point, logits, qs * sd.unsqueeze(-1) + mu.unsqueeze(-1))

def restore_model(payload, spec, kind):
    global SPEC, REVIN_SETTINGS
    SPEC = spec
    REVIN_SETTINGS = spec['revin']
    if kind == 'point':
        model = LocalPatch(SmogPatchTST(input_dim=len(spec['features']), **spec['model']), spec['features'], dict(revin=True, residual=False))
        model.load_state_dict(payload['model_state'], strict=True)
    else:
        model = Multi11(42)
        model.load_state_dict(payload['model'], strict=True)
    return model.eval()
