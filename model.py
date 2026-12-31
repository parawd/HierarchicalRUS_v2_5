"""HierarchicalRUS v2.5. R 分类、U 条件高斯瓶颈和 S 门控协同修正。"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal

# =============================================================================
# 温和梯度缩放算子（前向恒等，反向按 scale 缩放梯度）
# =============================================================================


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.scale == 0.0:
            return torch.zeros_like(grad_output), None
        return grad_output * ctx.scale, None


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return x.detach()
    if scale == 1.0:
        return x
    return _GradScaleFn.apply(x, scale)


# =============================================================================
# 单标签分类、超额置信度 TCP 与有界对数几率融合函数
# =============================================================================


def classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """单标签多分类交叉熵损失（支持样本级难例加权）。"""
    per_sample = F.cross_entropy(
        logits.float(),
        labels.long(),
        label_smoothing=label_smoothing,
        reduction="none",
    )
    if sample_weights is not None:
        w = sample_weights.float().view_as(per_sample)
        return (per_sample * w).mean()
    return per_sample.mean()


def true_class_prob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """计算真实类别概率（TCP）目标，返回形状 [B, 1]。"""
    probs = F.softmax(logits.float(), dim=-1)
    return probs.gather(1, labels.long().unsqueeze(1))


def tcp_regression_loss(
    pred_tcp: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """单个分支的 TCP 均方误差回归损失（目标分支 Logit 停止梯度）。"""
    target = true_class_prob(logits.detach(), labels)
    return F.mse_loss(pred_tcp.float().view_as(target), target)


def branch_tcp_loss(
    branch_tcp: torch.Tensor,
    branch_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """多分支 TCP 回归损失。branch_tcp: [B, K], branch_logits: [B, K, C]。"""
    num_branches = branch_logits.size(1)
    losses = [
        tcp_regression_loss(branch_tcp[:, k : k + 1], branch_logits[:, k, :], labels)
        for k in range(num_branches)
    ]
    return torch.stack(losses).mean()


def excess_tcp_weight(
    tcp: torch.Tensor,
    num_classes: int,
    floor: float = 0.02,
) -> torch.Tensor:
    """计算超出均匀随机猜测基线 1/C 的归一化超额置信度 ~c ∈ [floor, 1.0]。"""
    chance = 1.0 / max(int(num_classes), 2)
    span = max(1.0 - chance, 1e-6)
    return ((tcp.float() - chance) / span).clamp(min=floor, max=1.0)


def fuse_branch_probs(
    branch_logits: torch.Tensor,
    branch_tcp: torch.Tensor,
    num_classes: Optional[int] = None,
    floor: float = 0.02,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """超额置信度 TCP 概率空间融合，返回 (log_probs [B, C], weights [B, K])。"""
    c = int(num_classes) if num_classes is not None else branch_logits.size(-1)
    rel = excess_tcp_weight(branch_tcp, c, floor=floor)
    weights = rel / rel.sum(dim=1, keepdim=True).clamp_min(eps)
    probs = F.softmax(branch_logits.float(), dim=-1)
    fused_p = (weights.unsqueeze(-1) * probs).sum(dim=1).clamp_min(eps)
    return fused_p.log().to(branch_logits.dtype), weights.to(branch_logits.dtype)


def fuse_prob_ru_s(
    logits_ru: torch.Tensor,
    s_delta_logits: torch.Tensor,
    w_s: torch.Tensor | float,
    tau_s: float = 2.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """固定底座有界对数几率凸插值融合（Product-of-Experts）。

    w_s ∈ [0, 1] 直接作为对数几率插值权重：
      - w_s = 0: 严格退化为基础预测 log P_RU；
      - w_s = 1: 全开协同训练参考分布 log P_cond（与 S 的训练目标尺度完全一致）。
    固定样本的交叉熵关于 w 凸。全开优于零时中间点也优于零，但不保证单调。
    """
    if not torch.is_tensor(w_s):
        w = logits_ru.new_full((logits_ru.size(0), 1), float(w_s), dtype=torch.float32)
    else:
        w = w_s.float()
        if w.ndim == 0:
            w = w.expand(logits_ru.size(0), 1)
        elif w.ndim == 1:
            w = w.unsqueeze(1)
    w = w.clamp(0.0, 1.0)

    log_p_ru = F.log_softmax(logits_ru.float(), dim=-1)
    bounded_delta = float(tau_s) * torch.tanh(s_delta_logits.float())
    log_p_rus = F.log_softmax(log_p_ru + w * bounded_delta, dim=-1)
    return log_p_rus.to(logits_ru.dtype), w.to(logits_ru.dtype)


# =============================================================================
# R 跨样本置信度加权监督对比（支持 A/B/C 模式 + 轮内无梯度 FIFO 队列）与两级信息瓶颈损失
# =============================================================================


class RFeatureQueue:
    """轻量无梯度 FIFO 特征与键置信度队列（每轮 epoch 开始时 reset，保证队列中均为物理异样本 j != i）。"""

    def __init__(self, max_entries: int = 1024) -> None:
        self.max_entries = int(max(0, max_entries))
        self.reset()

    def reset(self) -> None:
        self.feats: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None
        self.mod_ids: Optional[torch.Tensor] = None
        self.sample_ids: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None
        self._next_sid: int = -1

    def __len__(self) -> int:
        return 0 if self.feats is None else int(self.feats.size(0))

    @torch.no_grad()
    def enqueue(
        self,
        r_list: Sequence[torch.Tensor],
        labels: torch.Tensor,
        key_weights: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        if self.max_entries <= 0:
            return
        num_mod = len(r_list)
        batch_size = r_list[0].size(0)
        device = r_list[0].device

        # 相邻 M 行属于同一样本。截断时保留完整样本组，避免偏向靠后的模态。
        capacity = (self.max_entries // num_mod) * num_mod
        if capacity == 0:
            self.reset()
            return
        new_feats = F.normalize(
            torch.stack([r.detach().float() for r in r_list], dim=1).flatten(0, 1), dim=-1
        )
        new_labels = labels.detach().long().repeat_interleave(num_mod)
        new_mods = torch.arange(num_mod, device=device).repeat(batch_size)
        if key_weights is not None:
            new_weights = torch.stack([w.detach().float().reshape(-1) for w in key_weights], dim=1).flatten()
        else:
            new_weights = torch.ones(num_mod * batch_size, device=device)
        batch_sids = torch.arange(self._next_sid, self._next_sid - batch_size, -1, device=device)
        self._next_sid -= batch_size
        new_sids = batch_sids.repeat_interleave(num_mod)

        if self.feats is None:
            feats, ys, mods, sids, ws = new_feats, new_labels, new_mods, new_sids, new_weights
        else:
            feats = torch.cat([self.feats.to(device), new_feats], dim=0)
            ys = torch.cat([self.labels.to(device), new_labels], dim=0)
            mods = torch.cat([self.mod_ids.to(device), new_mods], dim=0)
            sids = torch.cat([self.sample_ids.to(device), new_sids], dim=0)
            ws = torch.cat([self.weights.to(device), new_weights], dim=0)

        if feats.size(0) > capacity:
            feats = feats[-capacity:]
            ys = ys[-capacity:]
            mods = mods[-capacity:]
            sids = sids[-capacity:]
            ws = ws[-capacity:]

        self.feats = feats
        self.labels = ys
        self.mod_ids = mods
        self.sample_ids = sids
        self.weights = ws


def hierarchical_r_supcon(
    r_list: Sequence[torch.Tensor],
    labels: torch.Tensor,
    key_weights: Optional[Sequence[torch.Tensor]] = None,
    mode: str = "B",
    temperature: float = 0.1,
    queue: Optional[RFeatureQueue] = None,
) -> torch.Tensor:
    """R 分支键置信度加权监督对比损失，支持消融模式 A / B / C。

    按键样本停止梯度的超额置信度对正样本对数似然加权，防止低信息弱/噪模态将强模态锚点拉向噪声。
    """
    if mode not in {"A", "B", "C"}:
        raise ValueError(f"Unsupported r_supcon mode: {mode}")

    num_mod = len(r_list)
    batch_size = r_list[0].size(0)
    device = r_list[0].device

    z_q = F.normalize(torch.cat([r.float() for r in r_list], dim=0), dim=-1)
    q_sids = torch.arange(batch_size, device=device, dtype=torch.long).repeat(num_mod)
    q_mods = torch.arange(num_mod, device=device, dtype=torch.long).repeat_interleave(batch_size)
    q_y = labels.long().repeat(num_mod)
    n_q = z_q.size(0)

    if key_weights is not None:
        q_w = torch.cat([w.detach().float().reshape(-1) for w in key_weights], dim=0)
    else:
        q_w = torch.ones(n_q, device=device, dtype=torch.float32)

    if queue is not None and len(queue) > 0:
        z_k = torch.cat([z_q, queue.feats.to(device)], dim=0)
        k_sids = torch.cat([q_sids, queue.sample_ids.to(device)], dim=0)
        k_mods = torch.cat([q_mods, queue.mod_ids.to(device)], dim=0)
        k_y = torch.cat([q_y, queue.labels.to(device)], dim=0)
        k_w = torch.cat([q_w, queue.weights.to(device)], dim=0)
    else:
        z_k, k_sids, k_mods, k_y, k_w = z_q, q_sids, q_mods, q_y, q_w

    n_k = z_k.size(0)
    if n_k < 2:
        return z_q.new_zeros(())

    diff_sample = q_sids[:, None] != k_sids[None, :]
    same_mod = q_mods[:, None] == k_mods[None, :]
    q_idx = torch.arange(n_q, device=device)
    k_idx = torch.arange(n_k, device=device)
    not_self = q_idx[:, None] != k_idx[None, :]

    if mode == "A":
        cand_mask = diff_sample & same_mod
    elif mode == "B":
        cand_mask = diff_sample
    else:  # mode == "C"
        cand_mask = not_self

    pos_mask = cand_mask & (q_y[:, None] == k_y[None, :])
    valid_rows = pos_mask.any(dim=1)
    if not valid_rows.any():
        return z_q.new_zeros(())

    sim = (z_q @ z_k.t()) / max(temperature, 1e-4)
    cand_valid = cand_mask[valid_rows]
    pos_valid_mask = pos_mask[valid_rows]
    pos_w = pos_valid_mask.float() * k_w.unsqueeze(0)

    sim_valid = sim[valid_rows].masked_fill(~cand_valid, float("-inf"))
    row_max = sim_valid.max(dim=1, keepdim=True).values.detach()
    shifted = (sim[valid_rows] - row_max).masked_fill(~cand_valid, float("-inf"))
    log_denom = torch.logsumexp(shifted, dim=1, keepdim=True)
    log_prob = shifted - log_denom

    safe_log_prob = torch.where(pos_valid_mask, log_prob, torch.zeros_like(log_prob))
    mean_log_pos = (safe_log_prob * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp_min(1e-6)
    return -mean_log_pos.mean()


def u_ib_loss(posteriors: Sequence[Independent], priors: nn.ModuleList, labels: torch.Tensor) -> torch.Tensor:
    """E KL(q_m(U|H) || r_m(U|Y))，先对潜变量维求和，再对样本、模态取均值。
    在 R <- H -> U 且给定 H 后 U 与 Y 条件独立时，上界 I(R;U|Y)。
    只有训练损失查询类别先验，预测路径不依赖标签。
    """
    if not posteriors or len(posteriors) != len(priors):
        raise ValueError("每个模态需要配对的后验和先验")
    return torch.stack(
        [torch.distributions.kl_divergence(q, prior(labels)) for q, prior in zip(posteriors, priors)]
    ).mean()


def kl_standard_normal_per_dim(dist: Independent) -> torch.Tensor:
    """计算高斯后验 N(mu, sigma^2) 到标准先验 N(0, I) 的按维度平均 KL 散度。"""
    base = dist.base_dist
    mu = base.loc.float()
    sigma = base.scale.float().clamp_min(1e-6)
    kl = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * sigma.log())
    return kl.mean()


def s_kl_loss(s_dist: Optional[Independent], ref_tensor: torch.Tensor) -> torch.Tensor:
    if s_dist is None:
        return ref_tensor.new_zeros(())
    return kl_standard_normal_per_dim(s_dist)


# =============================================================================
# 网络模块：ModalEncoder / RBranchEncoder / UBranchEncoder / HybridSynergyExtractor
# =============================================================================


class ModalEncoder(nn.Module):
    """各模态独立神经网络编码器，将原始输入映射到统一维度 D 的仿射 LayerNorm 特征空间。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        latent_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        layers.append(nn.LayerNorm(latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RBranchEncoder(nn.Module):
    """共性分支残差编码器：R^m = LN(shortcut(H^m) + MLP(H^m))，初始不损失主干线性可分性。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.shortcut: nn.Module = (
            nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
        )
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.shortcut(h) + self.mlp(h))


def diagonal_gaussian(stats: torch.Tensor) -> Independent:
    mu, log_var = stats.float().chunk(2, dim=-1)
    std = torch.exp(0.5 * log_var.clamp(-10.0, 8.0))
    return Independent(Normal(mu, std), 1)


class ClassConditionalPrior(nn.Module):
    """每个模态独立学习每个类别的均值与对角 log 方差，初始化为标准正态。"""

    def __init__(self, num_classes: int, dim: int):
        super().__init__()
        self.stats = nn.Embedding(num_classes, 2 * dim)
        nn.init.zeros_(self.stats.weight)

    def forward(self, labels: torch.Tensor) -> Independent:
        return diagonal_gaussian(self.stats(labels.long().reshape(-1)))


class UBranchEncoder(nn.Module):
    """模态独立的 q(U|H)。训练通过 rsample 重参数化，推理使用均值。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 2 * out_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> Independent:
        return diagonal_gaussian(self.net(h))


class HybridSynergyExtractor(nn.Module):
    """O(D) 可靠性加权因子化跨模态协同提取器（支持 attention / bilinear / hybrid + S-VIB）。"""

    def __init__(
        self,
        num_modalities: int,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        arch: str = "hybrid",
        use_vib: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if arch not in {"attention", "bilinear", "hybrid"}:
            raise ValueError(f"Unsupported synergy arch: {arch}")
        self.num_modalities = num_modalities
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.arch = arch
        self.use_vib = use_vib

        if arch in {"attention", "hybrid"}:
            eff_heads = num_heads
            while eff_heads > 1 and (in_dim % eff_heads != 0):
                eff_heads -= 1
            self.mod_embed = nn.Parameter(torch.zeros(1, num_modalities, in_dim))
            nn.init.normal_(self.mod_embed, std=0.02)
            self.attn = nn.MultiheadAttention(
                embed_dim=in_dim,
                num_heads=eff_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm1 = nn.LayerNorm(in_dim)
            self.attn_ffn = nn.Sequential(
                nn.Linear(in_dim, in_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(in_dim * 2, in_dim),
            )
            self.attn_norm2 = nn.LayerNorm(in_dim)

        if arch in {"bilinear", "hybrid"}:
            # 不在投影前加逐对 LayerNorm，避免单模态损坏降权后微弱噪声被重新放大为单位方差
            self.pair_proj = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        fused_dim = (in_dim + out_dim) if arch == "hybrid" else (in_dim if arch == "attention" else out_dim)
        if use_vib:
            self.out_head = nn.Sequential(
                nn.Linear(fused_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, 2 * out_dim),
            )
        else:
            self.out_head = nn.Sequential(
                nn.Linear(fused_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )

    def _compute_factorized_pairs(
        self, h_list: Sequence[torch.Tensor], mod_weights: torch.Tensor
    ) -> torch.Tensor:
        """精确因子化二阶交叉项：令 h_hat_m = (M * w_m) * h_m（等权 w_m = 1/M 时保持单位量级），
        [(sum h_hat_m)^2 - sum h_hat_m^2] / sqrt(2 * M * (M - 1)) 在任意视角数 M >= 2 下保持恒定 O(1) 方差。
        """
        num_mod = len(h_list)
        if num_mod < 2:
            return h_list[0]
        w = mod_weights.detach().float()
        scaled = [(float(num_mod) * w[:, m : m + 1]) * h_m.float() for m, h_m in enumerate(h_list)]
        sum_h = torch.stack(scaled, dim=0).sum(dim=0)
        sum_sq = torch.stack([h_s.square() for h_s in scaled], dim=0).sum(dim=0)
        denom = math.sqrt(2.0 * float(num_mod) * float(num_mod - 1))
        return ((sum_h.square() - sum_sq) / denom).to(h_list[0].dtype)

    def forward(
        self,
        h_list: Sequence[torch.Tensor],
        mod_weights: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Independent]]:
        num_mod = len(h_list)
        batch_size = h_list[0].size(0)
        if mod_weights is None:
            w = h_list[0].new_full((batch_size, num_mod), 1.0 / max(num_mod, 1), dtype=torch.float32)
        else:
            w = mod_weights.detach().float()

        parts: List[torch.Tensor] = []

        if self.arch in {"attention", "hybrid"}:
            tokens = torch.stack(list(h_list), dim=1) + self.mod_embed
            attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
            x = self.attn_norm1(tokens + attn_out)
            x = self.attn_norm2(x + self.attn_ffn(x))
            pooled = (x.float() * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)
            parts.append(pooled)

        if self.arch in {"bilinear", "hybrid"}:
            pair_feat = self._compute_factorized_pairs(h_list, w)
            parts.append(self.pair_proj(pair_feat))

        fused = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        if self.use_vib:
            mu, raw_sigma = self.out_head(fused).chunk(2, dim=-1)
            sigma = F.softplus(raw_sigma) + 1e-6
            dist = Independent(Normal(mu, sigma), 1)
            s = dist.rsample() if sample else mu
            return s, mu, dist

        s = self.out_head(fused)
        return s, s, None


# =============================================================================
# 四组消融共用的模态编码与协同模块
# =============================================================================


class ModalBaseline(nn.Module):
    """Baseline 等权平均各模态的类别概率，输出融合对数概率用于统一分类监督。"""

    def __init__(
        self,
        input_dims: Sequence[int],
        num_classes: int,
        hidden_dims: Sequence[int] = (512, 256),
        latent_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_modalities = len(input_dims)
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        self.modal_encoders = nn.ModuleList(
            ModalEncoder(d, hidden_dims=hidden_dims, latent_dim=latent_dim, dropout=dropout)
            for d in input_dims
        )
        self.modal_cls_heads = nn.ModuleList(nn.Linear(latent_dim, num_classes) for _ in input_dims)

    def classify_features(self, h_list):
        logits = [head(h) for head, h in zip(self.modal_cls_heads, h_list)]
        branches = torch.stack(logits, dim=1)
        # log(mean_m softmax(z_m))，在 log 空间计算以避免极小概率下溢。
        log_probs = torch.logsumexp(F.log_softmax(branches.float(), dim=-1), dim=1) - math.log(
            self.num_modalities
        )
        return {"H": h_list, "modal_logits": logits, "modal_branch_logits": branches, "logits": log_probs}

    def forward(self, x_list):
        return self.classify_features([enc(x) for enc, x in zip(self.modal_encoders, x_list)])


class TCPEncoder(ModalBaseline):
    """Enc+S 内部使用的编码器、单模态分类头和 TCP 头。"""

    def __init__(self, input_dims, num_classes, hidden_dims=(512, 256), latent_dim=256, dropout=0.1):
        super().__init__(input_dims, num_classes, hidden_dims, latent_dim, dropout)
        self.tcp_dropout = nn.Dropout(dropout)
        self.modal_tcp_heads = nn.ModuleList(nn.Linear(latent_dim, 1) for _ in input_dims)

    def classify_features(self, h_list):
        modal_logits = [head(h) for head, h in zip(self.modal_cls_heads, h_list)]
        tcp_logits = torch.cat(
            [head(self.tcp_dropout(h.detach())) for head, h in zip(self.modal_tcp_heads, h_list)],
            dim=1,
        )
        modal_tcp = torch.sigmoid(tcp_logits.float())
        branch_logits = torch.stack(modal_logits, dim=1)
        fused_logits, weights = fuse_branch_probs(branch_logits, modal_tcp.detach(), self.num_classes)
        return {
            "H": h_list,
            "modal_logits": modal_logits,
            "modal_branch_logits": branch_logits,
            "modal_tcp": modal_tcp.to(fused_logits.dtype),
            "modal_weights": weights,
            "logits": fused_logits,
        }


class SynergyBase(nn.Module):
    """Enc+S 和 Enc+RUS 使用相同的协同结构、门控和扰动算法。"""

    def _init_synergy(
        self, attention_heads, synergy_arch, use_s_vib, s_dropout, gate_hidden_dim, gate_init_bias
    ):
        latent_dim, num_classes, gate_mode = self.latent_dim, self.num_classes, self.gate_mode
        self.synergy_extractor = HybridSynergyExtractor(
            num_modalities=self.num_modalities,
            in_dim=latent_dim,
            out_dim=self.s_dim,
            num_heads=attention_heads,
            arch=synergy_arch,
            use_vib=use_s_vib,
            dropout=s_dropout,
        )
        self.s_dropout = nn.Dropout(s_dropout)
        self.s_classifier = nn.Linear(self.s_dim, num_classes, bias=False)
        nn.init.zeros_(self.s_classifier.weight)

        self.register_buffer("_gamma", torch.tensor(1.0))
        if gate_mode == "sample":
            # 闭式诊断特征: [ent_ru, inv_margin, ru_modal_tcp[M], tcp_std, js_mods, ru_tcp_mean, ent_gain, s_conf, s_shift]
            gate_in_dim = self.num_modalities + 8
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in_dim, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, 1),
            )
            nn.init.normal_(self.gate_mlp[-1].weight, std=0.05)
            nn.init.constant_(self.gate_mlp[-1].bias, gate_init_bias)
            self.gamma_logit = None
        else:
            self.gate_mlp = None
            self.gamma_logit = nn.Parameter(torch.tensor(float(gate_init_bias)))

    @property
    def gamma(self) -> torch.Tensor:
        return self._gamma

    @torch.no_grad()
    def set_gamma(self, value: float) -> None:
        self._gamma.fill_(float(value))

    def _s_modules(self) -> List[nn.Module]:
        mods: List[nn.Module] = [self.synergy_extractor, self.s_dropout, self.s_classifier]
        if self.gate_mlp is not None:
            mods.append(self.gate_mlp)
        return mods

    def s_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for mod in self._s_modules():
            params.extend(mod.parameters())
        if self.gamma_logit is not None:
            params.append(self.gamma_logit)
        return params

    @torch.no_grad()
    def _gate_features(
        self,
        modal_logits: Sequence[torch.Tensor],
        modal_tcp: torch.Tensor,
        logits_ru: torch.Tensor,
        ru_tcp_mean: torch.Tensor,
        cond_s_logits: torch.Tensor,
        s_delta_logits: torch.Tensor,
    ) -> torch.Tensor:
        """闭式提取类别数不变的 RU 竞争不确定度、模态冲突度与 S 条件熵减诊断特征。"""
        eps = 1e-6
        max_ent = math.log(max(self.num_classes, 2))

        p_ru = F.softmax(logits_ru.float(), dim=-1).clamp_min(eps)
        ent_ru = -(p_ru * p_ru.log()).sum(dim=-1, keepdim=True) / max_ent
        top2 = p_ru.topk(min(2, self.num_classes), dim=-1).values
        p1 = top2[:, :1]
        p2 = top2[:, 1:2] if top2.size(1) > 1 else torch.zeros_like(p1)
        # 类别数不变 Top-2 竞争度：C=2 时恒等于 1 - (p1 - p2)；C=257 高置信样本 (0.45 vs 0.02) 时为 0.085 而非 0.57
        inv_margin = (2.0 * p2) / (p1 + p2).clamp_min(eps)

        p_mods = [F.softmax(z.float(), dim=-1).clamp_min(eps) for z in modal_logits]
        p_bar = torch.stack(p_mods, dim=0).mean(dim=0).clamp_min(eps)
        js_terms = [(p * (p.log() - p_bar.log())).sum(dim=-1, keepdim=True) for p in p_mods]
        js = torch.stack(js_terms, dim=0).mean(dim=0) / max_ent

        p_cond = F.softmax(cond_s_logits.float(), dim=-1).clamp_min(eps)
        ent_cond = -(p_cond * p_cond.log()).sum(dim=-1, keepdim=True) / max_ent
        ent_gain = ent_ru - ent_cond
        bounded_s = float(self.tau_s) * torch.tanh(s_delta_logits.float())
        p_s_only = F.softmax(bounded_s, dim=-1)
        top2_s = p_s_only.topk(min(2, self.num_classes), dim=-1).values
        ps1 = top2_s[:, :1]
        ps2 = top2_s[:, 1:2] if top2_s.size(1) > 1 else torch.zeros_like(ps1)
        # 配分函数严格约掉，恒等于 tanh((z_(1) - z_(2))/2) ∈ [0, 1]，对任意类别数 C 完全尺度不变
        s_conf = (ps1 - ps2) / (ps1 + ps2).clamp_min(eps)
        s_shift = torch.tanh(s_delta_logits.float()).abs().mean(dim=-1, keepdim=True)

        tcp_f = modal_tcp.detach().float()
        tcp_std = tcp_f.std(dim=1, keepdim=True, unbiased=False)
        feats = [
            ent_ru,
            inv_margin,
            tcp_f,
            tcp_std,
            js,
            ru_tcp_mean.detach().float(),
            ent_gain,
            s_conf,
            s_shift,
        ]
        return torch.cat(feats, dim=1).to(logits_ru.dtype)

    def _run_synergy_and_gate(
        self,
        s_inputs: Sequence[torch.Tensor],
        logits_ru_list: Sequence[torch.Tensor],
        ru_modal_tcp: torch.Tensor,
        ru_weights: torch.Tensor,
        logits_ru: torch.Tensor,
        ru_tcp_mean: torch.Tensor,
        *,
        sample: bool,
    ) -> Dict[str, object]:
        s_feat, s_mu, s_dist = self.synergy_extractor(
            s_inputs, mod_weights=ru_weights.detach(), sample=sample
        )
        s_delta_logits = self.s_classifier(self.s_dropout(s_feat))

        # 全开参考分布 (w_s = 1.0)：用于直接训练 S 分支，彻底消除与门控之间的零初始化死锁
        cond_s_logits, _ = fuse_prob_ru_s(logits_ru.detach(), s_delta_logits, 1.0, tau_s=self.tau_s)

        p_ru_det = F.softmax(logits_ru.detach().float(), dim=-1)
        top2_ru = p_ru_det.topk(min(2, self.num_classes), dim=-1).values
        p1_ru = top2_ru[:, :1]
        p2_ru = top2_ru[:, 1:2] if top2_ru.size(1) > 1 else torch.zeros_like(p1_ru)
        rival_ratio = (2.0 * p2_ru) / (p1_ru + p2_ru).clamp_min(1e-6)
        u_prior = rival_ratio.clamp(0.04, 1.0).sqrt().to(logits_ru.dtype)

        gate_out: Dict[str, object] = {}
        if self.gate_mode == "sample":
            gate_feats = self._gate_features(
                logits_ru_list,
                ru_modal_tcp,
                logits_ru,
                ru_tcp_mean,
                cond_s_logits.detach(),
                s_delta_logits.detach(),
            )
            gate_logit = self.gate_mlp(gate_feats)
            gate_raw = torch.sigmoid(gate_logit) * u_prior
            gate_out["gate_features"] = gate_feats
        else:
            gate_logit = self.gamma_logit.expand(logits_ru.size(0), 1)
            gate_raw = torch.sigmoid(self.gamma_logit).expand(logits_ru.size(0), 1) * u_prior

        gate = (self.gamma * gate_raw).clamp(0.0, 1.0)
        # 推理融合：对 gate 施加 detach()，切断分类损失在已正确样本上盲目推高门控权重的梯度污染
        logits_rus, w_s = fuse_prob_ru_s(logits_ru.detach(), s_delta_logits, gate.detach(), tau_s=self.tau_s)
        gate_out.update(
            {
                "S": s_feat,
                "S_mu": s_mu,
                "S_dist": s_dist,
                "s_logits": s_delta_logits,
                "cond_s_logits": cond_s_logits,
                "gate_logit": gate_logit,
                "gate_raw": gate_raw,
                "gate": gate,
                "gamma": self.gamma,
                "s_prob_weight": w_s,
                "logits_rus": logits_rus,
            }
        )
        return gate_out

    @torch.no_grad()
    def _perturb_single_view_h(
        self,
        h_list: Sequence[torch.Tensor],
        drop_prob: float = 0.5,
        noise_std: float = 0.3,
    ) -> List[torch.Tensor]:
        """随机挑 1 个模态做通道遮挡（+微弱方向扰动），并带入该模态编码器末层 LayerNorm 的
        停止梯度仿射参数 (weight, bias) 重新归一化，确保受损特征范数与真实测试集完全一致，防止门控作弊。
        """
        batch_size = h_list[0].size(0)
        device = h_list[0].device
        chosen = torch.randint(self.num_modalities, (batch_size,), device=device)
        perturbed: List[torch.Tensor] = []

        for m, h_m in enumerate(h_list):
            h_det = h_m.detach()
            sample_mask = (chosen == m).unsqueeze(1)
            if not sample_mask.any():
                perturbed.append(h_det)
                continue

            ln = self.modal_encoders[m].net[-1]
            if isinstance(ln, nn.LayerNorm) and ln.elementwise_affine:
                w_ln = ln.weight.detach().float()
                b_ln = ln.bias.detach().float()
                eps_ln = ln.eps
                safe_w = torch.where(w_ln >= 0, w_ln.clamp_min(1e-4), w_ln.clamp_max(-1e-4))
                z = (h_det.float() - b_ln) / safe_w
            else:
                w_ln, b_ln, eps_ln = None, None, 1e-5
                z = F.layer_norm(h_det.float(), (self.latent_dim,), eps=eps_ln)

            keep_prob = max(1.0 - float(drop_prob), 0.1)
            keep_mask = (torch.rand_like(z) < keep_prob).float()
            z_corrupt = z * keep_mask
            if noise_std > 0.0:
                z_corrupt = z_corrupt + torch.randn_like(z) * float(noise_std)

            h_re = F.layer_norm(z_corrupt, (self.latent_dim,), weight=w_ln, bias=b_ln, eps=eps_ln).to(
                h_det.dtype
            )
            perturbed.append(torch.where(sample_mask, h_re, h_det))
        return perturbed


class EncS(SynergyBase):
    """独立的 Enc+S。冻结普通 TCP 编码器，在原始 H 上提取 S，完全不构造 R 和 U。"""

    def __init__(
        self,
        backbone: TCPEncoder,
        *,
        s_dim=None,
        attention_heads=4,
        synergy_arch="hybrid",
        use_s_vib=True,
        gate_mode="sample",
        gate_hidden_dim=32,
        gate_init_bias=-1.5,
        tau_s=2.5,
        s_dropout=0.1,
    ):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.num_modalities = backbone.num_modalities
        self.latent_dim = backbone.latent_dim
        self.num_classes = backbone.num_classes
        self.s_dim = s_dim or max(self.latent_dim // 2, 32)
        self.gate_mode = gate_mode
        self.tau_s = tau_s
        self._init_synergy(
            attention_heads, synergy_arch, use_s_vib, s_dropout, gate_hidden_dim, gate_init_bias
        )

    @property
    def modal_encoders(self):
        return self.backbone.modal_encoders

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _correct(self, base):
        tcp = base["modal_tcp"]
        out = self._run_synergy_and_gate(
            base["H"],
            base["modal_logits"],
            tcp,
            base["modal_weights"],
            base["logits"],
            tcp.mean(dim=1, keepdim=True),
            sample=self.training,
        )
        # 保留共享 S 训练接口中的 logits_ru / logits_rus，分别表示修正前与修正后。
        out.update(H=base["H"], logits_ru=base["logits"], logits=out["logits_rus"])
        return out

    def forward(self, x_list, *, include_synergy=True):
        with torch.no_grad():
            base = self.backbone(x_list)
        if not include_synergy:
            return {"H": base["H"], "logits_ru": base["logits"], "logits": base["logits"]}
        return self._correct(base)

    def forward_synergy_aux(self, h_list, *, drop_prob=0.5, noise_std=0.3):
        with torch.no_grad():
            h_aux = self._perturb_single_view_h(h_list, drop_prob=drop_prob, noise_std=noise_std)
            base = self.backbone.classify_features(h_aux)
        return self._correct(base)


class StagedRUS(SynergyBase):
    """Enc+RU 和 Enc+RUS 共用的分阶段模型，支持读取各阶段的中间预测。"""

    def __init__(
        self,
        input_dims: Sequence[int],
        num_classes: int,
        hidden_dims: Sequence[int] = (512, 256),
        latent_dim: int = 256,
        r_dim: Optional[int] = None,
        u_dim: Optional[int] = None,
        s_dim: Optional[int] = None,
        share_r_classifier: bool = True,
        isolate_u: bool = False,
        tau_u: float = 1.5,
        attention_heads: int = 4,
        synergy_arch: str = "hybrid",
        use_s_vib: bool = True,
        gate_mode: str = "sample",
        gate_hidden_dim: int = 32,
        gate_init_bias: float = -1.5,
        tau_s: float = 2.5,
        enc_dropout: float = 0.1,
        ru_dropout: float = 0.1,
        s_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if gate_mode not in {"global", "sample"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")

        self.num_modalities = len(input_dims)
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.r_dim = int(r_dim) if r_dim is not None else max(latent_dim, num_classes)
        self.u_dim = int(u_dim) if u_dim is not None else max(latent_dim // 2, num_classes, 32)
        self.s_dim = int(s_dim) if s_dim is not None else max(latent_dim // 2, 32)
        self.share_r_classifier = bool(share_r_classifier)
        self.isolate_u = bool(isolate_u)
        self.tau_u = float(tau_u)
        self.gate_mode = gate_mode
        self.tau_s = float(tau_s)

        # ----- 1. 各模态独立编码器 -----
        self.modal_encoders = nn.ModuleList(
            ModalEncoder(d, hidden_dims=hidden_dims, latent_dim=latent_dim, dropout=enc_dropout)
            for d in input_dims
        )
        self.tcp_dropout = nn.Dropout(ru_dropout)

        # ----- 2. 层级 1：跨模态类别共性 R^m（残差同维映射 + 置信度保护共享分类头）-----
        self.r_encoders = nn.ModuleList(
            RBranchEncoder(latent_dim, self.r_dim, dropout=ru_dropout) for _ in input_dims
        )
        self.ru_dropout = nn.Dropout(ru_dropout)
        if self.share_r_classifier:
            self.r_classifier: Optional[nn.Linear] = nn.Linear(self.r_dim, num_classes)
            self.r_classifiers: Optional[nn.ModuleList] = None
        else:
            self.r_classifier = None
            self.r_classifiers = nn.ModuleList(nn.Linear(self.r_dim, num_classes) for _ in input_dims)
        self.r_tcp_heads = nn.ModuleList(nn.Linear(self.r_dim, 1) for _ in input_dims)

        # ----- 3. 层级 2：单模态独特补充 U^m（无末层 LN + 有界增量 + 零初始化残差 TCP 头）-----
        self.u_encoders = nn.ModuleList(
            UBranchEncoder(latent_dim, self.u_dim, dropout=ru_dropout) for _ in input_dims
        )
        self.u_priors = nn.ModuleList(ClassConditionalPrior(num_classes, self.u_dim) for _ in input_dims)
        self.u_dropout = nn.Dropout(ru_dropout)
        self.u_delta_heads = nn.ModuleList(nn.Linear(self.u_dim, num_classes, bias=False) for _ in input_dims)
        for head in self.u_delta_heads:
            nn.init.zeros_(head.weight)

        self.ru_modal_tcp_heads = nn.ModuleList(nn.Linear(self.r_dim + self.u_dim, 1) for _ in input_dims)
        for head in self.ru_modal_tcp_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        # ----- 4. 层级 3：跨模态协同 S（O(D) 因子化二阶交互 + S-VIB + 零初始化修正头）-----
        self._init_synergy(
            attention_heads, synergy_arch, use_s_vib, s_dropout, gate_hidden_dim, gate_init_bias
        )
        self.register_buffer("_gamma_u", torch.tensor(1.0))
        self.register_buffer("_gamma_u_tcp", torch.tensor(1.0))
        self._frozen_ru = False
        self._frozen_r = False

    @property
    def gamma_u(self) -> torch.Tensor:
        return self._gamma_u

    @property
    def gamma_u_tcp(self) -> torch.Tensor:
        return self._gamma_u_tcp

    @torch.no_grad()
    def set_gamma_u(self, cls_value: float, tcp_value: Optional[float] = None) -> None:
        self._gamma_u.fill_(float(cls_value))
        self._gamma_u_tcp.fill_(float(cls_value if tcp_value is None else tcp_value))

    def _r_modules(self) -> List[nn.Module]:
        mods: List[nn.Module] = [
            self.modal_encoders,
            self.r_encoders,
            self.ru_dropout,
            self.tcp_dropout,
            self.r_tcp_heads,
        ]
        if self.r_classifier is not None:
            mods.append(self.r_classifier)
        if self.r_classifiers is not None:
            mods.append(self.r_classifiers)
        return mods

    def _u_modules(self) -> List[nn.Module]:
        return [self.u_encoders, self.u_priors, self.u_dropout, self.u_delta_heads, self.ru_modal_tcp_heads]

    def _ru_modules(self) -> List[nn.Module]:
        return self._r_modules() + self._u_modules()

    def ru_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for mod in self._ru_modules():
            params.extend(mod.parameters())
        return params

    def set_stage(self, stage: str) -> None:
        if stage not in {"r", "u", "ru", "s", "joint"}:
            raise ValueError(f"Unsupported stage: {stage}")
        train_r = stage in {"r", "ru", "joint"}
        train_u = stage in {"u", "ru", "joint"}
        self._frozen_r = not train_r
        train_s = stage in {"s", "joint"}
        self._frozen_ru = not (train_r or train_u)

        for mod in self._r_modules():
            for p in mod.parameters():
                p.requires_grad = train_r
            if not train_r:
                mod.eval()
        for mod in self._u_modules():
            for p in mod.parameters():
                p.requires_grad = train_u
            if not train_u:
                mod.eval()
        for mod in self._s_modules():
            for p in mod.parameters():
                p.requires_grad = train_s
            if not train_s:
                mod.eval()
        if self.gamma_logit is not None:
            self.gamma_logit.requires_grad = train_s

    def train(self, mode: bool = True) -> "StagedRUS":
        super().train(mode)
        if mode and self._frozen_r:
            for mod in self._r_modules():
                mod.eval()
        if mode and self._frozen_ru:
            for mod in self._ru_modules():
                mod.eval()
        return self

    def _classify_r(
        self,
        r_feat: torch.Tensor,
        m: int,
        alpha_m: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """共享分类头参数级梯度保护：仅按模态可靠度缩放流向 C_R 权重/偏置的梯度，保持弱模态编码器 100% 对齐梯度。"""
        dropped = self.ru_dropout(r_feat)
        if self.r_classifier is None:
            return self.r_classifiers[m](dropped)
        w = self.r_classifier.weight
        b = self.r_classifier.bias
        z_full = F.linear(dropped, w, b)
        if alpha_m is None or not self.training or self._frozen_r:
            return z_full
        b_det = b.detach() if b is not None else None
        z_froze_head = F.linear(dropped, w.detach(), b_det)
        alpha = alpha_m.detach().to(z_full.dtype)
        return alpha * z_full + (1.0 - alpha) * z_froze_head

    def forward_synergy_aux(
        self,
        h_list: Sequence[torch.Tensor],
        *,
        drop_prob: float = 0.5,
        noise_std: float = 0.3,
    ) -> Dict[str, object]:
        """无梯度单视角遮挡重归一化辅助流：不触碰任何 E_m / R / U 参数，仅用于防饱和训练 S 与门控。"""
        with torch.no_grad():
            h_aux = self._perturb_single_view_h(h_list, drop_prob=drop_prob, noise_std=noise_std)
            ru_mods = self._ru_modules()
            prev_modes = [mod.training for mod in ru_mods]
            try:
                for mod in ru_mods:
                    mod.eval()
                r_list = [enc_r(h_m) for enc_r, h_m in zip(self.r_encoders, h_aux)]
                r_tcp_logits = torch.cat([head(r_m) for head, r_m in zip(self.r_tcp_heads, r_list)], dim=1)
                logits_r_list = [self._classify_r(r_m, m) for m, r_m in enumerate(r_list)]

                u_list = [enc_u(h_m).mean for enc_u, h_m in zip(self.u_encoders, h_aux)]
                raw_dz = [head(u_m) for head, u_m in zip(self.u_delta_heads, u_list)]
                gu_cls = float(self.gamma_u.item())
                gu_tcp = float(self.gamma_u_tcp.item())
                dz_u = [(gu_cls * self.tau_u) * torch.tanh(dz.float()).to(dz.dtype) for dz in raw_dz]
                logits_ru_list = [z_rm + dz for z_rm, dz in zip(logits_r_list, dz_u)]
                ru_branch_logits = torch.stack(logits_ru_list, dim=1)

                ru_tcp_delta = torch.cat(
                    [
                        head(torch.cat([r_m, u_m], dim=-1))
                        for head, r_m, u_m in zip(self.ru_modal_tcp_heads, r_list, u_list)
                    ],
                    dim=1,
                )
                ru_modal_tcp = torch.sigmoid((r_tcp_logits + gu_tcp * ru_tcp_delta).float()).to(
                    ru_branch_logits.dtype
                )
                logits_ru, ru_weights = fuse_branch_probs(ru_branch_logits, ru_modal_tcp, self.num_classes)
                ru_tcp_mean = ru_modal_tcp.mean(dim=1, keepdim=True)
            finally:
                for mod, mode in zip(ru_mods, prev_modes):
                    mod.train(mode)

        aux_out = self._run_synergy_and_gate(
            h_aux,
            logits_ru_list,
            ru_modal_tcp,
            ru_weights,
            logits_ru,
            ru_tcp_mean,
            sample=self.training,
        )
        aux_out["logits_ru"] = logits_ru
        return aux_out

    def forward(
        self,
        x_list: Sequence[torch.Tensor],
        *,
        include_u: bool = True,
        include_synergy: bool = True,
        u_enc_grad_scale: float = 0.05,
        s_enc_grad_scale: float = 0.2,
    ) -> Dict[str, object]:
        if include_synergy and not include_u:
            raise ValueError("include_synergy=True 要求 include_u=True。")

        ru_grad_on = torch.is_grad_enabled() and (not self._frozen_ru)
        with torch.set_grad_enabled(ru_grad_on):
            # ----- 1. 各模态独立神经网络编码器 -----
            h_list = [enc(x) for enc, x in zip(self.modal_encoders, x_list)]

            # ----- 2. 层级 1：跨模态类别共性 R^m + 置信度保护共享分类头 + 超额 TCP 概率融合 -----
            r_list = [enc_r(h_m) for enc_r, h_m in zip(self.r_encoders, h_list)]
            r_tcp_logits = torch.cat(
                [head(self.tcp_dropout(r_m.detach())) for head, r_m in zip(self.r_tcp_heads, r_list)],
                dim=1,
            )
            r_tcp = torch.sigmoid(r_tcp_logits.float())
            r_rel = excess_tcp_weight(r_tcp.detach(), self.num_classes, floor=0.05)
            r_mod_share = r_rel / r_rel.sum(dim=1, keepdim=True).clamp_min(1e-6)
            r_head_alphas = r_mod_share * float(self.num_modalities)

            logits_r_list = [
                self._classify_r(r_m, m, alpha_m=r_head_alphas[:, m : m + 1]) for m, r_m in enumerate(r_list)
            ]
            r_branch_logits = torch.stack(logits_r_list, dim=1)
            logits_r, r_weights = fuse_branch_probs(r_branch_logits, r_tcp.detach(), self.num_classes)
            r_tcp = r_tcp.to(logits_r.dtype)

            out: Dict[str, object] = {
                "H": h_list,
                "R_list": r_list,
                "logits_r_list": logits_r_list,
                "r_branch_logits": r_branch_logits,
                "r_tcp_logits": r_tcp_logits.detach(),
                "r_tcp": r_tcp,
                "r_weights": r_weights,
                "logits_r": logits_r,
            }

            if not include_u:
                return out

            # ----- 3. 层级 2：单模态独特补充 U^m + 对称校准 (gamma_u, gamma_u_tcp) + 2x2 诊断张量 -----
            eff_u_grad = 0.0 if (self._frozen_ru or self.isolate_u) else float(u_enc_grad_scale)
            u_inputs = [scale_grad(h_m, eff_u_grad) for h_m in h_list]
            u_dists = [enc_u(h_in) for enc_u, h_in in zip(self.u_encoders, u_inputs)]
            u_list = [q.rsample() if self.u_encoders.training else q.mean for q in u_dists]
            raw_delta_u = [head(self.u_dropout(u_m)) for head, u_m in zip(self.u_delta_heads, u_list)]
            unscaled_delta_u = [self.tau_u * torch.tanh(dz.float()).to(dz.dtype) for dz in raw_delta_u]
            u_train_logits_list = [z_rm.detach() + dz for z_rm, dz in zip(logits_r_list, unscaled_delta_u)]
            u_train_branch_logits = torch.stack(u_train_logits_list, dim=1)

            ru_tcp_delta = torch.cat(
                [
                    head(self.u_dropout(torch.cat([r_m.detach(), u_m.detach()], dim=-1)))
                    for head, r_m, u_m in zip(self.ru_modal_tcp_heads, r_list, u_list)
                ],
                dim=1,
            )
            u_train_tcp = torch.sigmoid((r_tcp_logits.detach() + ru_tcp_delta).float()).to(logits_r.dtype)

            gu_cls = float(self.gamma_u.item())
            gu_tcp = float(self.gamma_u_tcp.item())
            delta_u = [gu_cls * dz for dz in unscaled_delta_u]
            logits_ru_list = [z_rm.detach() + dz for z_rm, dz in zip(logits_r_list, delta_u)]
            ru_branch_logits = torch.stack(logits_ru_list, dim=1)

            ru_tcp_logits = r_tcp_logits.detach() + gu_tcp * ru_tcp_delta
            ru_modal_tcp = torch.sigmoid(ru_tcp_logits.float()).to(logits_r.dtype)
            logits_ru, ru_weights = fuse_branch_probs(
                ru_branch_logits, ru_modal_tcp.detach(), self.num_classes
            )
            ru_tcp_mean = ru_modal_tcp.mean(dim=1, keepdim=True)

            out.update(
                {
                    "U_list": u_list,
                    "U_dists": u_dists,
                    "raw_delta_u": raw_delta_u,
                    "unscaled_delta_u": unscaled_delta_u,
                    "u_train_logits_list": u_train_logits_list,
                    "u_train_branch_logits": u_train_branch_logits,
                    "u_train_tcp": u_train_tcp,
                    "ru_tcp_delta": ru_tcp_delta.detach(),
                    "delta_u": delta_u,
                    "logits_ru_list": logits_ru_list,
                    "ru_branch_logits": ru_branch_logits,
                    "ru_modal_tcp": ru_modal_tcp,
                    "ru_modal_weights": ru_weights,
                    "ru_tcp_mean": ru_tcp_mean,
                    "logits_ru": logits_ru,
                    "gamma_u": self.gamma_u,
                    "gamma_u_tcp": self.gamma_u_tcp,
                }
            )

            if not include_synergy:
                return out

        # ----- 4. 层级 3：跨模态协同 S（视角自适应梯度缩放 + 全开训练参考 / 解耦门控推理）-----
        eff_s_grad = 0.0 if self._frozen_ru else (float(s_enc_grad_scale) / max(1, self.num_modalities - 1))
        s_inputs = [scale_grad(h, eff_s_grad) for h in h_list]
        out.update(
            self._run_synergy_and_gate(
                s_inputs,
                logits_ru_list,
                ru_modal_tcp,
                ru_weights,
                logits_ru,
                ru_tcp_mean,
                sample=self.training,
            )
        )
        return out


HierarchicalRUS = StagedRUS
