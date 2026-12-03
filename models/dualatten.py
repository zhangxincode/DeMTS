import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json


# =========================================================
# 0. haperparameters reading
# =========================================================
config_path = "/home/zhangxin/projects/DLLM/TraceDetnew/models/config_hyperparameter.json"
with open(config_path, "r") as f:
    cfg = json.load(f)


# =========================
# 1. Schedule Residualization
# =========================
class ScheduleResidualization(nn.Module):
    """
    Remove step-wise global entropy trend induced by diffusion schedule.

    Input:
        H: (T, B, N)
    Output:
        H_res: (T, B, N)
    """
    def __init__(self, eps=1e-6, mode="zscore"):
        super().__init__()
        assert mode in ["center", "zscore"]
        self.eps = eps
        self.mode = mode

    def forward(self, H):
        """
        H: token entropy, shape (T, B, N)
        """
        mu = H.mean(dim=-1, keepdim=True)  # (T, B, 1)

        if self.mode == "center":
            return H - mu

        sigma = H.std(dim=-1, keepdim=True).clamp_min(self.eps)
        H_res = (H - mu) / sigma

        return H_res

# =========================
# 2. Dynamic Token-to-Channel Assignment
# =========================
class DynamicTokenToChannelAssignment(nn.Module):
    """
    Map unstable token-level channels into shared latent semantic channels.

    This version preserves the original MLP-based assignment structure and
    adds a lightweight spectral residual branch.

    Input:
        H_res: (T, B, N)
        E: optional token hidden states, (T, B, N, d_hidden)

    Output:
        Z: semantic-channel representations, (T, B, K, d_model)
        A: token-to-channel assignment, (T, B, N, K)
    """
    def __init__(
        self,
        d_model,
        num_channels,
        max_time=100,
        max_token=512,
        d_hidden=None,
        dropout=0.1,
        num_freqs=16,
        spectral_hidden=None,
        spectral_init=0.05,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_channels = num_channels
        self.max_token = max_token
        self.num_freqs = num_freqs

        if spectral_hidden is None:
            spectral_hidden = d_model

        # entropy scalar -> feature
        self.entropy_embed = nn.Linear(1, d_model)

        # optional hidden-state projection
        if d_hidden is not None:
            # self.hidden_proj = nn.Linear(d_hidden, d_model)
            self.hidden_proj = nn.Sequential(
                nn.Linear(d_hidden, d_model),
            )
        else:
            self.hidden_proj = None

        self.time_pos_embed = nn.Embedding(max_time, d_model)
        self.token_pos_embed = nn.Embedding(max_token, d_model)

        # original assignment generator
        self.assignment_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_channels),
        )

        # fixed graph-free spectral basis over token positions
        spectral_basis = self._build_fourier_basis(max_token, num_freqs)
        self.register_buffer("spectral_basis", spectral_basis, persistent=False)

        # spectral position basis -> channel-aware spectral score
        self.spectral_mlp = nn.Sequential(
            nn.Linear(num_freqs * 2, spectral_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(spectral_hidden, num_channels),
        )

        # token-dependent gate decides how much spectral information is useful
        self.spectral_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_channels),
            nn.Sigmoid(),
        )

        # learnable residual strength, initialized small for stable training
        self.spectral_scale = nn.Parameter(torch.tensor(float(spectral_init)))

        self.out_norm = nn.LayerNorm(d_model)

    def _build_fourier_basis(self, max_token, num_freqs):
        """
        Build fixed Fourier basis over token index.

        Output:
            basis: (max_token, num_freqs * 2)
        """
        pos = torch.arange(max_token).float().unsqueeze(1)
        freq = torch.arange(1, num_freqs + 1).float().unsqueeze(0)

        angle = 2.0 * math.pi * pos * freq / max_token

        basis = torch.cat(
            [torch.sin(angle), torch.cos(angle)],
            dim=-1,
        )

        return basis

    def forward(self, H_res, E=None):
        """
        H_res:
            (T, B, N)

        E:
            optional, (T, B, N, d_hidden)
        """
        T, B, N = H_res.shape
        device = H_res.device

        if N > self.max_token:
            raise ValueError(
                f"N={N} exceeds max_token={self.max_token}. "
                "Please increase max_token."
            )

        # entropy embedding
        X = self.entropy_embed(H_res.unsqueeze(-1))  # (T, B, N, d_model)

        # add optional contextual hidden states
        if E is not None:
            if self.hidden_proj is None:
                raise ValueError("d_hidden must be provided when using E.")

            e1 = self.hidden_proj(E)
            X = X + 0.1 * e1   

        # add time/token position embeddings
        time_ids = torch.arange(T, device=device).view(T, 1, 1)
        token_ids = torch.arange(N, device=device).view(1, 1, N)

        X = X + self.time_pos_embed(time_ids) + self.token_pos_embed(token_ids)

        # original dynamic assignment score
        base_scores = self.assignment_mlp(X)  # (T, B, N, K)

        # spectral residual score
        basis = self.spectral_basis[:N].to(device=device, dtype=X.dtype)   
        spectral_scores = self.spectral_mlp(basis)  # (N, K)
        spectral_scores = spectral_scores.view(1, 1, N, self.num_channels)

        # content-adaptive spectral gate
        spectral_gate = self.spectral_gate(X)  # (T, B, N, K)
        spectral_scores = spectral_gate * spectral_scores

        # preserve original structure and inject spectral bias residually
        scores = base_scores + self.spectral_scale * spectral_scores

        # each token softly selects semantic channels
        A = F.softmax(scores, dim=-1)  # (T, B, N, K)

        # aggregate token features into semantic channels
        Z = torch.matmul(A.transpose(-1, -2), X)  # (T, B, K, D)

        Z = self.out_norm(Z)

        return Z, A  # Test AUROC: 0.8474


# # =========================
# # 3. Content-conditioned Cross-channel Attention
# # =========================
class ContentConditionedCrossChannelAttention(nn.Module):
    """
    Cross-channel attention with diffusion-step-aware confidence prior.

    Input:
        Z: (T, B, K, D)
        C: optional content state, (T, B, D)
        alpha_bar: optional diffusion confidence, (T,) or (T, B)

    Output:
        U: (T, B, K, D)
    """
    def __init__(
        self,
        d_model,
        num_heads=4,
        dropout=0.1,
        use_content_modulation=True,
        use_logit_scaling=True,
        use_residual_gating=True,
    ):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.use_content_modulation = use_content_modulation
        self.use_logit_scaling = use_logit_scaling
        self.use_residual_gating = use_residual_gating

        if use_content_modulation:
            self.content_mod = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 2 * d_model)
            )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model)
        )

    def _compute_confidence(self, T, B, device, dtype):
        """
        Convert diffusion schedule state into confidence gate g in [0, 1].

        alpha_bar:
            (T,) or (T, B) or None

        Returns:
            g: (T, B, 1, 1) for broadcasting
        """
        
        # fallback: linear schedule from low confidence to high confidence
        # g = torch.linspace(0.1, 1.0, T, device=device, dtype=dtype).view(T, 1)
        g = torch.arange(1, T + 1, device=device, dtype=dtype).view(T, 1) / T
        g = g.expand(T, B)

        return g.unsqueeze(-1).unsqueeze(-1)  # (T, B, 1, 1)

    def forward(self, Z, C=None, return_attn=False):
        """
        Args:
            Z: (T, B, K, D)
            C: optional content state, (T, B, D)
            alpha_bar: diffusion confidence prior, e.g. cumulative alpha_bar,
                       shape (T,) or (T, B)
        """
        T, B, K, D = Z.shape
        X = Z

        # 1) content-conditioned FiLM modulation: know states in the step
        if self.use_content_modulation:
            if C is None:
                C = Z.mean(dim=2)  # (T, B, D)

            gamma, beta = self.content_mod(C).chunk(2, dim=-1)
            gamma = gamma.unsqueeze(2)  # (T, B, 1, D)
            beta = beta.unsqueeze(2)    # (T, B, 1, D)
            X = X * (1.0 + gamma) + beta    # 1.0 

        # diffusion-step confidence g(t)
        g = self._compute_confidence(
            T=T,
            B=B,
            device=Z.device,
            dtype=Z.dtype
        )  # (T, B, 1, 1)

        # flatten per (t,b)
        X_flat = X.reshape(T * B, K, D)
        X_norm = self.norm1(X_flat)

        # projections
        Q = self.q_proj(X_norm)
        K_proj = self.k_proj(X_norm)
        V = self.v_proj(X_norm)

        # reshape to multi-head
        Q = Q.view(T * B, K, self.num_heads, self.head_dim).transpose(1, 2)      # (TB, H, K, Dh)
        K_proj = K_proj.view(T * B, K, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(T * B, K, self.num_heads, self.head_dim).transpose(1, 2)

        # attention logits
        logits = torch.matmul(Q, K_proj.transpose(-2, -1)) * self.scale  # (TB, H, K, K)

        # reshape confidence to match attention
        g_flat = g.reshape(T * B, 1, 1, 1)  # (TB, 1, 1, 1)

        # 2) diffusion-aware logit scaling
        if self.use_logit_scaling:
            # early noisy steps => small g => flatter attention
            # import ipdb;ipdb.set_trace()
            logits = logits * g_flat 

        attn = F.softmax(logits, dim=-1)
        attn = self.attn_dropout(attn)

        attn_out = torch.matmul(attn, V)  # (TB, H, K, Dh)
        attn_out = attn_out.transpose(1, 2).contiguous().view(T * B, K, D)
        attn_out = self.out_proj(attn_out)

        # 3) diffusion-aware residual gating
        if self.use_residual_gating:
            attn_out = attn_out * g.reshape(T * B, 1, 1) * g.reshape(T * B, 1, 1)

        X_flat =  attn_out  + X_flat
        X_flat = X_flat + self.ffn(self.norm2(X_flat))

        U = X_flat.reshape(T, B, K, D)

        if return_attn:
            attn = attn.reshape(T, B, self.num_heads, K, K)
            return U, attn

        return U


# =========================
# 4. Channel-wise Temporal Attention
# =========================
class ChannelWiseTemporalAttention(nn.Module):
    """
    For each semantic channel, model its evolution over denoising steps.
    Input:
        U: (T, B, K, d_model)

    Output:
        R: (T, B, K, d_model)
    """
    def __init__(
        self,
        d_model,
        num_heads=4,
        max_time=100,
        dropout=0.1
    ):
        super().__init__()

        self.time_pos_embed = nn.Embedding(max_time, d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, U, return_attn=False):
        """
        U: (T, B, K, d_model)
        """
        T, B, K, D = U.shape
        device = U.device

        # add temporal position embedding
        time_ids = torch.arange(T, device=device)
        time_emb = self.time_pos_embed(time_ids).view(T, 1, 1, D)

        X = U + time_emb

        # reshape to do temporal attention for each channel independently
        # (T, B, K, D) -> (B, K, T, D) -> (B*K, T, D)
        X = X.permute(1, 2, 0, 3).reshape(B * K, T, D)

        Q = self.norm1(X)
        attn_out, attn_weight = self.attn(
            Q, Q, Q,
            need_weights=return_attn,
            average_attn_weights=False
        )

        X1 = X + attn_out
        X = X1 + self.ffn(self.norm2(X1))

        # back to (T, B, K, D)
        R = X.reshape(B, K, T, D).permute(2, 0, 1, 3) 

        if return_attn:
            # attn_weight: (B*K, num_heads, T, T)
            attn_weight = attn_weight.reshape(B, K, *attn_weight.shape[1:])
            return R, attn_weight

        return R


# ===============================================
#  5. Crystallization-aware Trajectory Pooling
# ===============================================
class CrystallizationAwarePooling(nn.Module):
    """
    DLLM-specific trajectory pooling without reveal boundary.

    It emphasizes semantic-channel states that show:
        1. high uncertainty energy;
        2. strong temporal instability;
        3. late-stage denoising importance;
        4. learned semantic relevance.

    Inputs:
        R:          (T, B, K, D)
        H:          (T, B, N), token entropy or residual entropy
        assignment: (T, B, N, K)

    Output:
        feat:       (B, 5 * D)
    """

    def __init__(
        self,
        d_model,
        late_power=1.0,
        eps=1e-6,
        use_abs_entropy=True,
        use_learned_score=True,
    ):
        super().__init__()

        self.late_power = late_power
        self.eps = eps
        self.use_abs_entropy = use_abs_entropy
        self.use_learned_score = use_learned_score

        if use_learned_score:
            self.repr_score = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )

        # learnable fusion weights for DLLM trajectory signals
        self.signal_weight = nn.Parameter(torch.ones(3))

        self.out_norm = nn.LayerNorm(5 * d_model)

    def _normalize_score(self, x):
        """
        x: (T, B, K)
        normalize over time-channel dimension for each sample.
        """
        T, B, K = x.shape
        x_flat = x.permute(1, 0, 2).reshape(B, T * K)

        mean = x_flat.mean(dim=-1, keepdim=True)
        std = x_flat.std(dim=-1, keepdim=True).clamp_min(self.eps)

        x_norm = (x_flat - mean) / std

        return x_norm.reshape(B, T, K).permute(1, 0, 2)

    def forward(self, R, H, assignment, return_info=False):
        """
        R:          (T, B, K, D)
        H:          (T, B, N)
        assignment: (T, B, N, K)
        """
        
        T, B, K, D = R.shape
        device = R.device
        dtype = R.dtype

        # --------------------------------------------------
        # 1. Channel-level uncertainty energy
        # --------------------------------------------------
        if self.use_abs_entropy:
            H_energy = H.abs()
        else:
            H_energy = F.relu(H)
       
        # E_ch[t,b,k] = sum_i A[t,b,i,k] * H[t,b,i]
        channel_energy = torch.matmul(
            H_energy.unsqueeze(-2),
            assignment
        ).squeeze(-2)  # (T, B, K)

        channel_energy = self._normalize_score(channel_energy)

        # --------------------------------------------------
        # 2. Temporal instability: |Delta uncertainty|
        # --------------------------------------------------
        delta_energy = torch.zeros_like(channel_energy)
        delta_energy[1:] = (channel_energy[1:] - channel_energy[:-1]).abs()

        delta_energy = self._normalize_score(delta_energy)

        # --------------------------------------------------
        # 3. Late-step prior
        # --------------------------------------------------
        time_prior = torch.arange(
            1, T + 1,
            device=device,
            dtype=dtype
        ).view(T, 1, 1) / T

        time_prior = time_prior.pow(self.late_power)
        time_prior = time_prior.expand(T, B, K)

        time_prior = self._normalize_score(time_prior)

        # --------------------------------------------------
        # 4. Combine DLLM-native trajectory scores
        # --------------------------------------------------
        weights = F.softmax(self.signal_weight, dim=0)

        trajectory_score = (
            weights[0] * channel_energy
            + weights[1] * delta_energy
            + weights[2] * time_prior
        )  # (T, B, K)

        # --------------------------------------------------
        # 5. Optional learned representation score
        # --------------------------------------------------
        if self.use_learned_score:
            learned_score = self.repr_score(R).squeeze(-1)  # (T, B, K)
            score = trajectory_score + learned_score
            
        else:
            score = trajectory_score

        # normalize into pooling attention over all (t, k)
        attn = F.softmax(
            score.permute(1, 0, 2).reshape(B, T * K),
            dim=-1
        ).reshape(B, T, K)

        attn = attn.permute(1, 0, 2)  # (T, B, K)

        # --------------------------------------------------
        # 6. Main crystallization-aware pooling
        # --------------------------------------------------
        attn_flat = attn.permute(1, 0, 2).reshape(B, 1, T * K)
        R_flat = R.permute(1, 0, 2, 3).reshape(B, T * K, D)
        crystal_pool = torch.bmm(attn_flat, R_flat).squeeze(1)  # (B, D)

        # --------------------------------------------------
        # 7. Complementary DLLM trajectory summaries
        # --------------------------------------------------

        # global trajectory summary
        mean_pool = R.mean(dim=(0, 2))  # (B, D)

        # strongest activation anywhere in trajectory
        max_pool = R.amax(dim=(0, 2))   # (B, D)

        # final denoising state
        last_pool = R[-1].mean(dim=1)   # (B, D)

        # late trajectory summary, not reveal-boundary based
        late_start = max(int(0.5 * T), 0)  # 0.5-0.8466 0.6- 0.8307  0.7-0.8296 0.8-0.8307 0.9- 0.8297
        late_pool = R[late_start:].mean(dim=(0, 2))  # (B, D)

        feat = torch.cat(
            [
                crystal_pool,
                # last_pool,
                # mean_pool,
                late_pool,
                late_pool,
                max_pool,
                max_pool,
            ],
            dim=-1,
        )

        feat = self.out_norm(feat)
        
        if return_info:
            return feat, {
                "pool_attn": attn,                     # (T, B, K)
                "channel_energy": channel_energy,      # (T, B, K)
                "delta_energy": delta_energy,          # (T, B, K)
                "time_prior": time_prior,              # (T, B, K)
                "trajectory_score": trajectory_score,  # (T, B, K)
                "signal_weight": weights.detach(),
            }

        return feat

# =========================
# 5. Full Model
# =========================
class SemanticTemporalHallucinationDetector(nn.Module):
    """
    Full pipeline:

    Entropy H
        -> Schedule Residualization
        -> Dynamic Token-to-Channel Assignment
        -> Content-conditioned Cross-channel Attention
        -> Channel-wise Temporal Attention
        -> Hallucination Prediction

    Input:
        H: (T, B, N)
            token entropy over denoising steps

        E: optional, (T, B, N, d_hidden)
            token hidden states / contextual embeddings

    Output:
        logits: (B, num_classes)
        aux: intermediate results
    """
    def __init__(
        self,
        d_model=64,
        num_channels=48,
        num_classes=2,
        d_hidden=4096,
        max_time=100,
        max_token=512,
        num_cross_heads=4,
        num_temporal_heads=8,
        dropout=0.05, #05,
        residual_mode="center"#""#"zscore"
    ):
        super().__init__()

        self.schedule_residual = ScheduleResidualization(
            mode=residual_mode
        )

        self.token_to_channel = DynamicTokenToChannelAssignment(
            d_model=d_model,
            num_channels=num_channels,
            max_time=max_time,
            max_token=max_token,
            d_hidden=d_hidden,
            dropout=dropout
        )

        self.cross_channel_attn = ContentConditionedCrossChannelAttention(
            d_model=d_model,
            num_heads=num_cross_heads,
            dropout=dropout
        )

        self.temporal_attn = ChannelWiseTemporalAttention(
            d_model=d_model,
            num_heads=num_temporal_heads,
            max_time=max_time,
            dropout=dropout
        )

        # final classifier
        # use mean pool + max pool + last step pool
        self.classifier = nn.Sequential(
            nn.LayerNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
        self.pooling = CrystallizationAwarePooling(
            d_model=d_model,
            late_power=0.2,    # 1-0.8396 0.2-0.8466 0.05-0.8436 0.02-0.8380 1.2-0.8453
            use_abs_entropy=True,
            use_learned_score=True,
        )

    def forward(self, H, E=None, return_aux=False):
        """
        H: (T, B, N)
        E: optional, (T, B, N, d_hidden)
        """
        # -------- 1. schedule residualization --------
        H_res = self.schedule_residual(H)  # (T, B, N, 1)
        # -------- 2. dynamic token-to-channel assignment --------
        Z, A = self.token_to_channel(H_res, E=E.float())  # Z: (T, B, K, d_model)

        # content state for modulation
        C = Z.mean(dim=2)  # (T, B, d_model)

        # -------- 3. cross-channel attention --------
        U = self.cross_channel_attn(Z, C=C)  # (T, B, K, d_model)

        # -------- 4. temporal attention --------
        R = self.temporal_attn(U)  # (T, B, K, d_model)

        # -------- 5. pooling --------
        feat = self.pooling(
            R=R,
            H=H_res,
            assignment=A
        )
        # # mean pooling over time and channels
        # mean_pool = R.mean(dim=(0, 2))  # (B, d_model)

        # # max pooling over time and channels
        # max_pool = R.amax(dim=(0, 2))   # (B, d_model)

        # min_pool = R.amin(dim=(0, 2))   # (B, d_model)

        # # last denoising step pooling over channels
        # last_pool = R[-1].mean(dim=1)   # (B, d_model)
        
        # feat = torch.cat([mean_pool, max_pool, last_pool], dim=-1)

        logits = self.classifier(feat)  # (B, num_classes)

        if return_aux:
            aux = {
                "H_res": H_res,      # (T, B, N)
                "assignment": A,     # (T, B, N, K)
                "Z": Z,              # (T, B, K, d_model)
                "U": U,              # (T, B, K, d_model)
                "R": R               # (T, B, K, d_model)
            }
            return logits, aux

        return logits
