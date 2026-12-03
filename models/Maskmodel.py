import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mlp import MLP
from utils.predictors.loss import GSATLoss, ConnectLoss, L2Loss
from utils.predictors.loss import Poly1CrossEntropyLoss

from models.encoders.positional_enc import PositionalEncodingTF


trans_decoder_default_args = {
    "nhead": 1, 
    "dim_feedforward": 32, 
}

MAX = 10000
class MaskGenerator(nn.Module):
    def __init__(self, 
            d_z, 
            max_len,
            d_pe = 16,
            trend_smoother = False,
            agg = 'max',
            pre_agg_mlp_d_z = 32,
            time_net_d_z = 64,
            trans_dec_args = trans_decoder_default_args,
            n_dec_layers = 2,
            tau = 1.0,
            use_ste = True
        ):
        super(MaskGenerator, self).__init__()

        self.d_z = d_z
        self.pre_agg_mlp_d_z = pre_agg_mlp_d_z
        self.time_net_d_z = time_net_d_z
        self.agg = agg
        self.max_len = max_len
        self.trend_smoother = trend_smoother
        self.tau = tau
        self.use_ste = use_ste

        self.d_inp = self.d_z - d_pe

        dec_layer = nn.TransformerDecoderLayer(d_model = d_z, **trans_dec_args) 
        self.mask_decoder = nn.TransformerDecoder(dec_layer, num_layers = n_dec_layers)
        
        self.pre_agg_net = nn.Sequential(
            nn.Linear(d_z, self.pre_agg_mlp_d_z),
            nn.PReLU(),
            nn.Linear(self.pre_agg_mlp_d_z, self.pre_agg_mlp_d_z),
            nn.PReLU(),
        )

        self.mlp = nn.Sequential(
                nn.Linear(d_z, d_z),
                nn.ReLU(),
                nn.LayerNorm(d_z),
                nn.Linear(d_z, 2),
            )


        self.time_prob_net = nn.Linear(d_z, 2)

        self.ln_in_tgt = nn.LayerNorm(d_z)
        self.ln_in_mem = nn.LayerNorm(d_z)
        self.ln_out = nn.LayerNorm(d_z)


        self.pos_encoder = PositionalEncodingTF(d_pe, max_len, MAX)

        self.init_weights()

    def init_weights(self):
        def iweights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

        self.time_prob_net.apply(iweights)
        self.pre_agg_net.apply(iweights)

    def reparameterize(self, total_mask):


        total_mask_prob = total_mask.softmax(dim=-1)

        total_mask_reparameterize = F.gumbel_softmax(torch.log(total_mask_prob + 1e-9), tau = self.tau, hard = self.use_ste)[...,1]

        return total_mask_reparameterize

    def forward(self, z_seq, src, times):
        x = torch.cat([src, self.pos_encoder(times)], dim = -1) # t bs n

        # x = x.transpose(1,0) ###########


        if torch.any(times < -1e5):
            tgt_mask = (times < -1e5).transpose(0,1)
        else:
            tgt_mask = None

    
        
        x =  self.ln_in_tgt(x)
        z_seq_dec = self.mask_decoder(tgt = x, memory = z_seq, tgt_key_padding_mask = tgt_mask)
        p_time = self.time_prob_net(z_seq_dec)

        # p_time = self.mlp(z_seq)


        total_mask_reparameterize = self.reparameterize(p_time.transpose(0,1))
        total_mask = p_time.transpose(0,1).softmax(dim=-1)[...,1].unsqueeze(-1)

        return total_mask, total_mask_reparameterize
        
    def gauss_sample(self, mean_logit, std, training=True):
        if training:
            att_bern = (mean_logit + std * torch.randn(mean_logit.shape, device=mean_logit.device)).sigmoid()
        else:
            att_bern = (mean_logit).sigmoid()
        return att_bern
    
# def kl_divergence_gaussian(mean1, logvar1, mean2, logvar2):  
#     kl_div = 0.5 * torch.mean((logvar2 - logvar1 - 1 + (logvar1.exp() + (mean1 - mean2).pow(2)) / logvar2.exp()))  
#     return kl_div 