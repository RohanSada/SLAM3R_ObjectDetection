import torch
import torch.nn as nn


class ThreeDETRHead(nn.Module):
    def __init__(self, net, num_classes, num_queries=10, num_decoder_layers=6,
                 dropout=0.1, aux_loss=True):
        super().__init__()
        embed_dim = net.dec_embed_dim
        self.num_queries = num_queries
        self.aux_loss = aux_loss

        # 1. Object Queries
        self.query_embed = nn.Embedding(num_queries, embed_dim)

        # Learnable Positional Encoding for the I2P Memory
        num_patches = (net.patch_embed.img_size[0] // net.patch_size) * \
                      (net.patch_embed.img_size[1] // net.patch_size)
        self.memory_pos_embed = nn.Parameter(
            torch.randn(1, num_patches, embed_dim) * 0.02
        )

        # 2. Transformer Decoder layers (stored individually for intermediate access)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=embed_dim, nhead=8, dim_feedforward=2048,
                dropout=dropout, batch_first=True, norm_first=True,
            )
            for _ in range(num_decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(embed_dim)

        # 3. Prediction MLPs — shared across all decoder layers
        # 6D AABB output: [cx, cy, cz, l, w, h]
        self.class_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes + 1)
        )
        self.bbox_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 6)
        )

    def _predict(self, hs):
        """Run prediction heads on decoder hidden states and return logits + boxes."""
        outputs_class = self.class_head(hs)
        outputs_coord = self.bbox_head(hs)
        outputs_coord = outputs_coord.clone()
        outputs_coord[..., 3:6] = outputs_coord[..., 3:6].exp()  # positive extents
        return outputs_class, outputs_coord

    def forward(self, decout, img_shape=None):
        memory = decout[-1]
        B = memory.shape[0]

        # Expand queries for the batch
        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)

        # Inject positional encodings into the memory
        memory_with_pos = memory + self.memory_pos_embed.repeat(B, 1, 1)

        # Run decoder layers one by one, collecting intermediate outputs
        hs = queries
        intermediates = []
        for layer in self.decoder_layers:
            hs = layer(tgt=hs, memory=memory_with_pos)
            if self.aux_loss:
                intermediates.append(self.decoder_norm(hs))

        hs = self.decoder_norm(hs)

        # Final-layer predictions
        outputs_class, outputs_coord = self._predict(hs)
        out = {'pred_logits': outputs_class, 'pred_boxes': outputs_coord}

        # Auxiliary predictions from intermediate decoder layers
        if self.aux_loss and len(intermediates) > 0:
            aux_outputs = []
            # Use all layers except the last (which == final output)
            for inter_hs in intermediates[:-1]:
                aux_class, aux_coord = self._predict(inter_hs)
                aux_outputs.append({
                    'pred_logits': aux_class,
                    'pred_boxes': aux_coord,
                })
            out['aux_outputs'] = aux_outputs

        return out
