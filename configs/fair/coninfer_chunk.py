"""Pre-declared OOM fallback for prereg/predict_coninfer_b50_loveda_trainsplit.md, Part A.

Loaded by coninfer_cache.py --extra-module, ONLY if the batch-50 run runs out of CUDA memory. It changes the
encoder's chunk size in ConInferSegmentation.dense_forward (hardcoded 50 there, commented "Adjust according to your
video memory size") to CONINFER_CHUNK (default 8). The encoders see each image independently, so the features, and
the GMM fitted afterwards over all images of the batch, are unchanged. Body otherwise copied verbatim.
"""
import os

import torch
import ConInfer_segmentor as _cs   # already imported by coninfer_cache.py (same module object)

CHUNK = int(os.environ.get('CONINFER_CHUNK', '8'))


def dense_forward(self, inputs_batch, is_clip):
    chunk_size = CHUNK
    chunk_feature = []
    chunk_resluts = []
    for i in range(0, inputs_batch.shape[0], chunk_size):
        chunk = inputs_batch[i:i+chunk_size]
        if is_clip:
            dense_feats = self.net.encode_image(chunk, self.model_type, ignore_residual=self.ignore_residual, output_cls_token=self.output_cls_token, attn_lambda=self.attn_lambda)
            dense_feats /= dense_feats.norm(dim=-1, keepdim=True)
            dense_logit = dense_feats @ self.query_features.T
            chunk_feature.append(dense_feats)
            chunk_resluts.append(dense_logit)
        else:
            feature_dict = self.dinov3.forward_features(chunk)
            dense_feats = feature_dict['x_norm_patchtokens']
            dense_feats /= dense_feats.norm(dim=-1, keepdim=True)
            chunk_resluts.append(dense_feats)
    chunk_resluts = torch.cat(chunk_resluts, dim=0)
    if is_clip:
        chunk_feature = torch.cat(chunk_feature, dim=0)
        return chunk_resluts, chunk_feature

    return chunk_resluts


_cs.ConInferSegmentation.dense_forward = dense_forward
print(f'  coninfer_chunk: dense_forward chunk size {CHUNK} (GMM still fitted over the whole batch)')
