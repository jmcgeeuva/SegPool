# Predictor and CLS maps vs Grad-CAM and dinov2 CLS-patch similarity

256 fixed STL-10 images (scripts/analysis/dump_predictor_maps.py), seed-0 encoders at epoch 499. Mean over images with 95% bootstrap CI. Top-25% IoU chance level ~0.143.

| reference      | map                           | spearman                | spearman | centre       | top-25% IoU             |
|:---------------|:------------------------------|:------------------------|:------------------------|:------------------------|
| Grad-CAM       | HPM predictor                 | +0.159 [+0.119, +0.201] | +0.159 [+0.122, +0.194] | +0.212 [+0.196, +0.227] |
| Grad-CAM       | SegPool predictor             | +0.274 [+0.229, +0.316] | +0.203 [+0.161, +0.244] | +0.242 [+0.222, +0.262] |
| Grad-CAM       | MAE CLS-cos (own encoder)     | -0.002 [-0.038, +0.035] | +0.031 [-0.001, +0.064] | +0.156 [+0.144, +0.168] |
| Grad-CAM       | HPM CLS-cos (own encoder)     | +0.008 [-0.032, +0.047] | +0.034 [-0.000, +0.065] | +0.158 [+0.147, +0.171] |
| Grad-CAM       | SegPool CLS-cos (own encoder) | -0.077 [-0.121, -0.032] | +0.014 [-0.024, +0.051] | +0.130 [+0.116, +0.142] |
| Grad-CAM       | MAE GAP-cos (own encoder)     | -0.121 [-0.160, -0.079] | -0.168 [-0.202, -0.131] | +0.105 [+0.093, +0.118] |
| Grad-CAM       | HPM GAP-cos (own encoder)     | -0.148 [-0.189, -0.107] | -0.191 [-0.226, -0.153] | +0.093 [+0.082, +0.105] |
| Grad-CAM       | SegPool GAP-cos (own encoder) | -0.114 [-0.154, -0.072] | -0.161 [-0.196, -0.123] | +0.106 [+0.095, +0.119] |
| Grad-CAM       | center prior                  | +0.493 [+0.461, +0.524] |                         | +0.329 [+0.309, +0.350] |
| Grad-CAM       | dinov2 CLS-cos                | +0.470 [+0.439, +0.501] | +0.373 [+0.338, +0.406] | +0.321 [+0.302, +0.339] |
| dinov2 CLS-cos | HPM predictor                 | +0.053 [+0.004, +0.100] | +0.047 [+0.005, +0.087] | +0.176 [+0.160, +0.192] |
| dinov2 CLS-cos | SegPool predictor             | +0.321 [+0.274, +0.367] | +0.279 [+0.233, +0.321] | +0.270 [+0.248, +0.290] |
| dinov2 CLS-cos | MAE CLS-cos (own encoder)     | +0.023 [-0.018, +0.062] | +0.048 [+0.009, +0.085] | +0.156 [+0.142, +0.169] |
| dinov2 CLS-cos | HPM CLS-cos (own encoder)     | +0.043 [+0.001, +0.083] | +0.043 [+0.005, +0.079] | +0.176 [+0.163, +0.191] |
| dinov2 CLS-cos | SegPool CLS-cos (own encoder) | -0.092 [-0.143, -0.045] | -0.051 [-0.098, -0.007] | +0.131 [+0.115, +0.148] |
| dinov2 CLS-cos | MAE GAP-cos (own encoder)     | -0.016 [-0.064, +0.035] | -0.031 [-0.077, +0.018] | +0.146 [+0.130, +0.164] |
| dinov2 CLS-cos | HPM GAP-cos (own encoder)     | -0.060 [-0.108, -0.007] | -0.072 [-0.118, -0.022] | +0.127 [+0.113, +0.142] |
| dinov2 CLS-cos | SegPool GAP-cos (own encoder) | -0.027 [-0.075, +0.024] | -0.040 [-0.086, +0.009] | +0.132 [+0.118, +0.145] |
| dinov2 CLS-cos | center prior                  | +0.310 [+0.276, +0.340] |                         | +0.257 [+0.241, +0.272] |

## Paired differences (same images)

| reference   | metric            | SegPool - HPM predictor   | SegPool - HPM encoder CLS-cos   |
|:------------|:------------------|:--------------------------|:--------------------------------|
| gradcam     | spearman          | +0.115 [+0.078, +0.154]   | -0.085 [-0.112, -0.058]         |
| gradcam     | top-25% IoU       | +0.030 [+0.014, +0.047]   | -0.029 [-0.040, -0.016]         |
| gradcam     | spearman | centre | +0.044 [+0.008, +0.079]   | -0.020 [-0.046, +0.005]         |
| dino_cls    | spearman          | +0.268 [+0.226, +0.313]   | -0.135 [-0.164, -0.105]         |
| dino_cls    | top-25% IoU       | +0.094 [+0.075, +0.114]   | -0.045 [-0.057, -0.034]         |
| dino_cls    | spearman | centre | +0.232 [+0.191, +0.273]   | -0.095 [-0.123, -0.065]         |
