# Methodology — PPE Compliance Detection

> **Production model = YOLOv8 detector + edge deploy on Jetson-class device + RTSP frame loop + alert webhook.**
> **Notebook demo = HOG + per-region colour-histogram features + sklearn LogisticRegression per PPE label** as a Dataiku-compatible (CPU-only, no PyTorch) stand-in.

---

## 1. Synthetic data generation

Each image $I \in \mathbb{R}^{96 \times 96 \times 3}$ contains:

1. A site-style background (greyscale gradient + soft scatter).
2. A worker silhouette (head circle + torso rectangle + leg rectangles + simple arm rectangles), filled with a randomised body colour.
3. PPE markers, each drawn iff the corresponding label is 1:
   - **helmet** — yellow ellipse covering the top half of the head circle.
   - **vest** — orange rectangle overlaid on the torso, with a brighter horizontal stripe.
   - **gloves** — cyan rectangles at the end of each arm.
4. Per-image lighting jitter (gain + bias) + small Gaussian noise.

Label sampling:
$$ y = (y_h, y_v, y_g) \in \{0, 1\}^3, \quad y_k \sim \text{Bernoulli}(\pi_k) $$
with $\pi_h = 0.65$, $\pi_v = 0.60$, $\pi_g = 0.45$ to mimic typical compliance rates pre-intervention.

Each image is also assigned a `location_id` from 6 codes (`SITE-A1`, `SITE-A2`, ...) so downstream alerting can be sliced by site.

## 2. Notebook model — HOG + colour + per-label LR

### Feature extraction
$$ \phi(I) = \text{concat}(\text{HOG}(I_{gray}), \text{ColourHist}(I_{R}), \text{ColourHist}(I_{G}), \text{ColourHist}(I_{B}), \text{ROI-colour}(I)) $$

- **HOG:** orientations=9, cells=8x8, blocks=2x2.
- **ColourHist:** 16-bin histogram per channel, normalised.
- **ROI-colour:** mean colour over fixed top/torso/arms windows — captures helmet/vest/gloves quickly.

### Per-label LR
$$ f_k(\phi) = \sigma(w_k^\top \phi + b_k), \quad \mathcal{L}_k = -\frac{1}{N}\sum_i \left[y_{ik} \log f_k(\phi_i) + (1 - y_{ik}) \log(1 - f_k(\phi_i))\right] + \lambda \|w_k\|_2^2 $$

Calibrated with `CalibratedClassifierCV(method="sigmoid")`.

## 3. Production model — YOLOv8 + edge deploy

### YOLOv8
Multi-class object detector. PPE classes = `{helmet, vest, gloves, no-helmet, no-vest, no-gloves, person}`. Per-frame compliance is derived by intersecting `person` boxes with PPE boxes.

Loss (per Ultralytics):
$$ \mathcal{L}_{YOLO} = \lambda_{box}\mathcal{L}_{box} + \lambda_{cls}\mathcal{L}_{cls} + \lambda_{obj}\mathcal{L}_{obj} $$

### Edge deploy
- Export to ONNX -> TensorRT engine on Jetson Orin Nano.
- Frame loop ingests RTSP stream at 10-15 FPS, batch-1 inference.
- A worker is non-compliant iff any of `{helmet, vest, gloves}` is missing in the latest stable detection (3-frame voting window).

### Alert webhook
Non-compliance triggers a POST to the safety-lead webhook:
```
{
  "location_id": "SITE-A1",
  "timestamp": "...",
  "missing": ["helmet"],
  "snapshot_b64": "..."
}
```

## 4. References
- Jocher et al., *Ultralytics YOLOv8*, 2023.
- NVIDIA *DeepStream + Jetson* deployment guide.
- Dalal & Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.
