# Supplementary material

**Auditing file-property bias in AI-generated and manipulated image detection benchmarks**

## Table S1. Detector AUROC (95% CI) on original files and under each condition, with the paired decrease

| Subset | Detector score | Condition | Original | Condition | Decrease |
| --- | --- | --- | --- | --- | --- |
| SID-synthetic | NPR | Matched (q90) | 0.985 (0.979–0.991) | 0.410 (0.374–0.443) | 0.576 (0.542–0.611) |
| SID-synthetic | NPR | Format only | 0.985 (0.979–0.991) | 0.649 (0.618–0.679) | 0.336 (0.308–0.367) |
| SID-synthetic | NPR | Resize only (crop and resize) | 0.985 (0.979–0.991) | 0.989 (0.984–0.993) | -0.003 (-0.006–-0.001) |
| SID-synthetic | UnivFD | Matched (q90) | 0.482 (0.450–0.513) | 0.411 (0.379–0.441) | 0.071 (0.044–0.099) |
| SID-synthetic | UnivFD | Format only | 0.482 (0.450–0.513) | 0.468 (0.435–0.499) | 0.014 (0.000–0.027) |
| SID-synthetic | UnivFD | Resize only (crop and resize) | 0.482 (0.450–0.513) | 0.440 (0.407–0.468) | 0.042 (0.015–0.071) |
| SID-synthetic | ForgeLens GenImage (native crop) | Matched (q90) | 0.963 (0.954–0.973) | 0.726 (0.698–0.751) | 0.238 (0.211–0.267) |
| SID-synthetic | ForgeLens GenImage (native crop) | Format only | 0.963 (0.954–0.973) | 0.727 (0.700–0.752) | 0.237 (0.212–0.265) |
| SID-synthetic | ForgeLens GenImage (native crop) | Resize only (crop and resize) | 0.963 (0.954–0.973) | 0.865 (0.844–0.885) | 0.099 (0.082–0.116) |
| SID-synthetic | ForgeLens GenImage (global view) | Matched (q90) | 0.765 (0.736–0.791) | 0.728 (0.698–0.756) | 0.037 (0.010–0.063) |
| SID-synthetic | ForgeLens GenImage (global view) | Format only | 0.765 (0.736–0.791) | 0.611 (0.578–0.642) | 0.154 (0.137–0.170) |
| SID-synthetic | ForgeLens GenImage (global view) | Resize only (crop and resize) | 0.765 (0.736–0.791) | 0.755 (0.724–0.783) | 0.010 (-0.010–0.031) |
| SID-synthetic | ForgeLens ProGAN1600 (native crop) | Matched (q90) | 0.865 (0.843–0.885) | 0.493 (0.459–0.526) | 0.372 (0.340–0.409) |
| SID-synthetic | ForgeLens ProGAN1600 (native crop) | Format only | 0.865 (0.843–0.885) | 0.469 (0.437–0.500) | 0.397 (0.369–0.427) |
| SID-synthetic | ForgeLens ProGAN1600 (native crop) | Resize only (crop and resize) | 0.865 (0.843–0.885) | 0.667 (0.637–0.695) | 0.198 (0.172–0.223) |
| SID-synthetic | ForgeLens ProGAN1600 (global view) | Matched (q90) | 0.415 (0.383–0.445) | 0.633 (0.603–0.664) | -0.218 (-0.242–-0.194) |
| SID-synthetic | ForgeLens ProGAN1600 (global view) | Format only | 0.415 (0.383–0.445) | 0.300 (0.272–0.332) | 0.114 (0.102–0.127) |
| SID-synthetic | ForgeLens ProGAN1600 (global view) | Resize only (crop and resize) | 0.415 (0.383–0.445) | 0.714 (0.686–0.742) | -0.300 (-0.322–-0.278) |
| SID-synthetic | B-Free | Matched (q90) | 0.951 (0.940–0.961) | 0.547 (0.516–0.581) | 0.404 (0.374–0.433) |
| SID-synthetic | B-Free | Format only | 0.951 (0.940–0.961) | 0.931 (0.917–0.944) | 0.020 (0.015–0.025) |
| SID-synthetic | B-Free | Resize only (crop and resize) | 0.951 (0.940–0.961) | 0.599 (0.570–0.630) | 0.353 (0.324–0.380) |
| SID-synthetic | B-Free | Matched (q75) | 0.951 (0.940–0.961) | 0.561 (0.529–0.594) | 0.391 (0.361–0.421) |
| SID-synthetic | B-Free | Matched (q95) | 0.951 (0.940–0.961) | 0.566 (0.534–0.599) | 0.386 (0.355–0.415) |
| SID-tampered | NPR | Matched (q90) | 0.223 (0.197–0.251) | 0.415 (0.383–0.447) | -0.192 (-0.227–-0.157) |
| SID-tampered | NPR | Format only | 0.223 (0.197–0.251) | 0.375 (0.343–0.408) | -0.152 (-0.175–-0.130) |
| SID-tampered | NPR | Resize only (crop and resize) | 0.223 (0.197–0.251) | 0.224 (0.197–0.251) | -0.001 (-0.008–0.006) |
| SID-tampered | UnivFD | Matched (q90) | 0.769 (0.744–0.795) | 0.654 (0.623–0.685) | 0.115 (0.091–0.140) |
| SID-tampered | UnivFD | Format only | 0.769 (0.744–0.795) | 0.766 (0.740–0.792) | 0.003 (-0.005–0.011) |
| SID-tampered | UnivFD | Resize only (crop and resize) | 0.769 (0.744–0.795) | 0.690 (0.661–0.721) | 0.078 (0.055–0.102) |
| SID-tampered | ForgeLens GenImage (native crop) | Matched (q90) | 0.525 (0.490–0.559) | 0.458 (0.425–0.490) | 0.067 (0.032–0.101) |
| SID-tampered | ForgeLens GenImage (native crop) | Format only | 0.525 (0.490–0.559) | 0.687 (0.658–0.716) | -0.161 (-0.190–-0.136) |
| SID-tampered | ForgeLens GenImage (native crop) | Resize only (crop and resize) | 0.525 (0.490–0.559) | 0.320 (0.287–0.349) | 0.206 (0.180–0.233) |
| SID-tampered | ForgeLens GenImage (global view) | Matched (q90) | 0.215 (0.189–0.243) | 0.442 (0.409–0.473) | -0.227 (-0.252–-0.201) |
| SID-tampered | ForgeLens GenImage (global view) | Format only | 0.215 (0.189–0.243) | 0.286 (0.259–0.317) | -0.071 (-0.082–-0.059) |
| SID-tampered | ForgeLens GenImage (global view) | Resize only (crop and resize) | 0.215 (0.189–0.243) | 0.309 (0.279–0.337) | -0.094 (-0.109–-0.079) |
| SID-tampered | ForgeLens ProGAN1600 (native crop) | Matched (q90) | 0.632 (0.597–0.661) | 0.509 (0.475–0.543) | 0.122 (0.090–0.155) |
| SID-tampered | ForgeLens ProGAN1600 (native crop) | Format only | 0.632 (0.597–0.661) | 0.714 (0.683–0.740) | -0.083 (-0.100–-0.067) |
| SID-tampered | ForgeLens ProGAN1600 (native crop) | Resize only (crop and resize) | 0.632 (0.597–0.661) | 0.559 (0.527–0.592) | 0.073 (0.043–0.101) |
| SID-tampered | ForgeLens ProGAN1600 (global view) | Matched (q90) | 0.416 (0.379–0.451) | 0.612 (0.580–0.644) | -0.197 (-0.218–-0.175) |
| SID-tampered | ForgeLens ProGAN1600 (global view) | Format only | 0.416 (0.379–0.451) | 0.420 (0.384–0.455) | -0.004 (-0.012–0.003) |
| SID-tampered | ForgeLens ProGAN1600 (global view) | Resize only (crop and resize) | 0.416 (0.379–0.451) | 0.593 (0.558–0.626) | -0.177 (-0.195–-0.161) |
| SID-tampered | B-Free | Matched (q90) | 0.933 (0.918–0.946) | 0.790 (0.763–0.815) | 0.143 (0.123–0.166) |
| SID-tampered | B-Free | Format only | 0.933 (0.918–0.946) | 0.921 (0.905–0.936) | 0.012 (0.009–0.015) |
| SID-tampered | B-Free | Resize only (crop and resize) | 0.933 (0.918–0.946) | 0.818 (0.794–0.841) | 0.114 (0.097–0.134) |
| SID-tampered | B-Free | Matched (q75) | 0.933 (0.918–0.946) | 0.765 (0.737–0.790) | 0.167 (0.146–0.191) |
| SID-tampered | B-Free | Matched (q95) | 0.933 (0.918–0.946) | 0.802 (0.777–0.825) | 0.131 (0.111–0.152) |
| TGIF SDXL-fr | NPR | Matched (q90) | 0.600 (0.557–0.648) | 0.615 (0.558–0.668) | -0.015 (-0.077–0.048) |
| TGIF SDXL-fr | NPR | Format only | 0.600 (0.557–0.648) | 0.494 (0.446–0.538) | 0.106 (0.061–0.156) |
| TGIF SDXL-fr | NPR | Resize only (crop and resize) | 0.600 (0.557–0.648) | 0.589 (0.545–0.642) | 0.011 (-0.011–0.034) |
| TGIF SDXL-fr | UnivFD | Matched (q90) | 0.747 (0.699–0.796) | 0.749 (0.705–0.794) | -0.002 (-0.037–0.033) |
| TGIF SDXL-fr | UnivFD | Format only | 0.747 (0.699–0.796) | 0.752 (0.704–0.800) | -0.005 (-0.025–0.015) |
| TGIF SDXL-fr | UnivFD | Resize only (crop and resize) | 0.747 (0.699–0.796) | 0.741 (0.694–0.790) | 0.007 (-0.025–0.039) |
| TGIF SDXL-fr | ForgeLens GenImage (native crop) | Matched (q90) | 0.992 (0.985–0.998) | 0.778 (0.740–0.819) | 0.215 (0.175–0.251) |
| TGIF SDXL-fr | ForgeLens GenImage (native crop) | Format only | 0.992 (0.985–0.998) | 0.808 (0.773–0.843) | 0.184 (0.150–0.218) |
| TGIF SDXL-fr | ForgeLens GenImage (native crop) | Resize only (crop and resize) | 0.992 (0.985–0.998) | 0.990 (0.983–0.996) | 0.002 (-0.002–0.008) |
| TGIF SDXL-fr | ForgeLens GenImage (global view) | Matched (q90) | 0.759 (0.719–0.800) | 0.803 (0.762–0.843) | -0.043 (-0.092–0.002) |
| TGIF SDXL-fr | ForgeLens GenImage (global view) | Format only | 0.759 (0.719–0.800) | 0.698 (0.655–0.744) | 0.061 (0.042–0.081) |
| TGIF SDXL-fr | ForgeLens GenImage (global view) | Resize only (crop and resize) | 0.759 (0.719–0.800) | 0.861 (0.830–0.893) | -0.101 (-0.135–-0.069) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (native crop) | Matched (q90) | 0.788 (0.720–0.847) | 0.754 (0.700–0.804) | 0.033 (-0.019–0.085) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (native crop) | Format only | 0.788 (0.720–0.847) | 0.793 (0.743–0.841) | -0.005 (-0.046–0.037) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (native crop) | Resize only (crop and resize) | 0.788 (0.720–0.847) | 0.697 (0.634–0.762) | 0.090 (0.049–0.136) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (global view) | Matched (q90) | 0.897 (0.858–0.932) | 0.940 (0.912–0.965) | -0.043 (-0.076–-0.016) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (global view) | Format only | 0.897 (0.858–0.932) | 0.879 (0.836–0.917) | 0.017 (0.006–0.031) |
| TGIF SDXL-fr | ForgeLens ProGAN1600 (global view) | Resize only (crop and resize) | 0.897 (0.858–0.932) | 0.919 (0.883–0.951) | -0.023 (-0.058–0.011) |
| TGIF SDXL-fr | B-Free | Matched (q90) | 0.999 (0.999–1.000) | 0.975 (0.961–0.986) | 0.025 (0.014–0.037) |
| TGIF SDXL-fr | B-Free | Format only | 0.999 (0.999–1.000) | 0.999 (0.998–1.000) | 0.000 (0.000–0.001) |
| TGIF SDXL-fr | B-Free | Resize only (crop and resize) | 0.999 (0.999–1.000) | 0.985 (0.975–0.993) | 0.014 (0.007–0.024) |
| TGIF SDXL-fr | B-Free | Matched (q75) | 0.999 (0.999–1.000) | 0.949 (0.924–0.970) | 0.051 (0.030–0.076) |
| TGIF SDXL-fr | B-Free | Matched (q95) | 0.999 (0.999–1.000) | 0.980 (0.968–0.989) | 0.019 (0.010–0.031) |
| TGIF SD2-sp | NPR | Matched (q90) | 0.458 (0.413–0.503) | 0.431 (0.386–0.476) | 0.027 (-0.019–0.070) |
| TGIF SD2-sp | NPR | Format only | 0.458 (0.413–0.503) | 0.466 (0.420–0.511) | -0.007 (-0.032–0.015) |
| TGIF SD2-sp | NPR | Resize only (crop and resize) | 0.458 (0.413–0.503) | 0.453 (0.410–0.497) | 0.006 (-0.014–0.027) |
| TGIF SD2-sp | UnivFD | Matched (q90) | 0.541 (0.491–0.593) | 0.525 (0.477–0.575) | 0.016 (-0.017–0.050) |
| TGIF SD2-sp | UnivFD | Format only | 0.541 (0.491–0.593) | 0.523 (0.475–0.571) | 0.018 (0.000–0.035) |
| TGIF SD2-sp | UnivFD | Resize only (crop and resize) | 0.541 (0.491–0.593) | 0.548 (0.495–0.599) | -0.007 (-0.041–0.027) |
| TGIF SD2-sp | ForgeLens GenImage (native crop) | Matched (q90) | 0.637 (0.590–0.683) | 0.593 (0.549–0.634) | 0.044 (-0.002–0.094) |
| TGIF SD2-sp | ForgeLens GenImage (native crop) | Format only | 0.637 (0.590–0.683) | 0.571 (0.527–0.610) | 0.066 (0.023–0.107) |
| TGIF SD2-sp | ForgeLens GenImage (native crop) | Resize only (crop and resize) | 0.637 (0.590–0.683) | 0.622 (0.578–0.665) | 0.014 (-0.018–0.049) |
| TGIF SD2-sp | ForgeLens GenImage (global view) | Matched (q90) | 0.554 (0.513–0.598) | 0.556 (0.510–0.597) | -0.002 (-0.047–0.046) |
| TGIF SD2-sp | ForgeLens GenImage (global view) | Format only | 0.554 (0.513–0.598) | 0.567 (0.527–0.611) | -0.013 (-0.029–0.003) |
| TGIF SD2-sp | ForgeLens GenImage (global view) | Resize only (crop and resize) | 0.554 (0.513–0.598) | 0.530 (0.488–0.571) | 0.023 (-0.014–0.061) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (native crop) | Matched (q90) | 0.626 (0.570–0.679) | 0.600 (0.551–0.644) | 0.026 (-0.013–0.065) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (native crop) | Format only | 0.626 (0.570–0.679) | 0.589 (0.541–0.636) | 0.037 (0.014–0.060) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (native crop) | Resize only (crop and resize) | 0.626 (0.570–0.679) | 0.615 (0.564–0.664) | 0.011 (-0.019–0.041) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (global view) | Matched (q90) | 0.551 (0.505–0.599) | 0.586 (0.539–0.633) | -0.035 (-0.072–-0.002) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (global view) | Format only | 0.551 (0.505–0.599) | 0.554 (0.509–0.602) | -0.002 (-0.014–0.009) |
| TGIF SD2-sp | ForgeLens ProGAN1600 (global view) | Resize only (crop and resize) | 0.551 (0.505–0.599) | 0.563 (0.512–0.613) | -0.012 (-0.041–0.018) |
| TGIF SD2-sp | B-Free | Matched (q90) | 0.901 (0.869–0.931) | 0.794 (0.738–0.845) | 0.107 (0.070–0.144) |
| TGIF SD2-sp | B-Free | Format only | 0.901 (0.869–0.931) | 0.914 (0.885–0.942) | -0.014 (-0.022–-0.005) |
| TGIF SD2-sp | B-Free | Resize only (crop and resize) | 0.901 (0.869–0.931) | 0.801 (0.745–0.853) | 0.099 (0.064–0.136) |
| TGIF SD2-sp | B-Free | Matched (q75) | 0.901 (0.869–0.931) | 0.771 (0.718–0.822) | 0.130 (0.091–0.168) |
| TGIF SD2-sp | B-Free | Matched (q95) | 0.901 (0.869–0.931) | 0.794 (0.740–0.846) | 0.107 (0.070–0.144) |

Note: decrease is original minus condition AUROC (paired group bootstrap over COCO or image identifiers, 1,000 resamples). Quality 75 and 95 results for detectors other than B-Free are reported in Table S5.

## Table S2. FraudBench T1 (fabricated vs. genuine damage): pooled and macro-average AUROC (95% CI) over held-out generators and per-generator range

| Score or head, condition | Pooled | Macro-average | Per-generator range |
| --- | --- | --- | --- |
| File-property classifier, original | 0.995 (0.986–1.000) | 0.995 (0.986–1.000) | 0.992–0.997 |
| File size only, original | 0.928 (0.913–0.941) | 0.928 (0.913–0.941) | 0.709–1.000 |
| Zero-shot GenImage, original | 0.903 (0.886–0.919) | 0.903 (0.886–0.919) | 0.813–0.965 |
| Zero-shot ProGAN1600, original | 0.646 (0.625–0.667) | 0.646 (0.625–0.667) | 0.295–0.959 |
| H1 GenImage, original | 0.717 (0.687–0.746) | 0.726 (0.696–0.754) | 0.566–0.946 |
| H1 ProGAN1600, original | 0.578 (0.547–0.610) | 0.593 (0.562–0.627) | 0.466–0.720 |
| H2 GenImage, original | 0.929 (0.912–0.943) | 0.933 (0.916–0.947) | 0.856–0.964 |
| H2 ProGAN1600, original | 0.641 (0.620–0.662) | 0.670 (0.647–0.691) | 0.300–0.971 |
| H3 both, original | 0.922 (0.904–0.937) | 0.927 (0.909–0.942) | 0.842–0.961 |
| TruFor zero-shot, original (≤4.2 MP) | 0.307 (0.277–0.337) | 0.308 (0.277–0.338) | 0.202–0.431 |
| Zero-shot GenImage, normalized | 0.550 (0.520–0.582) | 0.550 (0.520–0.582) | 0.497–0.623 |
| Zero-shot ProGAN1600, normalized | 0.621 (0.592–0.650) | 0.621 (0.592–0.650) | 0.455–0.839 |
| H1 GenImage, normalized | 0.630 (0.596–0.663) | 0.639 (0.606–0.673) | 0.538–0.809 |
| H1 ProGAN1600, normalized | 0.561 (0.530–0.593) | 0.573 (0.542–0.605) | 0.459–0.672 |
| H2 GenImage, normalized | 0.637 (0.606–0.669) | 0.645 (0.613–0.677) | 0.558–0.788 |
| H2 ProGAN1600, normalized | 0.622 (0.591–0.653) | 0.639 (0.608–0.670) | 0.505–0.855 |
| H3 both, normalized | 0.662 (0.630–0.693) | 0.670 (0.638–0.701) | 0.561–0.833 |
| TruFor zero-shot, normalized | 0.393 (0.362–0.423) | 0.393 (0.362–0.423) | 0.312–0.509 |
| TruFor head, normalized | 0.599 (0.571–0.626) | 0.600 (0.572–0.627) | 0.539–0.641 |
| Zero-shot GenImage, history-matched | 0.544 (0.512–0.576) | 0.544 (0.512–0.576) | 0.473–0.613 |
| Zero-shot ProGAN1600, history-matched | 0.418 (0.386–0.448) | 0.418 (0.386–0.448) | 0.261–0.557 |
| H1 GenImage, history-matched | 0.530 (0.498–0.564) | 0.544 (0.511–0.579) | 0.451–0.662 |
| H1 ProGAN1600, history-matched | 0.477 (0.449–0.505) | 0.482 (0.452–0.513) | 0.438–0.528 |
| H2 GenImage, history-matched | 0.548 (0.517–0.578) | 0.556 (0.526–0.586) | 0.485–0.652 |
| H2 ProGAN1600, history-matched | 0.532 (0.503–0.564) | 0.547 (0.518–0.580) | 0.410–0.665 |
| H3 both, history-matched | 0.548 (0.520–0.578) | 0.557 (0.529–0.587) | 0.439–0.711 |
| H2 GenImage, transmission subset, original | 0.924 (0.905–0.941) | 0.928 (0.911–0.945) | 0.836–0.965 |
| H2 GenImage, transmission subset, 1,600 px JPEG q85 | 0.583 (0.541–0.621) | 0.583 (0.543–0.623) | 0.438–0.680 |
| H3 both, transmission subset, original | 0.917 (0.897–0.936) | 0.922 (0.904–0.940) | 0.821–0.963 |
| H3 both, transmission subset, 1,600 px JPEG q85 | 0.561 (0.520–0.602) | 0.563 (0.521–0.603) | 0.432–0.647 |

Note: intervals from 1,000 bootstrap resamples of source groups drawn jointly across held-out runs (seed 2026), conditional on the fitted models. Macro-average is the mean of the six per-generator AUROCs.

## Table S3. FraudBench T2 (fabricated vs. own undamaged source): pooled and macro-average AUROC (95% CI) over held-out generators and per-generator range

| Score or head, condition | Pooled | Macro-average | Per-generator range |
| --- | --- | --- | --- |
| File-property classifier, original | 0.998 (0.996–1.000) | 0.998 (0.996–1.000) | 0.994–1.000 |
| File size only, original | 0.915 (0.896–0.932) | 0.915 (0.896–0.932) | 0.702–1.000 |
| Zero-shot GenImage, original | 0.920 (0.910–0.929) | 0.920 (0.910–0.929) | 0.831–0.979 |
| Zero-shot ProGAN1600, original | 0.675 (0.664–0.687) | 0.675 (0.664–0.687) | 0.331–0.958 |
| H1 GenImage, original | 0.731 (0.717–0.746) | 0.740 (0.725–0.755) | 0.581–0.954 |
| H1 ProGAN1600, original | 0.632 (0.620–0.646) | 0.654 (0.642–0.668) | 0.532–0.768 |
| H2 GenImage, original | 0.962 (0.953–0.970) | 0.966 (0.958–0.974) | 0.914–0.986 |
| H2 ProGAN1600, original | 0.687 (0.676–0.699) | 0.724 (0.711–0.736) | 0.369–0.975 |
| H3 both, original | 0.955 (0.946–0.964) | 0.960 (0.951–0.968) | 0.894–0.984 |
| TruFor zero-shot, original (≤4.2 MP) | 0.321 (0.298–0.345) | 0.322 (0.299–0.346) | 0.214–0.453 |
| Zero-shot GenImage, normalized | 0.529 (0.516–0.543) | 0.529 (0.516–0.543) | 0.474–0.604 |
| Zero-shot ProGAN1600, normalized | 0.701 (0.686–0.715) | 0.701 (0.686–0.715) | 0.549–0.881 |
| H1 GenImage, normalized | 0.640 (0.626–0.655) | 0.650 (0.636–0.665) | 0.549–0.818 |
| H1 ProGAN1600, normalized | 0.623 (0.612–0.635) | 0.642 (0.630–0.655) | 0.536–0.732 |
| H2 GenImage, normalized | 0.657 (0.643–0.672) | 0.666 (0.651–0.680) | 0.578–0.816 |
| H2 ProGAN1600, normalized | 0.713 (0.697–0.729) | 0.735 (0.718–0.751) | 0.623–0.901 |
| H3 both, normalized | 0.724 (0.708–0.741) | 0.734 (0.718–0.751) | 0.631–0.875 |
| TruFor zero-shot, normalized | 0.445 (0.434–0.455) | 0.445 (0.434–0.455) | 0.360–0.564 |
| TruFor head, normalized | 0.548 (0.536–0.559) | 0.550 (0.537–0.561) | 0.484–0.597 |
| Zero-shot GenImage, history-matched | 0.521 (0.507–0.535) | 0.521 (0.507–0.535) | 0.447–0.593 |
| Zero-shot ProGAN1600, history-matched | 0.512 (0.495–0.528) | 0.512 (0.495–0.528) | 0.347–0.648 |
| H1 GenImage, history-matched | 0.543 (0.530–0.557) | 0.558 (0.544–0.572) | 0.464–0.678 |
| H1 ProGAN1600, history-matched | 0.431 (0.420–0.441) | 0.443 (0.432–0.454) | 0.377–0.512 |
| H2 GenImage, history-matched | 0.519 (0.507–0.530) | 0.527 (0.514–0.538) | 0.453–0.626 |
| H2 ProGAN1600, history-matched | 0.445 (0.425–0.464) | 0.464 (0.445–0.483) | 0.315–0.638 |
| H3 both, history-matched | 0.483 (0.470–0.495) | 0.493 (0.480–0.505) | 0.374–0.682 |

Note: intervals from 1,000 bootstrap resamples of source groups drawn jointly across held-out runs (seed 2026), conditional on the fitted models. Macro-average is the mean of the six per-generator AUROCs.

## Table S4. FraudBench T1 AUROC per held-out generator

| Score or head, condition | gpt-image-2 | grok-imagine-image | nano-banana-2 | qwen-image-2.0-pro | qwen-image-edit-max | wan2.7-image-pro |
| --- | --- | --- | --- | --- | --- | --- |
| File-property classifier, original | 0.996 | 0.994 | 0.996 | 0.997 | 0.997 | 0.992 |
| File size only, original | 0.995 | 0.709 | 0.932 | 0.967 | 0.965 | 1.000 |
| Zero-shot GenImage, original | 0.893 | 0.813 | 0.911 | 0.931 | 0.965 | 0.903 |
| Zero-shot ProGAN1600, original | 0.740 | 0.658 | 0.352 | 0.868 | 0.959 | 0.295 |
| H1 GenImage, original | 0.692 | 0.566 | 0.708 | 0.716 | 0.726 | 0.946 |
| H1 ProGAN1600, original | 0.519 | 0.629 | 0.466 | 0.660 | 0.720 | 0.567 |
| H2 GenImage, original | 0.936 | 0.856 | 0.950 | 0.958 | 0.964 | 0.936 |
| H2 ProGAN1600, original | 0.683 | 0.731 | 0.427 | 0.907 | 0.971 | 0.300 |
| H3 both, original | 0.936 | 0.842 | 0.944 | 0.955 | 0.961 | 0.925 |
| TruFor zero-shot, original (≤4.2 MP) | 0.209 | 0.222 | 0.202 | 0.431 | 0.358 | 0.428 |
| Zero-shot GenImage, normalized | 0.497 | 0.623 | 0.544 | 0.531 | 0.599 | 0.510 |
| Zero-shot ProGAN1600, normalized | 0.697 | 0.591 | 0.455 | 0.686 | 0.839 | 0.461 |
| H1 GenImage, normalized | 0.538 | 0.589 | 0.573 | 0.641 | 0.687 | 0.809 |
| H1 ProGAN1600, normalized | 0.557 | 0.619 | 0.459 | 0.621 | 0.672 | 0.509 |
| H2 GenImage, normalized | 0.558 | 0.586 | 0.565 | 0.671 | 0.701 | 0.788 |
| H2 ProGAN1600, normalized | 0.578 | 0.659 | 0.512 | 0.728 | 0.855 | 0.505 |
| H3 both, normalized | 0.581 | 0.633 | 0.561 | 0.739 | 0.833 | 0.675 |
| TruFor zero-shot, normalized | 0.385 | 0.424 | 0.343 | 0.509 | 0.386 | 0.312 |
| TruFor head, normalized | 0.616 | 0.566 | 0.632 | 0.539 | 0.609 | 0.641 |
| Zero-shot GenImage, history-matched | 0.473 | 0.613 | 0.561 | 0.525 | 0.547 | 0.546 |
| Zero-shot ProGAN1600, history-matched | 0.539 | 0.369 | 0.300 | 0.484 | 0.557 | 0.261 |
| H1 GenImage, history-matched | 0.451 | 0.503 | 0.516 | 0.540 | 0.591 | 0.662 |
| H1 ProGAN1600, history-matched | 0.528 | 0.466 | 0.484 | 0.456 | 0.438 | 0.520 |
| H2 GenImage, history-matched | 0.485 | 0.485 | 0.545 | 0.545 | 0.625 | 0.652 |
| H2 ProGAN1600, history-matched | 0.410 | 0.621 | 0.647 | 0.507 | 0.431 | 0.665 |
| H3 both, history-matched | 0.439 | 0.543 | 0.609 | 0.544 | 0.495 | 0.711 |

## Table S5. AUROC decrease from original at JPEG quality 90, 75 and 95 (matched condition; lower 95% bound in brackets)

| Subset | Detector | q90 | q75 | q95 |
| --- | --- | --- | --- | --- |
| SID-synthetic | NPR | 0.576 | 0.502 [0.469] | 0.558 [0.525] |
| SID-synthetic | ForgeLens GenImage | 0.238 | 0.325 [0.295] | 0.252 [0.223] |
| SID-synthetic | ForgeLens ProGAN1600 | 0.372 | 0.449 [0.414] | 0.385 [0.352] |
| SID-tampered | UnivFD | 0.115 | 0.124 [0.100] | 0.115 [0.091] |
| SID-tampered | ForgeLens ProGAN1600 | 0.122 | 0.115 [0.083] | 0.135 [0.102] |
| TGIF SDXL-fr | ForgeLens GenImage | 0.215 | 0.263 [0.223] | 0.131 [0.097] |

Note: ForgeLens scores are native-crop logits. B-Free values at q75 and q95 are in Table S1. For NPR on TGIF SDXL-fr, the decrease was 0.247 [0.190] at q75, −0.015 at q90 and −0.027 at q95; on the control subset, all decreases were at most 0.053.

## Table S6. Decision-rule classification of cases with a matched decrease of at least 0.1

| Subset | Detector | Classification |
| --- | --- | --- |
| SID-synthetic | NPR | Format-sensitive |
| SID-synthetic | ForgeLens GenImage (native crop) | Format-sensitive |
| SID-synthetic | ForgeLens ProGAN1600 (native crop) | Both |
| SID-synthetic | B-Free | Resize-sensitive |
| TGIF SDXL-fr | ForgeLens GenImage (native crop) | Format-sensitive |
| SID-tampered | UnivFD | Neither |
| SID-tampered | ForgeLens ProGAN1600 (native crop) | Neither |
| SID-tampered | B-Free | Resize-sensitive |

## Table S7. Sensitivity of the transfer criterion to the AUROC threshold

| Head | Subsets meeting 0.60 | Subsets meeting 0.65 | Subsets meeting 0.70 (predefined) | Criterion met at 0.60 / 0.65 / 0.70 |
| --- | --- | --- | --- | --- |
| H1 GenImage | SID-synthetic, TGIF SDXL-fr | TGIF SDXL-fr | TGIF SDXL-fr | Yes / No / No |
| H1 ProGAN1600 | SID-synthetic | SID-synthetic | None | No / No / No |
| H2 GenImage | SID-synthetic | SID-synthetic | None | No / No / No |
| H2 ProGAN1600 | SID-synthetic | None | None | No / No / No |
| H3 both | SID-synthetic | SID-synthetic | SID-synthetic | No / No / No |

Note: a subset is met when AUROC is at least the threshold and the lower 95% bound exceeds 0.5; the criterion requires two of the three subsets with file-property separation. AUROC values are in Table 8 of the main text.

## Table S8. File-property features by benchmark

| Benchmark and condition | Container properties | Dimensions | Pixel-derived properties |
| --- | --- | --- | --- |
| FraudBench, original | Log file size; JPEG quality; PNG indicator; EXIF presence | Log pixel count; aspect ratio | None |
| TGIF, original (all PNG) | Log file size; bytes per pixel; PNG text chunk | Width; height; aspect ratio | Blockiness; log Laplacian variance |
| SID-Set, original | Log file size; bytes per pixel; PNG text chunk; JPEG and PNG indicators; JPEG quality; EXIF presence | Width; height; aspect ratio | Blockiness; log Laplacian variance |
| TGIF and SID-Set, matched | File size; bytes per pixel; PNG indicator; JPEG quality; PNG text chunk | Width; height; aspect ratio | Blockiness; Laplacian variance |

Note: on matched files, properties made constant by matching (format, JPEG quality, dimensions, text chunk) were dropped before fitting.

## Table S9. Software and checkpoint provenance

| Component | Version, commit or hash |
| --- | --- |
| FraudBench | Hugging Face revision 27d94c1a4c4b087845f8a8e916473cdd6a5c6011 |
| ForgeLens code | GitHub Yingjian-Chen/ForgeLens, commit 9660c91d0c40dcdf3bef5155bd1c38ec866db13e |
| ForgeLens GenImage checkpoint | SHA-256 05a8b0ac9a36f4ebf4ce7b0031471326463acff3955be462251f2fe13808ce8f |
| ForgeLens ProGAN1600 checkpoint | SHA-256 968ee215ef4109eaa395a45612fe0273196c92f3d072d6b47b378e90ddd1766d |
| TruFor code and weights | GitHub grip-unina/TruFor, commit ae54475df6f41a491d7615100feb19263dec13f7 |
| UnivFD linear head | GitHub WisconsinAIVision/UniversalFakeDetect, commit 030495aea3300a8b54c0ec37ec7fe1dd7e63c619; fc_weights.pth SHA-256 477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847 |
| CLIP | GitHub openai/CLIP, commit d05afc436d78f1c48dc0dbf8e5980a9d471f35f6; ViT-L/14 |
| NPR | GitHub chuangchuangtan/NPR-DeepfakeDetection, commit 781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a; NPR.pth SHA-256 3939297e9399e0b992f87211610769d87d899de50d56da0204d6cbda2d483a53 |
| B-Free code | GitHub grip-unina/B-Free, commit c6a9f898782fb466b29af01f21960b67415afb0e |
| B-Free weights | BFREE_dino2reg4.zip, MD5 f3f53fa647848b16cf81c913f148a198 (matches the value published by the authors) |
| Analysis environment | Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5 |
| Google Colab runtime (final run) | Image release-colab-external-images_20261214; Python 3.13.18; PyTorch 2.14.1+cu130; CUDA 13.0; cuDNN 9.29; torchvision 0.29.1; Pillow 13.0.0; NumPy 2.4.6; NVIDIA Tesla T4, driver 580.82.07 |
| Kaggle runtime (FraudBench) | Python 3.13; NVIDIA T4 GPU |

Note: each repository commit is the default-branch head used by the runs in December 2026; the latest commit of every repository predates the runs.
