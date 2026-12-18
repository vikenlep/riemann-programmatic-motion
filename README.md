# Programmatic 1080p Continuous-Shot Math Explainer (Riemann Hypothesis)

A pure-Python (`NumPy` + `Pillow` + `FFmpeg`) programmatic motion graphics renderer producing a **107.8-second, 1920x1080 @ 30fps (H.264 CRF 17)** continuous-shot explainer on the Riemann Hypothesis—featuring **zero hard cuts**, a 1/4-resolution optical bloom pipeline, 8-core parallel rendering, and procedurally synthesized ambient audio.

| Prime Staircase & Smooth Trend | Zeta Harmonics Superposition | 2D Complex Plane & Critical Line | 10-Trillion Zero Flythrough |
| :---: | :---: | :---: | :---: |
| ![Staircase](docs/03_staircase_li.png) | ![Symphony](docs/05_symphony.png) | ![Complex Plane](docs/07_complex_plane.png) | ![Flythrough](docs/09_flythrough.png) |

---

## Visual Architecture & 6 Zero-Hard-Cut Transitions

1. **Title -> Number Line**: The golden underline stretches and morphs directly into a glowing cyan-white axis.
2. **Prime Islands -> Prime Staircase $\pi(x)$**: Highlighted primes lift vertically into discrete steps while the camera zooms smoothly to $1..100$.
3. **Smooth Trend $R(x)$ -> Prime Error Wave $\Delta(x)$**: The golden Riemann $R(x) \approx \text{Li}(x) - \frac{1}{2}\text{Li}(\sqrt{x})$ curve physically straightens into a horizontal zero baseline, peeling off the oscillating prime error wave.
4. **Harmonic Sub-Waves -> Zeta Zero Superposition**: Real Riemann zeta zero frequencies ($\gamma_1 = 14.13$ through $\gamma_{30} = 101.32$) unfold and dynamically superpose from $N=1$ to $N=30$ to approximate the exact prime error.
5. **Composite Wave -> 2D Complex Plane**: The horizontal axis rotates $90^\circ$ into the critical strip and golden critical line $\text{Re}(s) = \frac{1}{2}$.
6. **Spring-Damped Drift Recovery -> High-Speed Zero Flythrough**: Demonstrates off-line instability ($\text{Re}(s)=0.86$), snaps back via spring physics, and flies up the critical line past $10^{13}$ zeros.

---

## Quick Start

```bash
pip install -r requirements.txt
python mix_audio.py
python render_video.py
```

---

## Author & Freelance Services

**Kun Li** — Programmatic Motion Designer & Technical Visual Engineer  
- Portfolio: [https://vikenlep.github.io](https://vikenlep.github.io)  
- Email: `vikenlep64@gmail.com`  
- License: [MIT](LICENSE)
