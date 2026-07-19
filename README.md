# PhiNoise

> Experimental internal-testing package. This implementation is not ready for general use or support.

[φ-Noise](https://huggingface.co/ofirab/phi-noise) (arXiv 2605.24509) provides training-free temporal or spatial conditioning by modifying **only the initial noise**. The low-frequency phase is taken from a reference-video latent while the noise magnitude is preserved. Spectral energy is then rebalanced (`1/γ` in the low band and `β` elsewhere) to keep the input near the model's expected distribution. This is a batched port of the official `phi_noise_utils.py` reference implementation. The paper validates the method on Wan 2.2 and LTX-2.

## Node

**`φ-Noise (phase-conditioned noise)`** returns `NOISE`. Connect it in place of `RandomNoise` on `SamplerCustomAdvanced`.

| Input | Meaning |
|---|---|
| `reference_latents` | `VAEEncode` output for the reference video. Use the same VAE as generation; `auto_resize_reference` interpolates mismatched dimensions. |
| `domain` | `temporal` transfers motion with an RFFT over latent time; `spatial` transfers layout and implicit motion with a per-frame 2D FFT and dyadic radial mask. |
| `alpha` | Temporal: number of low bins to replace, including DC. Spatial: radial cutoff `r_max/2^alpha`. |
| `gamma` | Attenuation for the replaced band; energy is redistributed to the rest of the spectrum. |

## Presets

The `preset` dropdown selects the profiles below. `none` uses the manual widgets.

| Preset | domain | alpha | gamma | exclude_dc |
|---|---|---|---|---|
| `ltx_i2v_motion` | temporal | 4 | 10 | off |
| `ltx_i2v_motion_clean_color` | temporal | 4 | 10 | **on** (mata saturação em latents curtos) |
| `paper_i2v_motion` | temporal | 3 | 3 | off |
| `paper_t2v_motion` | spatial | 4 | 5 | off |
| `paper_cut_and_drag` | spatial | 3 | 30 | off |

`exclude_dc` skips bin 0, the temporal mean, during phase replacement. DC does not carry motion and is the main source of color saturation in short LTX temporal spectra.

Notes:

- **Sigmas must start at 1.0** because φ-Noise replaces the pure-noise initialization.
- The authors recommend this negative prompt to suppress camera motion: `camera movement, panning, zooming, tracking, dolly, shaky cam, camera rotation, tilting, crane shot, background drift, motion blur`.
- LTX 2.3 has a short latent time axis (`T=(frames-1)/8+1`; for example, 121 frames become 16). `alpha=3` already covers much of the spectrum; use `alpha=1–2` for subtler motion.
- It composes with LTXTTM: use φ-Noise as the TTM sampler's `NOISE`. TTM defines the exact masked path while φ-Noise biases global dynamics.
- Known limitation: the method is sensitive to `alpha` and `gamma`, and nested audio/video latents are not supported.
