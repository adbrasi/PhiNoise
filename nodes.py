"""phi-Noise (arXiv 2605.24509): training-free video conditioning via phase-based
noise manipulation. Port of the official reference implementation
(huggingface.co/ofirab/phi-noise, phi_noise_utils.py) as a batched node.

Two variants, both operating ONLY on the initial noise (the diffusion process is
untouched; the mixed tensor replaces the pure-noise init at sigma=1):

  temporal (freq_mix_temporal): rfft over the latent time axis; the phase of the
    `alpha` lowest bins (DC included) is taken from the reference video latent,
    magnitude stays from the noise; bins >= alpha stay pure noise. Low band is
    scaled by 1/gamma and the high band by beta so total spectral energy is
    preserved (energy counted with mirrored rfft bins twice, DC once).

  spatial (freq_mix_spatial): per-frame 2D fftn + fftshift; radial low-frequency
    mask with dyadic cutoff r_max / 2**alpha; phase inside the mask comes from
    the reference; same 1/gamma + beta energy balancing.

Reference hyperparameters (Wan 2.2; paper also validates LTX-2):
  I2V motion transfer:  temporal, alpha=3,   gamma=3..30
  T2V motion transfer:  spatial,  alpha=4,   gamma=5..10
  Cut & Drag:           spatial,  alpha=3,   gamma=30
"""

import torch
import torch.nn.functional as F

import comfy.sample

DOMAINS = ["temporal", "spatial"]

# preset -> (domain, alpha, gamma, exclude_dc); "none" = use the manual widgets
PRESETS = {
    "none": None,
    "ltx_i2v_motion (t a4 g10)": ("temporal", 4, 10.0, False),
    "ltx_i2v_motion_clean_color (t a4 g10 no-DC)": ("temporal", 4, 10.0, True),
    "paper_i2v_motion (t a3 g3)": ("temporal", 3, 3.0, False),
    "paper_t2v_motion (s a4 g5)": ("spatial", 4, 5.0, False),
    "paper_cut_and_drag (s a3 g30)": ("spatial", 3, 30.0, False),
}


def _align_reference(reference: torch.Tensor, target_shape, auto_resize: bool) -> torch.Tensor:
    b, c, *rest = target_shape
    if reference.ndim != len(target_shape):
        raise ValueError(
            f"reference_latents ndim {reference.ndim} does not match latent ndim {len(target_shape)}."
        )
    if reference.shape[1] != c:
        raise ValueError(
            f"reference_latents channels ({reference.shape[1]}) must match latent channels ({c}). "
            "Encode the reference video with the same VAE as the generation."
        )
    if reference.shape[0] != b:
        reference = reference[:1].repeat((b,) + (1,) * (reference.ndim - 1))

    if tuple(reference.shape[2:]) != tuple(rest):
        if not auto_resize:
            raise ValueError(
                f"reference_latents shape {tuple(reference.shape)} != latent shape {tuple(target_shape)}. "
                "Enable auto_resize_reference or match size/length."
            )
        mode = "trilinear" if reference.ndim == 5 else "bilinear"
        reference = F.interpolate(reference, size=tuple(rest), mode=mode, align_corners=False)
    return reference


def _band_energy(t_fft: torch.Tensor, idx0: int, idx1: int) -> torch.Tensor:
    # rfft-spectrum energy of bins [idx0, idx1) per batch item; mirrored bins twice, DC once.
    e = t_fft[:, :, idx0:idx1].abs().pow(2).flatten(1).sum(dim=1) * 2.0
    if idx0 == 0 and idx1 > 0:
        e = e - t_fft[:, :, 0].abs().pow(2).flatten(1).sum(dim=1)
    return e


def freq_mix_temporal(noise: torch.Tensor, reference: torch.Tensor, gamma: float, alpha: int,
                      exclude_dc: bool = False) -> torch.Tensor:
    """noise/reference: [B, C, T, H, W]. Phase of the `alpha` lowest bins from reference.

    exclude_dc=True skips bin 0 (temporal mean): DC carries no motion, only the
    average tone of each region - swapping it is the main source of color
    saturation on the short temporal spectra of LTX latents.
    """
    t = noise.shape[2]
    n_bins = t // 2 + 1
    start = 1 if exclude_dc else 0
    # keep at least one untouched high bin, or the 1/gamma band covers the whole
    # spectrum and total energy collapses
    alpha = int(max(0, min(alpha, (n_bins - 1) - start)))
    if alpha == 0:
        return noise
    end = start + alpha

    fft1 = torch.fft.rfft(noise, dim=2, norm="ortho")
    fft2 = torch.fft.rfft(reference, dim=2, norm="ortho")

    mixed = fft1.clone()
    mixed[:, :, start:end] = torch.polar(
        torch.abs(fft1[:, :, start:end]), torch.angle(fft2[:, :, start:end])
    )

    total_energy = _band_energy(mixed, 0, n_bins)
    low_energy = _band_energy(mixed, start, end)
    high_energy = torch.clamp(total_energy - low_energy, min=1e-8)
    target_high = total_energy - low_energy / (gamma ** 2)
    beta = torch.sqrt(torch.clamp(target_high / high_energy, min=0.0))  # [B]

    scale = beta.view(-1, 1, 1, 1, 1).repeat(1, 1, n_bins, 1, 1)
    scale[:, :, start:end] = 1.0 / gamma
    mixed = mixed * scale

    return torch.fft.irfft(mixed, dim=2, n=t, norm="ortho")


def freq_mix_spatial(noise: torch.Tensor, reference: torch.Tensor, gamma: float, alpha: int) -> torch.Tensor:
    """noise/reference: [..., H, W] (any leading dims; per-frame 2D FFT)."""
    fft_dims = (-2, -1)
    h, w = noise.shape[-2], noise.shape[-1]

    fft_hi = torch.fft.fftshift(torch.fft.fftn(noise, dim=fft_dims, norm="ortho"), dim=fft_dims)
    fft_lo = torch.fft.fftshift(torch.fft.fftn(reference, dim=fft_dims, norm="ortho"), dim=fft_dims)

    yy = torch.linspace(-1.0, 1.0, h, device=noise.device)
    xx = torch.linspace(-1.0, 1.0, w, device=noise.device)
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    cutoff = rr.max() / (2 ** alpha)
    low_mask = (rr < cutoff).float().view((1,) * (noise.ndim - 2) + (h, w))
    high_mask = 1.0 - low_mask

    phase_mix = torch.angle(fft_lo) * low_mask + torch.angle(fft_hi) * high_mask
    fft_mix = torch.polar(torch.abs(fft_hi), phase_mix)

    power = torch.abs(fft_mix) ** 2
    sum_dims = tuple(range(1, noise.ndim))
    total_energy = power.sum(dim=sum_dims)
    low_energy = (power * low_mask).sum(dim=sum_dims)
    high_energy = torch.clamp(total_energy - low_energy, min=1e-12)
    beta = torch.sqrt(torch.clamp((total_energy - low_energy / (gamma ** 2)) / high_energy, min=0.0))

    shape_b = (-1,) + (1,) * (noise.ndim - 1)
    scale = low_mask / gamma + high_mask * beta.view(shape_b)

    fft_mix = torch.fft.ifftshift(fft_mix * scale, dim=fft_dims)
    return torch.fft.ifftn(fft_mix, dim=fft_dims, norm="ortho").real


class _PhiNoiseGenerator:
    def __init__(self, seed, reference_samples, domain, alpha, gamma, auto_resize_reference, exclude_dc=False):
        self.seed = seed
        self.reference_samples = reference_samples
        self.domain = domain
        self.alpha = alpha
        self.gamma = gamma
        self.auto_resize_reference = auto_resize_reference
        self.exclude_dc = exclude_dc

    def generate_noise(self, input_latent):
        samples = input_latent["samples"]
        if getattr(samples, "is_nested", False):
            raise ValueError("phi-noise does not support nested (audio+video) latents; use the video-only latent.")

        batch_inds = input_latent.get("batch_index", None)
        noise = comfy.sample.prepare_noise(samples, self.seed, batch_inds).float()

        reference = _align_reference(
            self.reference_samples.float().cpu(), tuple(samples.shape), self.auto_resize_reference
        )

        if self.domain == "temporal":
            if noise.ndim != 5:
                raise ValueError("temporal phi-noise requires a 5D video latent [B,C,T,H,W].")
            return freq_mix_temporal(noise, reference, gamma=self.gamma, alpha=self.alpha,
                                     exclude_dc=self.exclude_dc)
        return freq_mix_spatial(noise, reference, gamma=self.gamma, alpha=self.alpha)


class PhiNoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_latents": ("LATENT", {"tooltip": "VAE-encoded reference video whose motion (temporal) or layout (spatial) biases the generation. Same VAE as the sampler."}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "preset": (list(PRESETS.keys()), {"default": "none", "tooltip": "Preset de domain/alpha/gamma/exclude_dc. 'none' = usa os valores manuais abaixo."}),
                "domain": (DOMAINS, {"tooltip": "temporal: motion transfer for I2V / cut&drag (alpha 3, gamma 3-30). spatial: layout + implicit motion for T2V (alpha 4, gamma 5-10) and cut&drag (alpha 3, gamma 30)."}),
                "alpha": ("INT", {"default": 3, "min": 1, "max": 16, "step": 1, "tooltip": "temporal: number of low bins (DC included) phase-swapped. spatial: dyadic radial cutoff r_max/2^alpha."}),
                "gamma": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 1000.0, "step": 0.5, "tooltip": "Attenuation of the phase-swapped low band (energy rebalanced into the rest)."}),
                "auto_resize_reference": ("BOOLEAN", {"default": True}),
                "exclude_dc": ("BOOLEAN", {"default": False, "tooltip": "temporal only: skip bin 0 (temporal mean) in the phase swap. Fixes color saturation on short LTX latents while keeping the motion bins. Recommended ON for LTX."}),
            }
        }

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "build"
    CATEGORY = "sampling/custom_sampling/noise"
    DESCRIPTION = "phi-Noise (arXiv 2605.24509): biases the initial noise with the low-frequency phase of a reference video. Plug into SamplerCustomAdvanced as the NOISE input. Sigmas must start at 1.0."

    def build(self, reference_latents, noise_seed, domain, alpha, gamma, auto_resize_reference,
              exclude_dc=False, preset="none"):
        if not isinstance(reference_latents, dict) or "samples" not in reference_latents:
            raise ValueError("reference_latents must be a LATENT.")
        chosen = PRESETS.get(preset)
        if chosen is not None:
            domain, alpha, gamma, exclude_dc = chosen
        gen = _PhiNoiseGenerator(
            seed=noise_seed,
            reference_samples=reference_latents["samples"],
            domain=domain,
            alpha=alpha,
            gamma=gamma,
            auto_resize_reference=auto_resize_reference,
            exclude_dc=exclude_dc,
        )
        return (gen,)


NODE_CLASS_MAPPINGS = {
    "PhiNoise": PhiNoise,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PhiNoise": "φ-Noise (phase-conditioned noise)",
}
