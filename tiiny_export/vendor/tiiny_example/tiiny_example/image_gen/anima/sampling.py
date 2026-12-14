import numpy as np
import torch


class AnimaSampler:
    def __init__(self, config):
        self.count = config["num_train_timesteps"]
        self.shift = config["shift"]
        self.kind = config["sigma_schedule"]
        self.beta_alpha = config["beta_alpha"]
        self.beta_beta = config["beta_beta"]
        self.sampler = config["sampler"]
        self.eta = config["eta"]
        self.s_noise = config["s_noise"]
        t = torch.arange(1, self.count + 1).float() / self.count
        self.base = self.shift * t / (1 + (self.shift - 1) * t)

    def timesteps(self, steps):
        count, shift, base = self.count, self.shift, self.base
        kind = self.kind
        if kind == "beta":
            from scipy.stats import beta

            positions = 1 - np.linspace(0, 1, steps, endpoint=False)
            indexes = np.rint(beta.ppf(positions, self.beta_alpha, self.beta_beta) * (count - 1))
            indexes = np.unique(indexes.astype(np.int64))[::-1].copy()
            values = base[indexes]
        elif kind == "simple":
            indexes = [count - 1 - int(i * count / steps) for i in range(steps)]
            values = base[indexes]
        elif kind == "normal":
            values = torch.linspace(base[-1], base[0], steps)
            values = shift * values / (1 + (shift - 1) * values)
        elif kind == "uniform":
            values = torch.linspace(1, 1 / steps, steps)
            values = shift * values / (1 + (shift - 1) * values)
        else:
            raise ValueError(f"Unsupported Anima sigma schedule: {kind}")
        return torch.cat([values, torch.zeros(1)])

    def step(self, latents, prediction, sigma, sigma_next, generator):
        denoised = latents - sigma * prediction
        if sigma_next == 0:
            return denoised
        if self.sampler in ("euler", "flowmatch_euler"):
            return latents + (sigma_next - sigma) * prediction
        if self.sampler not in ("euler_a_rf", "euler_ancestral_rf"):
            raise ValueError(f"Unsupported Anima sampler: {self.sampler}")
        eta = self.eta
        sigma_down = sigma_next * (1 + (sigma_next / sigma - 1) * eta)
        alpha_next, alpha_down = 1 - sigma_next, 1 - sigma_down
        renoise = (
            (sigma_next.square() - sigma_down.square() * alpha_next.square() / alpha_down.square()).clamp_min(0).sqrt()
        )
        ratio = sigma_down / sigma
        result = ratio * latents + (1 - ratio) * denoised
        if eta > 0:
            noise = torch.randn(latents.shape, generator=generator)
            result = alpha_next / alpha_down * result + self.s_noise * renoise * noise
        return result
