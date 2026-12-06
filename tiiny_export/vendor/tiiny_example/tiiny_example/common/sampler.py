import torch
from transformers import RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from .logging import get_logger


logger = get_logger(__name__)


class Sampler:
    def __init__(
        self,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

        self.generated_ids: list[int] = []

        self._warpers = []
        if temperature != 1.0:
            self._warpers.append(TemperatureLogitsWarper(temperature))
        if top_k > 0:
            self._warpers.append(TopKLogitsWarper(top_k))
        if top_p < 1.0:
            self._warpers.append(TopPLogitsWarper(top_p))

        self._penalty = None
        if repetition_penalty != 1.0:
            self._penalty = RepetitionPenaltyLogitsProcessor(repetition_penalty)

        logger.warning(
            "This sampler is a simple implementation for demonstration, it may not be efficient for inference."
        )

    def reset(self):
        self.generated_ids.clear()

    def __call__(self, logits: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        if self._penalty is not None:
            all_ids = []
            if input_ids is not None:
                all_ids.append(input_ids.view(1, -1))
            if self.generated_ids:
                all_ids.append(torch.tensor([self.generated_ids], dtype=torch.long, device=logits.device))
            if all_ids:
                context_ids = torch.cat(all_ids, dim=-1)
                logits = self._penalty(context_ids, logits)

        for warper in self._warpers:
            logits = warper(None, logits)

        if self.temperature == 0 or (self.top_k == 0 and self.top_p >= 1.0 and self.temperature == 1.0):
            next_id = logits.argmax(dim=-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).squeeze(-1)

        self.generated_ids.append(next_id.item())
        return next_id
