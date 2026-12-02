"""Context-window budgeting shared by the engines that wrap an OpenVINO GenAI pipeline."""

from typing import Any, Optional

from arc_runner.core.exceptions import ContextWindowExceededError
from arc_runner.core.logging import get_logger
from arc_runner.engine.kv_cache import KVCacheManager

logger = get_logger(__name__)

_TRUNCATION_PROBE = "word " * 30000
_TRUNCATION_PROBE_MIN_TOKENS = 4096
_TRUNCATION_PROBE_MAX_TOKENS = 10000


class ContextBudgetMixin:
    """Prompt token counting and context-window enforcement for pipeline-backed engines.

    Subclasses provide ``_pipeline`` (an object exposing ``get_tokenizer()``) and ``kv_manager``.
    """

    _pipeline: Optional[Any]
    kv_manager: KVCacheManager

    def _probe_tokenizer_truncation_cap(self) -> Optional[int]:
        """Detect a tokenizer that silently truncates, and return its cap.

        A GGUF-synthesized tokenizer caps input at a fixed number of tokens regardless of the
        ``encode`` arguments. One long probe distinguishes that from an uncapped tokenizer: a
        capped one returns the same small count for text that would otherwise encode to far more.

        Returns:
            Optional[int]: The fixed cap when truncation is detected, else None.
        """
        try:
            tokenizer = self._pipeline.get_tokenizer()
            count = int(tokenizer.encode(_TRUNCATION_PROBE).input_ids.shape[-1])
        except Exception as exc:  # noqa: BLE001 - tokenizer capability varies
            logger.warning("Tokenizer truncation probe unavailable", extra={"reason": str(exc)})
            return None
        if not _TRUNCATION_PROBE_MIN_TOKENS <= count <= _TRUNCATION_PROBE_MAX_TOKENS:
            return None
        if len(_TRUNCATION_PROBE) <= count * 8:
            return None
        return count

    def _tokenizer_truncation_cap(self) -> Optional[int]:
        """Return the cached truncation cap, probing once per engine instance.

        Returns:
            Optional[int]: The fixed cap when the tokenizer truncates, else None.
        """
        if not getattr(self, "_tokenizer_cap_checked", False):
            self._tokenizer_cap = self._probe_tokenizer_truncation_cap()
            self._tokenizer_cap_checked = True
        return getattr(self, "_tokenizer_cap", None)

    def _count_prompt_tokens_chunked(self, prompt: str, cap: int) -> int:
        """Count a prompt that exceeds a truncating tokenizer by encoding it in chunks.

        Args:
            prompt: Prompt text.
            cap: The tokenizer's fixed truncation cap.

        Returns:
            int: Summed token count across chunks; a safe overestimate rather than a silent cut.
        """
        tokenizer = self._pipeline.get_tokenizer()
        step = max(cap * 4, 4096)
        total = 0
        for start in range(0, len(prompt), step):
            total += int(tokenizer.encode(prompt[start:start + step]).input_ids.shape[-1])
        if not getattr(self, "_tokenizer_truncation_warned", False):
            logger.warning(
                "Tokenizer truncates prompts; counted the prompt in chunks to keep the context check honest",
                extra={"tokenizer_cap": cap},
            )
            self._tokenizer_truncation_warned = True
        return total

    def _count_prompt_tokens(self, prompt: str) -> Optional[int]:
        """Count prompt tokens with the loaded pipeline's own tokenizer.

        Args:
            prompt: Prompt text.

        Returns:
            Optional[int]: Token count, or None if the tokenizer cannot be queried.
        """
        try:
            encoded = self._pipeline.get_tokenizer().encode(prompt)
            count = int(encoded.input_ids.shape[-1])
        except Exception as exc:
            logger.warning("Prompt token count unavailable; context window not enforced", extra={"reason": str(exc)})
            return None
        if count < _TRUNCATION_PROBE_MIN_TOKENS:
            return count
        cap = self._tokenizer_truncation_cap()
        if cap is not None and count >= cap and len(prompt) > cap * 4:
            return self._count_prompt_tokens_chunked(prompt, cap)
        return count

    def _enforce_context_window(self, prompt_tokens: int, max_new_tokens: int) -> None:
        """Reject requests whose prompt, or prompt plus requested completion, exceeds the context window.

        Args:
            prompt_tokens: Token count of the prompt.
            max_new_tokens: Requested maximum completion tokens.

        Raises:
            ContextWindowExceededError: If prompt_tokens or prompt_tokens + max_new_tokens is too large.
        """
        remaining = self.kv_manager.check_headroom(prompt_tokens)
        if max_new_tokens > remaining:
            raise ContextWindowExceededError(prompt_tokens + max_new_tokens, self.kv_manager.max_context_length)

    def _check_request_fits_context(self, prompt: str, max_new_tokens: int) -> Optional[int]:
        """Count prompt tokens and enforce the context window before any generation work starts.

        Args:
            prompt: Prompt text.
            max_new_tokens: Requested maximum completion tokens.

        Returns:
            Optional[int]: Prompt token count, or None if it could not be measured.
        """
        prompt_tokens = self._count_prompt_tokens(prompt)
        if prompt_tokens is not None:
            self._enforce_context_window(prompt_tokens, max_new_tokens)
        return prompt_tokens
