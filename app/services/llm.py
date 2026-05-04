import os
from typing import Optional

import anthropic

from app.utils.logger import logger


# Timeout por defecto para llamadas no críticas. Call sites con presupuesto
# de latencia más estricto (e.g. el Validator Agent) pueden pasar `timeout`
# explícito al método `chat_completion`.
DEFAULT_TIMEOUT_SECONDS = 10.0


class LLMService:
    """
    Wrapper service for Anthropic API calls.
    Handles communication with Claude models.
    """

    def __init__(self) -> None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not found in environment variables")

        # Async client real — el wrapper anterior estaba marcado `async` pero
        # internamente usaba el cliente síncrono, lo que bloqueaba el event
        # loop y hacía imposible cumplir el budget de latencia del Validator.
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

        # Configurable via .env. Default actual del repo: Sonnet.
        self.default_model = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20240620")

    async def chat_completion(
        self,
        system_prompt: str,
        user_message: str,
        *,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        max_tokens: int = 1024,
    ) -> str:
        """Llama a Claude y devuelve el texto del primer bloque de la respuesta.

        Parámetros:
            model:   override del modelo (e.g. el Validator usa Haiku para
                     bajar latencia y costo).
            timeout: override del timeout. El Validator pasa 0.8s.
        """
        try:
            request_options = {}
            if timeout is not None:
                # `with_options` permite override por-request sin mutar el
                # cliente compartido.
                client = self.client.with_options(timeout=timeout)
            else:
                client = self.client

            message = await client.messages.create(
                model=model or self.default_model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                **request_options,
            )
            return message.content[0].text
        except Exception as e:
            logger.error(f"LLM completion error: {e}")
            raise


# Singleton instance for use by other modules (e.g. app.agents.validator).
anthropic_client = LLMService()