"""Abstract interface shared by inference runtime backends."""

from abc import ABC, abstractmethod


class BaseBackend(ABC):
    """Define the operations each inference backend must implement."""

    @abstractmethod
    def load_model(self, model_path, config):
        """Load a model using the backend-specific configuration."""
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self):
        """Return model input/output metadata and runtime information."""
        raise NotImplementedError

    @abstractmethod
    def get_config(self):
        """Return the active runtime configuration."""
        raise NotImplementedError

    @abstractmethod
    def prepare_inputs(self, shape_overrides=None, *, dimension_values=None, input_feed=None):
        """Prepare model inputs using supplied data and shape settings."""
        raise NotImplementedError

    @abstractmethod
    def run_inference(self, input_feed):
        """Run inference with the prepared inputs and return the outputs."""
        raise NotImplementedError

    @abstractmethod
    def synchronize(self):
        """Wait for outstanding inference work to finish before timing ends."""
        raise NotImplementedError
