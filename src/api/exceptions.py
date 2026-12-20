"""Domain exceptions for the FraudShield AI FastAPI layer."""


class APIError(Exception):
    """Base exception mapped to structured JSON HTTP responses."""

    def __init__(self, status_code: int, detail: str, error_code: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code


class BadRequestError(APIError):
    def __init__(self, detail: str, error_code: str = "BAD_REQUEST"):
        super().__init__(400, detail, error_code)


class NotFoundError(APIError):
    def __init__(self, detail: str, error_code: str = "NOT_FOUND"):
        super().__init__(404, detail, error_code)


class PayloadTooLargeError(APIError):
    def __init__(self, detail: str, error_code: str = "PAYLOAD_TOO_LARGE"):
        super().__init__(413, detail, error_code)


class ModelNotLoadedError(APIError):
    def __init__(
        self,
        detail: str = (
            "Trained model artifact was not found. Train models first using "
            "`python -m src.train` before running detection or explanations."
        ),
        error_code: str = "MODEL_NOT_LOADED",
    ):
        super().__init__(503, detail, error_code)
