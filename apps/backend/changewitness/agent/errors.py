class BusinessError(Exception):
    """A tool failed for a business reason (unknown symbol, ...): the model is told, the call is not retried."""
