import contextvars

operation_id = contextvars.ContextVar("operation_id", default="unscoped")
