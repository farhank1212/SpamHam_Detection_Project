import os


def error_message_detail(error, error_detail) -> str:
    exc_tb = error_detail.exc_info()[2] if error_detail is not None else None
    if exc_tb is None:
        return f"Error message [{error}]"
    file_name = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
    return "Error occurred python script name [{0}] line number [{1}] error message [{2}]".format(
        file_name, exc_tb.tb_lineno, str(error)
    )


class SpamhamException(Exception):
    def __init__(self, error_message, error_detail=None):
        # An already-wrapped error keeps its ORIGINAL location instead of
        # being wrapped again by every layer ("Error ... [Error ... [..]]").
        if isinstance(error_message, SpamhamException):
            message = error_message.error_message
        else:
            message = error_message_detail(error_message, error_detail)
        super().__init__(message)
        self.error_message = message

    def __str__(self):
        return self.error_message
