#
#   Muna
#   Copyright © 2025 NatML Inc. All Rights Reserved.
#

from muna import compile

@compile()
def loop_variable_rebind(words: list[str]) -> None:
    """
    Test rebinding a loop variable.
    """
    word = "hello"
    for word in words:
        pass