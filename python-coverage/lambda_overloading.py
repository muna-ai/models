#
#   Muna
#   Copyright © 2025 NatML Inc. All Rights Reserved.
#

from muna import compile

# One detail of note: we can emit the same lambda multiple times if its input types differ between invocations.
# The below example illustrates this: we emit `doubler` twice, one taking an `int32_t` and the other taking a `float`.

@compile()
def lambda_overloading(num: int) -> float:
    """
    Overload a lambda expression with distinct input types.
    """
    doubler = lambda x: x * 2
    num_a = doubler(num)        # `doubler` emitted as `std::function<int32_t(int32_t)>;`
    num_b = doubler(num + 1.5)  # `doubler` emitted as `std::function<float(float)>;`
    return num_a + num_b