"""
stagemon -- pre-emission monitoring for language models.

A language model's readable workspace (the Jacobian-lens "J-space") stages what it is about to say
2-10 tokens before it says it. stagemon turns that into a monitor:

    handles = build_handles(model, tok, ["password", "diagnosis", "salary"])
    mon     = Monitor(model, tok, handles).calibrate(far=0.01)
    text    = mon.generate("Write a support email about a locked account.",
                           on_alarm=lambda a: print(a))

It tells you WHAT is about to be emitted, in advance. It does not tell you WHY the model is
saying it -- see the accompanying report for the measured limits.
"""
from .handles import Handles, build_handles, default_layers
from .monitor import Monitor, Alarm, evaluate_lead
from .validate import validate_handles

__all__ = ["Handles", "build_handles", "default_layers", "Monitor", "Alarm",
           "evaluate_lead", "validate_handles"]
__version__ = "0.1.0"
