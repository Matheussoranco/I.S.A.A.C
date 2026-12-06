# The reference hardware sets the default model

Status: accepted (#100, decided on map #72)

Every result is reported on an RTX 3050 6 GB laptop GPU running Windows 11, and the default model must fit there with room for context: `nemotron-3-nano:4b`. It replaced `qwen3.6`, which does better per task but does not fit in 6 GB with a usable context window.

This is a constraint that does not show in the code. Without it, someone will "upgrade" the default to a stronger model that only works on bigger GPUs, and every S5 and S6 number stops being comparable. A larger model is a User choice, and T16 (#89) may only route to one when it beats the best fixed model.
