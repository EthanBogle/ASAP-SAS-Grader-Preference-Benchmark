# Instructions for Performing Experiments

An experiment is run as follows: The experiment designer writes and instantiates a class (which we will call the Oracle), while the user writes and instantiates a class (which we will call the Agent). These are both used to instantiate a `Facilitator` class. The Facilitator then runs the experiment. It is up to the oracle to run evaluation. An experiment consists of the Agent and Oracle exchanging messages, passed by the Facilitator, until the Oracle declares the exchange completed (usually after computing metrics and saving them somewhere).

It is up to the experiment designer to determine what messages the oracle can send and receive and communicate those to the user. It is then up to the user to properly utilize that interface.

## Requirements for the Oracle

* The facilitator uses a return value of `None` from the oracle as the signal that the experiment is finished.
* Aside from this, the experiment designer must decide what the possible outputs from the oracle are, and what the possible inputs from the agent are, and must implement `__call__(message)`.
* We recommend a structure such as: `['string that indicates command', [list of arguments], {dict of keyword arguments}]`. Then in `__call__(message)`, the oracle reads the first element to determine which method to execute, followed by executing that method with the given args and kwargs.

## Requirements for the Agent
* The agent must be written to conform with the inputs and outputs designated by the experiment designer. It receives the oracle's messages via `__call__(message)`.
* The input `None` is used exclusively for the first call made to the agent. It will never appear as the message afterwards because the oracle outputting `None` as the message instead signals the exchange to stop.