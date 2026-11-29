import json
import os
from dataclasses import dataclass


@dataclass
class InputConfig:
    path: str
    count: int


@dataclass
class OutputConfig:
    path: str


@dataclass
class Config:
    input: InputConfig
    output: OutputConfig

    def __post_init__(self):
        self.input = InputConfig(**self.input)
        self.output = OutputConfig(**self.output)

    @classmethod
    def load(cls) -> 'Config | None':
        if not os.path.exists("local_config.json"):
            print(f"local_config.json not found in {os.getcwd()}. Copy config.json to local_config.json and set your paths.")
            return None
        with open("local_config.json") as f:
            return cls(**json.load(f))
