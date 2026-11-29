from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from axel_pre_labeler import LableCore


class ScoreBase(ABC):
    implementations: dict[str ,'ScoreBase'] = {}

    def __init__(self, lableCore: 'LableCore'):
        self.LableCore = lableCore
        pass

    def __init_subclass__(cls,  **kwargs):
        super().__init_subclass__()
        ScoreBase.implementations[cls.__name__] = cls


    @abstractmethod
    def scores(self, cxs: list[int | float] , cy, radius: np.float64):
        pass

    @abstractmethod
    def post_load_Calc(self):
        pass

    @abstractmethod
    def get_tune_parameters(self) -> list[tuple[object ,str, float, float, float, float]]:
        pass

    @abstractmethod
    def score_confidence(self) -> float:
        pass

    @abstractmethod
    def draw(self, ax):
        # Extras of this score on the plot (matplotlib axes)
        pass

    @abstractmethod
    def debug_info(self) -> list[str]:
        pass