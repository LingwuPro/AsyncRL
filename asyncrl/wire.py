"""Local simulator / actor / reasoner IPC across separate Python environments."""

import io
import pickle
from multiprocessing.connection import Connection

import numpy as np


# A portable ndarray representation avoids coupling NumPy 1.x and 2.x pickle modules.
def array_from_bytes(buffer, dtype, shape):
    return np.frombuffer(buffer, dtype=dtype).reshape(shape).copy()


class Writer(pickle.Pickler):
    def reducer_override(self, value):
        if isinstance(value, np.ndarray):
            return array_from_bytes, (value.tobytes(), value.dtype.str, value.shape)
        if isinstance(value, np.generic):
            return value.item().__class__, (value.item(),)
        return NotImplemented


class Channel(Connection):
    def send(self, obj):
        stream = io.BytesIO()
        Writer(stream, protocol=4).dump(obj)
        self.send_bytes(stream.getbuffer())
