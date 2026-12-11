"""Read-only candle prefixes with per-run, lazily evaluated series."""
from collections.abc import Sequence


class CandleHistory(Sequence):
    def __init__(self, candles, end=None, series=None):
        self._candles = candles
        self._end = len(candles) if end is None else end
        self._series = {} if series is None else series

    def __len__(self):
        return self._end

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self._end)
            if start == 0 and step == 1:
                return self.prefix(stop)
            return tuple(self._candles[i] for i in range(start, stop, step))
        if index < 0:
            index += self._end
        if not 0 <= index < self._end:
            raise IndexError(index)
        return self._candles[index]

    def prefix(self, count):
        return CandleHistory(self._candles, min(count, self._end), self._series)

    def series(self, key, compute):
        if key not in self._series:
            self._series[key] = (iter(compute(self._candles)), [])
        source, values = self._series[key]
        while len(values) < self._end:
            values.append(next(source))
        return values
